#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <Eigen/Dense>

#include <array>
#include <string>
#include <unordered_map>
#include <cmath>
#include <algorithm>
#include <memory>

/**
 * @brief TorqueBridgeNode
 *
 * Subscribes to:
 *  - /joint_states (sensor_msgs/msg/JointState): Current leg joint positions.
 *  - /mpc_forces (std_msgs/msg/Float64MultiArray): 12-element optimal Ground Reaction Forces (GRF)
 *    ordered as [f_FL, f_FR, f_RL, f_RR]^T, where each leg force is [fx, fy, fz]^T.
 *
 * Publishes to:
 *  - /joint_group_effort_controller/commands (std_msgs/msg/Float64MultiArray): 12 joint effort commands,
 *    ordered by legs [FL, FR, RL, RR] and joints [hip, thigh, calf].
 *
 * Leg Kinematics & Analytical Jacobian:
 *  - Parameters from const.xacro:
 *      L2 = 0.213 m (Thigh length)
 *      L3 = 0.213 m (Calf length)
 *      d  = 0.0955 m (Thigh offset / hip width)
 *  - Transpose mapping:
 *      tau_i = J_i^T(q_i) * f_i
 *  - Safety torque clamping to +/- 23.5 N*m (nominal max torque for Unitree Go2 motors).
 */
class TorqueBridgeNode : public rclcpp::Node
{
public:
    TorqueBridgeNode()
        : Node("torque_bridge_node"),
          joint_states_received_(false)
    {
        // ==========================================
        // Parameters (with official Go2 defaults)
        // ==========================================
        this->declare_parameter<double>("thigh_length", 0.213);
        this->declare_parameter<double>("calf_length", 0.213);
        this->declare_parameter<double>("thigh_offset", 0.0955);
        this->declare_parameter<double>("max_torque", 23.5);

        l2_ = this->get_parameter("thigh_length").as_double();
        l3_ = this->get_parameter("calf_length").as_double();
        d_  = this->get_parameter("thigh_offset").as_double();
        max_torque_ = this->get_parameter("max_torque").as_double();

        // Initialize default standing joint angles (rad): [hip=0.0, thigh=0.8, calf=-1.5]
        for (int leg = 0; leg < 4; ++leg)
        {
            joint_positions_[3 * leg + 0] = 0.0;
            joint_positions_[3 * leg + 1] = 0.8;
            joint_positions_[3 * leg + 2] = -1.5;
        }

        // ==========================================
        // Subscriptions
        // ==========================================
        joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
            "/joint_states",
            rclcpp::QoS(10),
            std::bind(&TorqueBridgeNode::jointStateCallback, this, std::placeholders::_1)
        );

        mpc_force_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
            "/mpc_forces",
            rclcpp::QoS(10),
            std::bind(&TorqueBridgeNode::mpcForcesCallback, this, std::placeholders::_1)
        );

        // ==========================================
        // Publisher
        // ==========================================
        effort_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
            "/joint_group_effort_controller/commands",
            rclcpp::QoS(10)
        );

        RCLCPP_INFO(
            this->get_logger(),
            "Torque Bridge Node initialized. Kinematics: L2=%.4f m, L3=%.4f m, d=%.4f m, Max Torque=%.1f N*m",
            l2_, l3_, d_, max_torque_
        );
    }

private:
    /**
     * @brief Computes the 3x3 analytical leg Jacobian mapping joint angular velocities
     *        [q_hip_roll, q_thigh_pitch, q_calf_pitch] to foot linear velocity in hip frame.
     *
     * @param leg_index 0: FL (Left Front), 1: FR (Right Front), 2: RL (Left Rear), 3: RR (Right Rear)
     * @param q1 Hip roll angle (rad)
     * @param q2 Thigh pitch angle (rad)
     * @param q3 Calf pitch angle (rad)
     * @return Eigen::Matrix3d Analytical leg Jacobian J_i(q)
     */
    Eigen::Matrix3d computeLegJacobian(int leg_index, double q1, double q2, double q3) const
    {
        // Lateral mirror sign: +1.0 for Left legs (FL, RL), -1.0 for Right legs (FR, RR)
        const double m = (leg_index == 1 || leg_index == 3) ? -1.0 : 1.0;

        const double s1 = std::sin(q1);
        const double c1 = std::cos(q1);
        const double s2 = std::sin(q2);
        const double c2 = std::cos(q2);
        const double s23 = std::sin(q2 + q3);
        const double c23 = std::cos(q2 + q3);

        Eigen::Matrix3d J = Eigen::Matrix3d::Zero();

        // Row 0: dx / dq
        J(0, 0) = 0.0;
        J(0, 1) = -l2_ * c2 - l3_ * c23;
        J(0, 2) = -l3_ * c23;

        // Row 1: dy / dq
        J(1, 0) = -m * d_ * s1 + (l2_ * c2 + l3_ * c23) * c1;
        J(1, 1) = (-l2_ * s2 - l3_ * s23) * s1;
        J(1, 2) = -l3_ * s23 * s1;

        // Row 2: dz / dq
        J(2, 0) = m * d_ * c1 + (l2_ * c2 + l3_ * c23) * s1;
        J(2, 1) = (l2_ * s2 + l3_ * s23) * c1;
        J(2, 2) = l3_ * s23 * c1;

        return J;
    }

    /**
     * @brief Callback for incoming /joint_states messages.
     *        Extracts and stores joint angles into joint_positions_ in canonical order:
     *        [FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf,
     *         RL_hip, RL_thigh, RL_calf, RR_hip, RR_thigh, RR_calf].
     */
    void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg)
    {
        for (size_t i = 0; i < msg->name.size(); ++i)
        {
            const std::string& name = msg->name[i];
            const double pos = msg->position[i];

            // FL / LF
            if (name == "FL_hip_joint" || name == "LF_hip_joint") {
                joint_positions_[0] = pos;
            } else if (name == "FL_thigh_joint" || name == "FL_upper_leg_joint" ||
                       name == "LF_thigh_joint" || name == "LF_upper_leg_joint") {
                joint_positions_[1] = pos;
            } else if (name == "FL_calf_joint" || name == "FL_lower_leg_joint" ||
                       name == "LF_calf_joint" || name == "LF_lower_leg_joint") {
                joint_positions_[2] = pos;
            }
            // FR / RF
            else if (name == "FR_hip_joint" || name == "RF_hip_joint") {
                joint_positions_[3] = pos;
            } else if (name == "FR_thigh_joint" || name == "FR_upper_leg_joint" ||
                       name == "RF_thigh_joint" || name == "RF_upper_leg_joint") {
                joint_positions_[4] = pos;
            } else if (name == "FR_calf_joint" || name == "FR_lower_leg_joint" ||
                       name == "RF_calf_joint" || name == "RF_lower_leg_joint") {
                joint_positions_[5] = pos;
            }
            // RL / LR
            else if (name == "RL_hip_joint" || name == "LR_hip_joint") {
                joint_positions_[6] = pos;
            } else if (name == "RL_thigh_joint" || name == "RL_upper_leg_joint" ||
                       name == "LR_thigh_joint" || name == "LR_upper_leg_joint") {
                joint_positions_[7] = pos;
            } else if (name == "RL_calf_joint" || name == "RL_lower_leg_joint" ||
                       name == "LR_calf_joint" || name == "LR_lower_leg_joint") {
                joint_positions_[8] = pos;
            }
            // RR
            else if (name == "RR_hip_joint") {
                joint_positions_[9] = pos;
            } else if (name == "RR_thigh_joint" || name == "RR_upper_leg_joint") {
                joint_positions_[10] = pos;
            } else if (name == "RR_calf_joint" || name == "RR_lower_leg_joint") {
                joint_positions_[11] = pos;
            }
        }

        joint_states_received_ = true;
    }

    /**
     * @brief Callback for incoming /mpc_forces messages.
     *        Computes joint torques via tau_i = J_i^T * f_i, applies safety limits,
     *        and publishes 12 effort commands.
     */
    void mpcForcesCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        if (msg->data.size() < 12)
        {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                2000,
                "/mpc_forces received array size (%zu) < 12. Ignoring.",
                msg->data.size()
            );
            return;
        }

        if (!joint_states_received_)
        {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                2000,
                "No /joint_states received yet. Using default standing posture for Jacobian calculation."
            );
        }

        std_msgs::msg::Float64MultiArray torque_cmd;
        torque_cmd.data.resize(12, 0.0);

        for (int leg = 0; leg < 4; ++leg)
        {
            const int q_idx = 3 * leg;
            const double q1 = joint_positions_[q_idx + 0];
            const double q2 = joint_positions_[q_idx + 1];
            const double q3 = joint_positions_[q_idx + 2];

            // Extract 3D force vector for leg [fx, fy, fz]
            const int f_idx = 3 * leg;
            Eigen::Vector3d f_i(
                msg->data[f_idx + 0],
                msg->data[f_idx + 1],
                msg->data[f_idx + 2]
            );

            // Sanitize against NaN / Inf inputs
            if (!f_i.allFinite())
            {
                RCLCPP_ERROR_THROTTLE(
                    this->get_logger(),
                    *this->get_clock(),
                    1000,
                    "Non-finite force detected for leg %d. Setting torques to zero.",
                    leg
                );
                torque_cmd.data[q_idx + 0] = 0.0;
                torque_cmd.data[q_idx + 1] = 0.0;
                torque_cmd.data[q_idx + 2] = 0.0;
                continue;
            }

            // Compute 3x3 leg Jacobian
            Eigen::Matrix3d J_i = computeLegJacobian(leg, q1, q2, q3);

            // Transpose mapping: tau_i = J_i^T * f_i
            Eigen::Vector3d tau_i = J_i.transpose() * f_i;

            // Safety torque clamping (+/- 23.5 N*m)
            tau_i(0) = std::clamp(tau_i(0), -max_torque_, max_torque_);
            tau_i(1) = std::clamp(tau_i(1), -max_torque_, max_torque_);
            tau_i(2) = std::clamp(tau_i(2), -max_torque_, max_torque_);

            // Assign to command array: [hip, thigh, calf]
            torque_cmd.data[q_idx + 0] = tau_i(0);
            torque_cmd.data[q_idx + 1] = tau_i(1);
            torque_cmd.data[q_idx + 2] = tau_i(2);
        }

        effort_pub_->publish(torque_cmd);
    }

    // Kinematic parameters
    double l2_;
    double l3_;
    double d_;
    double max_torque_;

    // Joint state storage: 12 elements [FL(3), FR(3), RL(3), RR(3)]
    std::array<double, 12> joint_positions_;
    bool joint_states_received_;

    // ROS 2 communication interfaces
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr mpc_force_sub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr effort_pub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<TorqueBridgeNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}