// Copyright (c) 2021, Stogl Robotics Consulting UG (haftungsbeschränkt)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
/// \author: Denis Stogl

#include "test_admittance_controller.hpp"

#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <Eigen/Eigenvalues>

// Test on_init returns ERROR when a required parameter is missing
TEST_P(AdmittanceControllerTestParameterizedMissingParameters, one_init_parameter_is_missing)
{
  ASSERT_EQ(SetUpController(GetParam()), controller_interface::return_type::ERROR);
}

INSTANTIATE_TEST_SUITE_P(
  MissingMandatoryParameterDuringInit, AdmittanceControllerTestParameterizedMissingParameters,
  ::testing::Values(
    "admittance.mass", "admittance.selected_axes", "admittance.stiffness", "command_interfaces",
    "control.frame.id", "fixed_world_frame.frame.id", "ft_sensor.frame.id", "ft_sensor.name",
    "gravity_compensation.CoG.pos", "gravity_compensation.frame.id", "joints", "kinematics.base",
    "kinematics.tip", "state_interfaces"));

INSTANTIATE_TEST_SUITE_P(
  InvalidParameterDuringConfiguration, AdmittanceControllerTestParameterizedInvalidParameters,
  ::testing::Values(
    // wrong length COG
    std::make_tuple(
      std::string("gravity_compensation.CoG.pos"),
      rclcpp::ParameterValue(std::vector<double>() = {1, 2, 3, 4})),
    // wrong length stiffness
    std::make_tuple(
      std::string("admittance.stiffness"),
      rclcpp::ParameterValue(std::vector<double>() = {1, 2, 3})),
    // negative stiffness
    std::make_tuple(
      std::string("admittance.stiffness"),
      rclcpp::ParameterValue(std::vector<double>() = {-1, -2, 3, 4, 5, 6})),
    // wrong length mass
    std::make_tuple(
      std::string("admittance.mass"), rclcpp::ParameterValue(std::vector<double>() = {1, 2, 3})),
    // negative mass
    std::make_tuple(
      std::string("admittance.mass"),
      rclcpp::ParameterValue(std::vector<double>() = {-1, -2, 3, 4, 5, 6})),
    // wrong length damping ratio
    std::make_tuple(
      std::string("admittance.damping_ratio"),
      rclcpp::ParameterValue(std::vector<double>() = {1, 2, 3})),
    // wrong length selected axes
    std::make_tuple(
      std::string("admittance.selected_axes"),
      rclcpp::ParameterValue(std::vector<double>() = {1, 2, 3})),
    // observer gains must be scalar or match the configured joint count
    std::make_tuple(
      std::string("joint_effort_wrench_estimator.observer_gains"),
      rclcpp::ParameterValue(std::vector<double>() = {10.0, 20.0})),
    // invalid robot description.
    std::make_tuple(
      std::string("robot_description"), rclcpp::ParameterValue(std::string() = "bad_robot"))));

// Test on_init returns ERROR when a parameter is invalid
TEST_P(AdmittanceControllerTestParameterizedInvalidParameters, invalid_parameters)
{
  ASSERT_EQ(SetUpController(), controller_interface::return_type::ERROR);
}

TEST_F(AdmittanceControllerTest, all_parameters_set_configure_success)
{
  auto result = SetUpController();

  ASSERT_EQ(result, controller_interface::return_type::OK);

  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);

  ASSERT_TRUE(!controller_->admittance_->parameters_.joints.empty());
  ASSERT_TRUE(controller_->admittance_->parameters_.joints.size() == joint_names_.size());
  ASSERT_TRUE(
    std::equal(
      controller_->admittance_->parameters_.joints.begin(),
      controller_->admittance_->parameters_.joints.end(), joint_names_.begin(),
      joint_names_.end()));

  ASSERT_TRUE(!controller_->admittance_->parameters_.command_interfaces.empty());
  ASSERT_TRUE(
    controller_->admittance_->parameters_.command_interfaces.size() ==
    command_interface_types_.size());
  ASSERT_TRUE(
    std::equal(
      controller_->admittance_->parameters_.command_interfaces.begin(),
      controller_->admittance_->parameters_.command_interfaces.end(),
      command_interface_types_.begin(), command_interface_types_.end()));

  ASSERT_TRUE(!controller_->admittance_->parameters_.state_interfaces.empty());
  ASSERT_TRUE(
    controller_->admittance_->parameters_.state_interfaces.size() == state_interface_types_.size());
  ASSERT_TRUE(
    std::equal(
      controller_->admittance_->parameters_.state_interfaces.begin(),
      controller_->admittance_->parameters_.state_interfaces.end(), state_interface_types_.begin(),
      state_interface_types_.end()));

  ASSERT_EQ(controller_->admittance_->parameters_.ft_sensor.name, ft_sensor_name_);
  ASSERT_EQ(controller_->admittance_->parameters_.kinematics.base, ik_base_frame_);
  ASSERT_EQ(controller_->admittance_->parameters_.ft_sensor.frame.id, sensor_frame_);

  ASSERT_TRUE(!controller_->admittance_->parameters_.admittance.selected_axes.empty());
  ASSERT_TRUE(
    controller_->admittance_->parameters_.admittance.selected_axes.size() ==
    admittance_selected_axes_.size());
  ASSERT_TRUE(
    std::equal(
      controller_->admittance_->parameters_.admittance.selected_axes.begin(),
      controller_->admittance_->parameters_.admittance.selected_axes.end(),
      admittance_selected_axes_.begin(), admittance_selected_axes_.end()));

  ASSERT_TRUE(!controller_->admittance_->parameters_.admittance.mass.empty());
  ASSERT_TRUE(
    controller_->admittance_->parameters_.admittance.mass.size() == admittance_mass_.size());
  ASSERT_TRUE(
    std::equal(
      controller_->admittance_->parameters_.admittance.mass.begin(),
      controller_->admittance_->parameters_.admittance.mass.end(), admittance_mass_.begin(),
      admittance_mass_.end()));

  ASSERT_TRUE(!controller_->admittance_->parameters_.admittance.damping_ratio.empty());
  ASSERT_TRUE(
    controller_->admittance_->parameters_.admittance.damping_ratio.size() ==
    admittance_damping_ratio_.size());
  ASSERT_TRUE(
    std::equal(
      controller_->admittance_->parameters_.admittance.damping_ratio.begin(),
      controller_->admittance_->parameters_.admittance.damping_ratio.end(),
      admittance_damping_ratio_.begin(), admittance_damping_ratio_.end()));

  ASSERT_TRUE(!controller_->admittance_->parameters_.admittance.stiffness.empty());
  ASSERT_TRUE(
    controller_->admittance_->parameters_.admittance.stiffness.size() ==
    admittance_stiffness_.size());
  ASSERT_TRUE(
    std::equal(
      controller_->admittance_->parameters_.admittance.stiffness.begin(),
      controller_->admittance_->parameters_.admittance.stiffness.end(),
      admittance_stiffness_.begin(), admittance_stiffness_.end()));
}

TEST_F(AdmittanceControllerTest, explicit_damping_supports_zero_stiffness)
{
  const std::vector<double> damping = {80.0, 80.0, 80.0, 15.0, 15.0, 15.0};
  const std::vector<double> zero_stiffness(6, 0.0);
  const auto overrides = {
    rclcpp::Parameter("admittance.damping", damping),
    rclcpp::Parameter("admittance.stiffness", zero_stiffness),
    rclcpp::Parameter("admittance.move_and_stay.enabled", true)};

  ASSERT_EQ(
    SetUpController("test_admittance_controller", overrides),
    controller_interface::return_type::OK);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);

  const auto & state = controller_->rule().get_controller_state();
  ASSERT_EQ(state.damping.data.size(), damping.size());
  for (size_t i = 0; i < damping.size(); ++i)
  {
    EXPECT_DOUBLE_EQ(state.damping.data[i], damping[i]);
  }
}

TEST_F(AdmittanceControllerTest, check_interfaces)
{
  SetUpController();

  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);

  auto command_interfaces = controller_->command_interface_configuration();
  ASSERT_EQ(command_interfaces.names.size(), joint_command_values_.size());
  EXPECT_EQ(
    command_interfaces.type, controller_interface::interface_configuration_type::INDIVIDUAL);

  ASSERT_EQ(
    controller_->command_interfaces_.size(), command_interface_types_.size() * joint_names_.size());

  auto state_interfaces = controller_->state_interface_configuration();
  ASSERT_EQ(state_interfaces.names.size(), joint_state_values_.size() + fts_state_values_.size());
  EXPECT_EQ(state_interfaces.type, controller_interface::interface_configuration_type::INDIVIDUAL);

  ASSERT_EQ(
    controller_->state_interfaces_.size(),
    state_interface_types_.size() * joint_names_.size() + fts_state_values_.size());
}

TEST_F(AdmittanceControllerTest, activate_success)
{
  SetUpController();

  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(
    controller_->command_interfaces_.size(), command_interface_types_.size() * joint_names_.size());
  ASSERT_EQ(controller_->on_activate(rclcpp_lifecycle::State()), NODE_SUCCESS);
}

TEST_F(AdmittanceControllerTest, missing_pos_state_interface)
{
  auto overrides = {rclcpp::Parameter("state_interfaces", std::vector<std::string>{"velocity"})};
  SetUpController("test_admittance_controller", overrides);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_FAILURE);
}

TEST_F(AdmittanceControllerTest, only_vel_command_interface)
{
  command_interface_types_ = {"velocity"};
  auto overrides = {rclcpp::Parameter("command_interfaces", std::vector<std::string>{"velocity"})};
  SetUpController("test_admittance_controller", overrides);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(controller_->on_activate(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(
    controller_->update_and_write_commands(rclcpp::Time(0), rclcpp::Duration::from_seconds(0.01)),
    controller_interface::return_type::OK);
}

TEST_F(AdmittanceControllerTest, only_pos_reference_interface)
{
  auto overrides = {
    rclcpp::Parameter("chainable_command_interfaces", std::vector<std::string>{"position"})};
  SetUpController("test_admittance_controller", overrides);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
}

TEST_F(AdmittanceControllerTest, only_vel_reference_interface)
{
  auto overrides = {
    rclcpp::Parameter("chainable_command_interfaces", std::vector<std::string>{"velocity"})};
  SetUpController("test_admittance_controller", overrides);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
}

TEST_F(AdmittanceControllerTest, invalid_reference_interface)
{
  auto overrides = {rclcpp::Parameter(
    "chainable_command_interfaces", std::vector<std::string>{"invalid_interface"})};
  SetUpController("test_admittance_controller", overrides);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_ERROR);
}

TEST_F(AdmittanceControllerTest, update_success)
{
  SetUpController();

  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(controller_->on_activate(rclcpp_lifecycle::State()), NODE_SUCCESS);
  broadcast_tfs();
  ASSERT_EQ(
    controller_->update(rclcpp::Time(0), rclcpp::Duration::from_seconds(0.01)),
    controller_interface::return_type::OK);
}

TEST_F(AdmittanceControllerTest, deactivate_success)
{
  SetUpController();

  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(controller_->on_activate(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(controller_->on_deactivate(rclcpp_lifecycle::State()), NODE_SUCCESS);
}

TEST_F(AdmittanceControllerTest, reactivate_success)
{
  SetUpController();

  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(controller_->on_activate(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(controller_->on_deactivate(rclcpp_lifecycle::State()), NODE_SUCCESS);
  assign_interfaces();
  ASSERT_EQ(controller_->on_activate(rclcpp_lifecycle::State()), NODE_SUCCESS);
  broadcast_tfs();
  ASSERT_EQ(
    controller_->update(rclcpp::Time(0), rclcpp::Duration::from_seconds(0.01)),
    controller_interface::return_type::OK);
}

TEST_F(AdmittanceControllerTest, publish_status_success)
{
  SetUpController();

  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(controller_->on_activate(rclcpp_lifecycle::State()), NODE_SUCCESS);

  broadcast_tfs();
  ASSERT_EQ(
    controller_->update(rclcpp::Time(0), rclcpp::Duration::from_seconds(0.01)),
    controller_interface::return_type::OK);

  ControllerStateMsg msg;
  subscribe_and_get_messages(msg);

  //   // Check that wrench command are all zero since not used
  //   ASSERT_EQ(msg.wrench_base.header.frame_id, ik_base_frame_);
  //   ASSERT_EQ(msg.wrench_base.wrench.force.x, 0.0);
  //   ASSERT_EQ(msg.wrench_base.wrench.force.y, 0.0);
  //   ASSERT_TRUE(msg.wrench_base.wrench.force.z > 0.15);
  //   ASSERT_TRUE(msg.wrench_base.wrench.torque.x != 0.0);
  //   ASSERT_TRUE(msg.wrench_base.wrench.torque.y != 0.0);
  //   ASSERT_EQ(msg.wrench_base.wrench.torque.z, 0.0);

  //   // Check joint command message
  //   for (auto i = 0ul; i < joint_names_.size(); i++)
  //   {
  //     ASSERT_EQ(joint_names_[i], msg.joint_state.name[i]);
  //     ASSERT_FALSE(std::isnan(msg.joint_state.position[i]));
  //     ASSERT_FALSE(std::isnan(msg.joint_state.velocity[i]));
  //     ASSERT_FALSE(std::isnan(msg.joint_state.effort[i]));
  //   }
}

TEST_F(AdmittanceControllerTest, receive_message_and_publish_updated_status)
{
  SetUpController();
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(controller_->get_node()->get_node_base_interface());

  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(controller_->on_activate(rclcpp_lifecycle::State()), NODE_SUCCESS);
  broadcast_tfs();
  ASSERT_EQ(
    controller_->update(rclcpp::Time(0), rclcpp::Duration::from_seconds(0.01)),
    controller_interface::return_type::OK);

  // After first update state, commanded position should be near the start state
  for (auto i = 0ul; i < joint_state_values_.size(); i++)
  {
    ASSERT_NEAR(joint_state_values_[i], joint_command_values_[i], COMMON_THRESHOLD);
  }

  ControllerStateMsg msg;
  subscribe_and_get_messages(msg);
  //   ASSERT_EQ(msg.wrench_base.header.frame_id, ik_base_frame_);
  //   ASSERT_EQ(msg.wrench_base.header.frame_id, ik_base_frame_);

  publish_commands();
  controller_->wait_for_commands(executor);

  broadcast_tfs();
  ASSERT_EQ(
    controller_->update(rclcpp::Time(0), rclcpp::Duration::from_seconds(0.01)),
    controller_interface::return_type::OK);

  EXPECT_NEAR(joint_command_values_[0], joint_state_values_[0], COMMON_THRESHOLD);

  subscribe_and_get_messages(msg);
}

TEST_F(AdmittanceControllerTest, check_frame_ids_in_controller_state)
{
  SetUpController();

  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  ASSERT_EQ(controller_->on_activate(rclcpp_lifecycle::State()), NODE_SUCCESS);

  broadcast_tfs();  // force torque sensor

  ASSERT_EQ(
    controller_->update(rclcpp::Time(0), rclcpp::Duration::from_seconds(0.01)),
    controller_interface::return_type::OK);

  const auto & msg = controller_->admittance_->get_controller_state();

  // Ensure correct frame IDs
  ASSERT_EQ(
    msg.ref_trans_base_ft.header.frame_id, controller_->admittance_->parameters_.kinematics.base);
  ASSERT_EQ(
    msg.ref_trans_base_ft.child_frame_id, controller_->admittance_->parameters_.ft_sensor.frame.id);
  ASSERT_EQ(
    msg.admittance_position.header.frame_id, controller_->admittance_->parameters_.kinematics.base);
  ASSERT_EQ(msg.admittance_position.child_frame_id, "admittance_offset");
  EXPECT_TRUE(std::isfinite(msg.admittance_position.transform.translation.x));
  EXPECT_TRUE(std::isfinite(msg.admittance_position.transform.translation.y));
  EXPECT_TRUE(std::isfinite(msg.admittance_position.transform.translation.z));
  EXPECT_TRUE(std::isfinite(msg.admittance_position.transform.rotation.x));
  EXPECT_TRUE(std::isfinite(msg.admittance_position.transform.rotation.y));
  EXPECT_TRUE(std::isfinite(msg.admittance_position.transform.rotation.z));
  EXPECT_TRUE(std::isfinite(msg.admittance_position.transform.rotation.w));
}

TEST_F(AdmittanceControllerTest, pinocchio_model_terms_are_composed_explicitly)
{
  ASSERT_EQ(SetUpController(), controller_interface::return_type::OK);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  auto & rule = controller_->rule();
  rule.parameters_.joint_effort_wrench_estimator.joint_viscous_damping.assign(
    joint_names_.size(), 0.5);

  trajectory_msgs::msg::JointTrajectoryPoint state;
  state.positions = {0.2, -0.4, 0.3, -0.2, 0.5, -0.1};
  state.velocities = {0.3, -0.2, 0.1, 0.4, -0.3, 0.2};
  const Eigen::VectorXd acceleration =
    Eigen::Map<const Eigen::VectorXd>(state.positions.data(), state.positions.size()) * 0.25;
  admittance_controller::JointTorqueTerms terms;
  ASSERT_TRUE(rule.compute_joint_torque_terms(state, acceleration, terms));

  EXPECT_TRUE(terms.mass.isApprox(terms.mass.transpose(), 1e-10));
  EXPECT_GT(terms.mass.selfadjointView<Eigen::Lower>().eigenvalues().minCoeff(), 0.0);
  EXPECT_TRUE(terms.coriolis.allFinite());
  EXPECT_TRUE(terms.gravity.allFinite());
  for (size_t index = 0; index < joint_names_.size(); ++index)
  {
    EXPECT_NEAR(terms.viscous[static_cast<Eigen::Index>(index)], 0.5 * state.velocities[index], 1e-12);
  }
  const Eigen::VectorXd velocity =
    Eigen::Map<const Eigen::VectorXd>(state.velocities.data(), state.velocities.size());
  EXPECT_TRUE(terms.total.isApprox(
    terms.mass * acceleration + terms.coriolis * velocity + terms.gravity + terms.viscous,
    1e-10));
}

TEST_F(AdmittanceControllerTest, pinocchio_jacobian_matches_frame_finite_difference)
{
  ASSERT_EQ(SetUpController(), controller_interface::return_type::OK);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  auto & rule = controller_->rule();
  std::vector<double> position = {0.2, -0.4, 0.3, -0.2, 0.5, -0.1};
  Eigen::Isometry3d transform;
  Eigen::Matrix<double, 6, Eigen::Dynamic> jacobian;
  ASSERT_TRUE(rule.calculate_frame_kinematics(position, ik_tip_frame_, transform, jacobian));

  constexpr double step = 1e-7;
  for (size_t index = 0; index < position.size(); ++index)
  {
    auto perturbed_position = position;
    perturbed_position[index] += step;
    Eigen::Isometry3d perturbed_transform;
    Eigen::Matrix<double, 6, Eigen::Dynamic> unused_jacobian;
    ASSERT_TRUE(rule.calculate_frame_kinematics(
      perturbed_position, ik_tip_frame_, perturbed_transform, unused_jacobian));
    const Eigen::Vector3d linear_difference =
      (perturbed_transform.translation() - transform.translation()) / step;
    const Eigen::AngleAxisd rotation_difference(
      perturbed_transform.rotation() * transform.rotation().transpose());
    const Eigen::Vector3d angular_difference =
      rotation_difference.angle() * rotation_difference.axis() / step;
    EXPECT_TRUE(linear_difference.isApprox(
      jacobian.block<3, 1>(0, static_cast<Eigen::Index>(index)), 1e-5));
    EXPECT_TRUE(angular_difference.isApprox(
      jacobian.block<3, 1>(3, static_cast<Eigen::Index>(index)), 1e-5));
  }
}

TEST_F(AdmittanceControllerTest, synthetic_wrench_is_recovered_in_both_effort_modes)
{
  ASSERT_EQ(SetUpController(), controller_interface::return_type::OK);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  auto & rule = controller_->rule();
  trajectory_msgs::msg::JointTrajectoryPoint state;
  state.positions = {0.2, -0.4, 0.3, -0.2, 0.5, -0.1};
  state.velocities.assign(joint_names_.size(), 0.0);
  const Eigen::VectorXd acceleration =
    Eigen::VectorXd::Zero(static_cast<Eigen::Index>(joint_names_.size()));
  admittance_controller::JointTorqueTerms terms;
  ASSERT_TRUE(rule.compute_joint_torque_terms(state, acceleration, terms));

  Eigen::Isometry3d transform;
  Eigen::Matrix<double, 6, Eigen::Dynamic> jacobian;
  ASSERT_TRUE(rule.calculate_frame_kinematics(state.positions, ik_tip_frame_, transform, jacobian));
  Eigen::Matrix<double, 6, 1> wrench_base;
  wrench_base << 3.0, -2.0, 4.0, 0.4, -0.3, 0.2;
  const Eigen::VectorXd external_tau = jacobian.transpose() * wrench_base;
  Eigen::Matrix<double, 6, 1> wrench_link;
  wrench_link.head<3>() = transform.rotation().transpose() * wrench_base.head<3>();
  wrench_link.tail<3>() = transform.rotation().transpose() * wrench_base.tail<3>();
  auto message_to_vector = [](const geometry_msgs::msg::Wrench & message)
  {
    Eigen::Matrix<double, 6, 1> result;
    result << message.force.x, message.force.y, message.force.z, message.torque.x,
      message.torque.y, message.torque.z;
    return result;
  };

  geometry_msgs::msg::Wrench estimate;
  rule.parameters_.joint_effort_wrench_estimator.effort_mode = "measured";
  std::vector<double> measured_effort(joint_names_.size());
  for (size_t index = 0; index < measured_effort.size(); ++index)
  {
    measured_effort[index] = terms.total[static_cast<Eigen::Index>(index)] -
      external_tau[static_cast<Eigen::Index>(index)];
  }
  // The first sample initializes measured momentum with zero residual. Subsequent
  // samples converge to the constant external torque with a 20 s^-1 observer gain.
  ASSERT_TRUE(rule.estimate_wrench_from_joint_efforts(
    state, measured_effort, ik_tip_frame_, 1e-8, 0.001, estimate));
  EXPECT_TRUE(message_to_vector(estimate).isZero(1e-12));
  for (size_t sample = 0; sample < 1000; ++sample)
  {
    ASSERT_TRUE(rule.estimate_wrench_from_joint_efforts(
      state, measured_effort, ik_tip_frame_, 1e-8, 0.001, estimate));
  }
  EXPECT_TRUE(message_to_vector(estimate).isApprox(wrench_link, 1e-5));

  rule.parameters_.joint_effort_wrench_estimator.effort_mode = "external";
  std::vector<double> external_effort(external_tau.data(), external_tau.data() + external_tau.size());
  ASSERT_TRUE(rule.estimate_wrench_from_joint_efforts(
    state, external_effort, ik_tip_frame_, 1e-8, 0.001, estimate));
  EXPECT_TRUE(message_to_vector(estimate).isApprox(wrench_link, 1e-5));
}

TEST_F(AdmittanceControllerTest, captured_joint_torque_bias_aligns_measurement_with_model)
{
  ASSERT_EQ(SetUpController(), controller_interface::return_type::OK);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  auto & rule = controller_->rule();
  rule.parameters_.joint_effort_wrench_estimator.effort_mode = "measured";
  rule.parameters_.joint_effort_wrench_estimator.measured_effort_sign = 1.0;

  trajectory_msgs::msg::JointTrajectoryPoint state;
  state.positions = {0.2, -0.4, 0.3, -0.2, 0.5, -0.1};
  state.velocities.assign(joint_names_.size(), 0.0);
  admittance_controller::JointTorqueTerms terms;
  ASSERT_TRUE(rule.compute_joint_torque_terms(
    state, Eigen::VectorXd::Zero(static_cast<Eigen::Index>(joint_names_.size())), terms));

  const Eigen::VectorXd sensor_bias =
    (Eigen::VectorXd(6) << 0.4, -0.3, 0.2, -0.1, 0.05, -0.02).finished();
  const Eigen::VectorXd biased_measurement = terms.total + sensor_bias;
  std::vector<double> measured(
    biased_measurement.data(), biased_measurement.data() + biased_measurement.size());
  geometry_msgs::msg::Wrench estimate;

  rule.request_joint_torque_bias_capture();
  ASSERT_TRUE(rule.estimate_wrench_from_joint_efforts(
    state, measured, ik_tip_frame_, 1e-8, 0.001, estimate));
  EXPECT_TRUE(rule.joint_torque_bias().isApprox(-sensor_bias, 1e-12));

  for (size_t sample = 0; sample < 1000; ++sample)
  {
    ASSERT_TRUE(rule.estimate_wrench_from_joint_efforts(
      state, measured, ik_tip_frame_, 1e-8, 0.001, estimate));
  }
  Eigen::Matrix<double, 6, 1> estimated_vector;
  estimated_vector << estimate.force.x, estimate.force.y, estimate.force.z, estimate.torque.x,
    estimate.torque.y, estimate.torque.z;
  EXPECT_TRUE(estimated_vector.isZero(1e-8));
}

TEST_F(AdmittanceControllerTest, momentum_observer_resets_after_invalid_period)
{
  ASSERT_EQ(SetUpController(), controller_interface::return_type::OK);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);
  auto & rule = controller_->rule();
  rule.parameters_.joint_effort_wrench_estimator.effort_mode = "measured";
  trajectory_msgs::msg::JointTrajectoryPoint state;
  state.positions.assign(joint_names_.size(), 0.0);
  state.velocities.assign(joint_names_.size(), 0.0);
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(joint_names_.size()));
  admittance_controller::JointTorqueTerms terms;
  ASSERT_TRUE(rule.compute_joint_torque_terms(state, zero, terms));
  std::vector<double> measured(terms.total.data(), terms.total.data() + terms.total.size());
  geometry_msgs::msg::Wrench estimate;
  ASSERT_TRUE(rule.estimate_wrench_from_joint_efforts(
    state, measured, ik_tip_frame_, 0.05, 0.01, estimate));
  EXPECT_FALSE(rule.estimate_wrench_from_joint_efforts(
    state, measured, ik_tip_frame_, 0.05, 0.0, estimate));
  // The next valid sample reinitializes from current momentum and remains finite.
  ASSERT_TRUE(rule.estimate_wrench_from_joint_efforts(
    state, measured, ik_tip_frame_, 0.05, 0.01, estimate));
  EXPECT_TRUE(std::isfinite(estimate.force.x));
  EXPECT_TRUE(std::isfinite(estimate.force.y));
  EXPECT_TRUE(std::isfinite(estimate.force.z));
  EXPECT_TRUE(std::isfinite(estimate.torque.x));
  EXPECT_TRUE(std::isfinite(estimate.torque.y));
  EXPECT_TRUE(std::isfinite(estimate.torque.z));
}

TEST_F(AdmittanceControllerTest, spring_velocity_accumulates_inside_tracking_error_band)
{
  const auto overrides = {
    rclcpp::Parameter("gravity_compensation.CoG.force", 0.0),
    rclcpp::Parameter("ft_sensor.filter_coefficient", 1.0),
    rclcpp::Parameter("admittance.state_synchronization", true),
    rclcpp::Parameter("admittance.max_tracking_error", 1.0),
    rclcpp::Parameter("admittance.joint_damping", 0.0)};
  ASSERT_EQ(
    SetUpController("test_admittance_controller", overrides),
    controller_interface::return_type::OK);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);

  auto & rule = controller_->rule();
  trajectory_msgs::msg::JointTrajectoryPoint reference;
  reference.positions = {0.2, -0.4, 0.3, -0.2, 0.5, -0.1};
  reference.velocities.assign(joint_names_.size(), 0.0);
  reference.accelerations.assign(joint_names_.size(), 0.0);
  auto current = reference;
  current.positions[0] += 0.05;
  geometry_msgs::msg::Wrench zero_wrench;
  auto desired = reference;
  const auto period = rclcpp::Duration::from_seconds(0.001);

  ASSERT_EQ(
    rule.update(current, zero_wrench, reference, period, desired),
    controller_interface::return_type::OK);
  const Eigen::VectorXd first_velocity = Eigen::Map<const Eigen::VectorXd>(
    rule.get_controller_state().joint_state.velocity.data(), joint_names_.size());
  ASSERT_GT(first_velocity.norm(), 0.0);

  ASSERT_EQ(
    rule.update(current, zero_wrench, reference, period, desired),
    controller_interface::return_type::OK);
  const Eigen::VectorXd second_velocity = Eigen::Map<const Eigen::VectorXd>(
    rule.get_controller_state().joint_state.velocity.data(), joint_names_.size());

  // The measured velocity remains zero, but the virtual spring velocity must
  // retain the first update and continue integrating on the second.
  EXPECT_GT(second_velocity.norm(), 1.5 * first_velocity.norm());
}

TEST_F(AdmittanceControllerTest, excessive_tracking_error_resynchronizes_velocity_once)
{
  const auto overrides = {
    rclcpp::Parameter("gravity_compensation.CoG.force", 0.0),
    rclcpp::Parameter("ft_sensor.filter_coefficient", 1.0),
    rclcpp::Parameter("admittance.state_synchronization", true),
    rclcpp::Parameter("admittance.max_tracking_error", 0.01),
    rclcpp::Parameter("admittance.joint_damping", 0.0)};
  ASSERT_EQ(
    SetUpController("test_admittance_controller", overrides),
    controller_interface::return_type::OK);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);

  auto & rule = controller_->rule();
  trajectory_msgs::msg::JointTrajectoryPoint reference;
  reference.positions = {0.2, -0.4, 0.3, -0.2, 0.5, -0.1};
  reference.velocities.assign(joint_names_.size(), 0.0);
  reference.accelerations.assign(joint_names_.size(), 0.0);
  auto current = reference;
  current.positions[0] += 0.4;
  current.velocities[0] = 0.12;
  geometry_msgs::msg::Wrench zero_wrench;
  auto desired = reference;

  ASSERT_EQ(
    rule.update(
      current, zero_wrench, reference, rclcpp::Duration::from_seconds(1e-9), desired),
    controller_interface::return_type::OK);
  const auto & state = rule.get_controller_state().joint_state;

  // The virtual position is pulled to one tracking-error band behind the
  // measured offset and velocity is copied only as part of that correction.
  EXPECT_NEAR(state.position[0], 0.39, 1e-6);
  EXPECT_NEAR(state.velocity[0], 0.12, 1e-6);
}

TEST_F(AdmittanceControllerTest, spring_returns_after_stationary_measured_velocity)
{
  const auto overrides = {
    rclcpp::Parameter("gravity_compensation.CoG.force", 0.0),
    rclcpp::Parameter("ft_sensor.filter_coefficient", 1.0),
    rclcpp::Parameter("admittance.state_synchronization", true),
    rclcpp::Parameter("admittance.max_tracking_error", 0.01)};
  ASSERT_EQ(
    SetUpController("test_admittance_controller", overrides),
    controller_interface::return_type::OK);
  ASSERT_EQ(controller_->on_configure(rclcpp_lifecycle::State()), NODE_SUCCESS);

  auto & rule = controller_->rule();
  trajectory_msgs::msg::JointTrajectoryPoint reference;
  reference.positions = {0.2, -0.4, 0.3, -0.2, 0.5, -0.1};
  reference.velocities.assign(joint_names_.size(), 0.0);
  reference.accelerations.assign(joint_names_.size(), 0.0);
  auto current = reference;
  current.positions[0] += 0.1;
  auto desired = reference;
  geometry_msgs::msg::Wrench zero_wrench;
  const auto period = rclcpp::Duration::from_seconds(0.005);

  ASSERT_EQ(
    rule.update(current, zero_wrench, reference, period, desired),
    controller_interface::return_type::OK);
  const auto & initial_state = rule.get_controller_state().joint_state;
  const double initial_offset_norm = Eigen::Map<const Eigen::VectorXd>(
    initial_state.position.data(), joint_names_.size()).norm();
  ASSERT_GT(initial_offset_norm, 0.05);

  // Follow each position command while reporting a stationary measured
  // velocity, matching the low-velocity condition that exposed the robot
  // stall. The virtual spring velocity must still integrate and return.
  for (size_t sample = 0; sample < 2000; ++sample)
  {
    current.positions = desired.positions;
    current.velocities.assign(joint_names_.size(), 0.0);
    ASSERT_EQ(
      rule.update(current, zero_wrench, reference, period, desired),
      controller_interface::return_type::OK);
  }

  const auto & final_state = rule.get_controller_state().joint_state;
  const double final_offset_norm = Eigen::Map<const Eigen::VectorXd>(
    final_state.position.data(), joint_names_.size()).norm();
  EXPECT_LT(final_offset_norm, 0.1 * initial_offset_norm);
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}

// Add test, wrong interfaces
