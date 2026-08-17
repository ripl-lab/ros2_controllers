// Copyright (c) 2022, PickNik, Inc.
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
/// \authors: Denis Stogl, Andy Zelenak, Paul Gesel

#ifndef ADMITTANCE_CONTROLLER__ADMITTANCE_RULE_IMPL_HPP_
#define ADMITTANCE_CONTROLLER__ADMITTANCE_RULE_IMPL_HPP_

#include "admittance_controller/admittance_rule.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/model.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial/explog.hpp>
#include "rclcpp/duration.hpp"
#include "rclcpp/utilities.hpp"

namespace admittance_controller
{

constexpr auto NUM_CARTESIAN_DOF = 6;  // (3 translation + 3 rotation)

/// Configure admittance rule memory for num joints and load the Pinocchio model.
controller_interface::return_type AdmittanceRule::configure(
  const std::shared_ptr<rclcpp_lifecycle::LifecycleNode> & node, const size_t num_joints)
{
  num_joints_ = num_joints;

  // initialize memory and values to zero  (non-realtime function)
  reset(num_joints);

  if (!parameters_.kinematics.plugin_name.empty() || !parameters_.kinematics.plugin_package.empty())
  {
    RCLCPP_WARN(
      node->get_logger(),
      "kinematics.plugin_name and kinematics.plugin_package are deprecated and ignored; "
      "admittance_controller now uses Pinocchio directly.");
  }
  const auto & parameter_overrides =
    node->get_node_parameters_interface()->get_parameter_overrides();
  if (parameter_overrides.count(
        "joint_effort_wrench_estimator.acceleration_filter_coefficient") != 0)
  {
    RCLCPP_WARN_ONCE(
      node->get_logger(),
      "joint_effort_wrench_estimator.acceleration_filter_coefficient is deprecated and ignored; "
      "measured-effort estimation now uses an impulse-momentum observer.");
  }

  std::string robot_description;
  if (!node->get_parameter("robot_description", robot_description) || robot_description.empty() ||
      !initialize_pinocchio_model(robot_description))
  {
    RCLCPP_ERROR(
      node->get_logger(), "Failed to construct the Pinocchio model from robot_description.");
    return controller_interface::return_type::ERROR;
  }

  return controller_interface::return_type::OK;
}

bool AdmittanceRule::initialize_pinocchio_model(const std::string & robot_description)
{
  try
  {
    pinocchio::Model full_model;
    pinocchio::urdf::buildModelFromXML(robot_description, full_model);
    const std::set<std::string> controller_joints(
      parameters_.joints.begin(), parameters_.joints.end());
    std::vector<pinocchio::JointIndex> joints_to_lock;
    for (
      pinocchio::JointIndex joint_id = 1;
      joint_id < static_cast<pinocchio::JointIndex>(full_model.njoints); ++joint_id)
    {
      if (controller_joints.count(full_model.names[joint_id]) == 0)
      {
        joints_to_lock.push_back(joint_id);
      }
    }

    pinocchio_model_ = pinocchio::buildReducedModel(
      full_model, joints_to_lock, pinocchio::neutral(full_model));
    controller_joint_ids_.clear();
    controller_velocity_indices_.clear();
    controller_position_lower_limits_ = Eigen::VectorXd::Constant(
      static_cast<Eigen::Index>(num_joints_), -std::numeric_limits<double>::infinity());
    controller_position_upper_limits_ = Eigen::VectorXd::Constant(
      static_cast<Eigen::Index>(num_joints_), std::numeric_limits<double>::infinity());
    size_t controller_index = 0;
    for (const auto & joint_name : parameters_.joints)
    {
      if (!pinocchio_model_.existJointName(joint_name))
      {
        RCLCPP_ERROR(
          rclcpp::get_logger("AdmittanceRule"), "Joint '%s' is absent from robot_description.",
          joint_name.c_str());
        return false;
      }
      const auto joint_id = pinocchio_model_.getJointId(joint_name);
      const auto joint_nq = pinocchio_model_.joints[joint_id].nq();
      if ((joint_nq != 1 && joint_nq != 2) ||
          pinocchio_model_.joints[joint_id].nv() != 1)
      {
        RCLCPP_ERROR(
          rclcpp::get_logger("AdmittanceRule"),
          "Joint '%s' must be a scalar revolute or prismatic joint for the fixed-base estimator.",
          joint_name.c_str());
        return false;
      }
      controller_joint_ids_.push_back(joint_id);
      controller_velocity_indices_.push_back(pinocchio_model_.joints[joint_id].idx_v());
      // nq == 2 is Pinocchio's representation of an unbounded revolute joint.
      // Only scalar, bounded joints have meaningful URDF position limits.
      if (joint_nq == 1)
      {
        const auto position_index = pinocchio_model_.joints[joint_id].idx_q();
        controller_position_lower_limits_[static_cast<Eigen::Index>(controller_index)] =
          pinocchio_model_.lowerPositionLimit[position_index];
        controller_position_upper_limits_[static_cast<Eigen::Index>(controller_index)] =
          pinocchio_model_.upperPositionLimit[position_index];
      }
      ++controller_index;
    }

    const std::vector<std::string> required_frames = {
      parameters_.kinematics.base, parameters_.kinematics.tip, parameters_.ft_sensor.frame.id,
      parameters_.fixed_world_frame.frame.id, parameters_.gravity_compensation.frame.id,
      parameters_.control.frame.id};
    for (const auto & frame : required_frames)
    {
      if (!pinocchio_model_.existFrame(frame))
      {
        RCLCPP_ERROR(
          rclcpp::get_logger("AdmittanceRule"), "Frame '%s' is absent from robot_description.",
          frame.c_str());
        return false;
      }
    }

    pinocchio_data_ = std::make_unique<pinocchio::Data>(pinocchio_model_);
    pinocchio_q_ = pinocchio::neutral(pinocchio_model_);
    pinocchio_v_ = Eigen::VectorXd::Zero(pinocchio_model_.nv);
    pinocchio_a_ = Eigen::VectorXd::Zero(pinocchio_model_.nv);
    invalidate_momentum_observer();
  }
  catch (const std::exception & exception)
  {
    RCLCPP_ERROR(
      rclcpp::get_logger("AdmittanceRule"), "Pinocchio model error: %s", exception.what());
    return false;
  }
  return true;
}

bool AdmittanceRule::update_pinocchio_kinematics(const std::vector<double> & positions)
{
  if (!pinocchio_data_ || positions.size() != num_joints_)
  {
    return false;
  }
  pinocchio_q_ = pinocchio::neutral(pinocchio_model_);
  for (size_t index = 0; index < num_joints_; ++index)
  {
    if (!std::isfinite(positions[index]))
    {
      return false;
    }
    const auto joint_id = controller_joint_ids_[index];
    const auto & joint = pinocchio_model_.joints[joint_id];
    const auto configuration_index = joint.idx_q();
    if (joint.nq() == 1)
    {
      pinocchio_q_[configuration_index] = positions[index];
    }
    else if (joint.nq() == 2)
    {
      // Pinocichio stores an unbounded revolute joint as [cos(theta), sin(theta)].
      pinocchio_q_[configuration_index] = std::cos(positions[index]);
      pinocchio_q_[configuration_index + 1] = std::sin(positions[index]);
    }
    else
    {
      return false;
    }
  }
  if (kinematics_cache_valid_ && positions == cached_kinematics_positions_)
  {
    return true;
  }
  pinocchio::computeJointJacobians(pinocchio_model_, *pinocchio_data_, pinocchio_q_);
  pinocchio::updateFramePlacements(pinocchio_model_, *pinocchio_data_);
  cached_kinematics_positions_ = positions;
  kinematics_cache_valid_ = true;
  return true;
}

bool AdmittanceRule::get_frame_transform(
  const std::string & frame_name, Eigen::Isometry3d & transform) const
{
  if (!pinocchio_data_ || !pinocchio_model_.existFrame(frame_name))
  {
    return false;
  }
  const auto base_id = pinocchio_model_.getFrameId(parameters_.kinematics.base);
  const auto frame_id = pinocchio_model_.getFrameId(frame_name);
  const pinocchio::SE3 base_M_frame =
    pinocchio_data_->oMf[base_id].inverse() * pinocchio_data_->oMf[frame_id];
  transform = Eigen::Isometry3d::Identity();
  transform.linear() = base_M_frame.rotation();
  transform.translation() = base_M_frame.translation();
  return true;
}

bool AdmittanceRule::get_frame_jacobian(
  const std::string & frame_name, Eigen::Matrix<double, 6, Eigen::Dynamic> & jacobian)
{
  if (!pinocchio_data_ || !pinocchio_model_.existFrame(frame_name))
  {
    return false;
  }
  Eigen::Matrix<double, 6, Eigen::Dynamic> pinocchio_jacobian(6, pinocchio_model_.nv);
  pinocchio_jacobian.setZero();
  pinocchio::getFrameJacobian(
    pinocchio_model_, *pinocchio_data_, pinocchio_model_.getFrameId(frame_name),
    pinocchio::LOCAL_WORLD_ALIGNED, pinocchio_jacobian);
  const auto base_id = pinocchio_model_.getFrameId(parameters_.kinematics.base);
  const Eigen::Matrix3d rotation_base_world = pinocchio_data_->oMf[base_id].rotation().transpose();
  jacobian.resize(6, static_cast<Eigen::Index>(num_joints_));
  for (size_t index = 0; index < num_joints_; ++index)
  {
    const Eigen::Index column = controller_velocity_indices_[index];
    // Both Pinocchio and the controller store spatial motion as [linear, angular].
    jacobian.block<3, 1>(0, static_cast<Eigen::Index>(index)) =
      rotation_base_world * pinocchio_jacobian.block<3, 1>(0, column);
    jacobian.block<3, 1>(3, static_cast<Eigen::Index>(index)) =
      rotation_base_world * pinocchio_jacobian.block<3, 1>(3, column);
  }
  return jacobian.allFinite();
}

bool AdmittanceRule::cartesian_to_joint_delta(
  const Eigen::VectorXd & positions, const Eigen::Matrix<double, 6, 1> & cartesian,
  const std::string & frame_name, Eigen::VectorXd & joints,
  const Eigen::VectorXd * nullspace_acceleration)
{
  std::vector<double> position_vector(
    positions.data(), positions.data() + positions.size());
  if (!update_pinocchio_kinematics(position_vector))
  {
    return false;
  }
  Eigen::Matrix<double, 6, Eigen::Dynamic> jacobian;
  if (!get_frame_jacobian(frame_name, jacobian))
  {
    return false;
  }
  const double alpha = std::max(0.0, parameters_.kinematics.alpha);
  Eigen::VectorXd inverse_weights = Eigen::VectorXd::Ones(jacobian.cols());
  const auto & joint_motion_weights = parameters_.admittance.joint_motion_weights;
  if (!joint_motion_weights.empty())
  {
    if (joint_motion_weights.size() != static_cast<size_t>(jacobian.cols()))
    {
      return false;
    }
    for (Eigen::Index i = 0; i < jacobian.cols(); ++i)
    {
      const double weight = joint_motion_weights[static_cast<size_t>(i)];
      if (!std::isfinite(weight) || weight <= 0.0)
      {
        return false;
      }
      inverse_weights[i] = 1.0 / weight;
    }
  }
  const double soft_zone = parameters_.admittance.joint_limit_soft_zone;
  const double margin = parameters_.admittance.joint_limit_margin;
  const double max_weight = parameters_.admittance.joint_limit_max_weight;
  if (soft_zone > 0.0)
  {
    for (Eigen::Index i = 0; i < jacobian.cols(); ++i)
    {
      const double lower = controller_position_lower_limits_[i] + margin;
      const double upper = controller_position_upper_limits_[i] - margin;
      if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper)
      {
        continue;
      }
      const double distance = std::min(positions[i] - lower, upper - positions[i]);
      const double normalized = std::clamp(distance / soft_zone, 0.0, 1.0);
      const double proximity = 1.0 - normalized;
      const double weight = 1.0 + (max_weight - 1.0) * proximity * proximity;
      inverse_weights[i] /= weight;
    }
  }
  const Eigen::MatrixXd weighted_jacobian_transpose =
    inverse_weights.asDiagonal() * jacobian.transpose();
  const Eigen::Matrix<double, 6, 6> regularized = jacobian * weighted_jacobian_transpose +
    alpha * alpha * Eigen::Matrix<double, 6, 6>::Identity();
  const Eigen::Matrix<double, Eigen::Dynamic, 6> pseudoinverse =
    weighted_jacobian_transpose * regularized.ldlt().solve(
      Eigen::Matrix<double, 6, 6>::Identity());
  if (parameters_.admittance.constrain_eef_orientation)
  {
    // Strict task priority: orientation is solved first. Translation is then
    // solved only inside the rotational task's null space, so an XYZ command
    // cannot be achieved by tilting the tool.
    const Eigen::Matrix<double, 3, Eigen::Dynamic> angular_jacobian =
      jacobian.bottomRows<3>();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> linear_jacobian =
      jacobian.topRows<3>();
    const Eigen::MatrixXd weighted_angular_transpose =
      inverse_weights.asDiagonal() * angular_jacobian.transpose();
    const Eigen::Matrix3d angular_regularized =
      angular_jacobian * weighted_angular_transpose +
      alpha * alpha * Eigen::Matrix3d::Identity();
    const Eigen::MatrixXd angular_pseudoinverse =
      weighted_angular_transpose *
      angular_regularized.ldlt().solve(Eigen::Matrix3d::Identity());
    const Eigen::MatrixXd orientation_nullspace =
      Eigen::MatrixXd::Identity(jacobian.cols(), jacobian.cols()) -
      angular_pseudoinverse * angular_jacobian;

    joints = angular_pseudoinverse * cartesian.tail<3>();
    const Eigen::MatrixXd nullspace_weight =
      orientation_nullspace * inverse_weights.asDiagonal() * orientation_nullspace.transpose();
    const Eigen::MatrixXd translation_transpose =
      nullspace_weight * linear_jacobian.transpose();
    const Eigen::Matrix3d translation_regularized =
      linear_jacobian * translation_transpose +
      alpha * alpha * Eigen::Matrix3d::Identity();
    const Eigen::MatrixXd translation_pseudoinverse =
      translation_transpose *
      translation_regularized.ldlt().solve(Eigen::Matrix3d::Identity());
    joints += translation_pseudoinverse *
      (cartesian.head<3>() - linear_jacobian * joints);

    if (nullspace_acceleration != nullptr)
    {
      if (nullspace_acceleration->size() != jacobian.cols())
      {
        return false;
      }
      const Eigen::MatrixXd task_nullspace =
        orientation_nullspace -
        translation_pseudoinverse * linear_jacobian * orientation_nullspace;
      joints += task_nullspace * (*nullspace_acceleration);
    }
    return joints.allFinite();
  }

  joints = pseudoinverse * cartesian;
  if (nullspace_acceleration != nullptr)
  {
    if (nullspace_acceleration->size() != jacobian.cols())
    {
      return false;
    }
    const Eigen::MatrixXd nullspace_projector =
      Eigen::MatrixXd::Identity(jacobian.cols(), jacobian.cols()) - pseudoinverse * jacobian;
    joints += nullspace_projector * (*nullspace_acceleration);
  }
  return joints.allFinite();
}

bool AdmittanceRule::joint_to_cartesian_delta(
  const Eigen::VectorXd & positions, const Eigen::VectorXd & joints,
  const std::string & frame_name, Eigen::Matrix<double, 6, 1> & cartesian)
{
  std::vector<double> position_vector(
    positions.data(), positions.data() + positions.size());
  if (!update_pinocchio_kinematics(position_vector))
  {
    return false;
  }
  Eigen::Matrix<double, 6, Eigen::Dynamic> jacobian;
  if (!get_frame_jacobian(frame_name, jacobian) || joints.size() != jacobian.cols())
  {
    return false;
  }
  cartesian = jacobian * joints;
  return cartesian.allFinite();
}

bool AdmittanceRule::calculate_frame_kinematics(
  const std::vector<double> & positions, const std::string & frame_name,
  Eigen::Isometry3d & transform, Eigen::Matrix<double, 6, Eigen::Dynamic> & jacobian)
{
  return update_pinocchio_kinematics(positions) && get_frame_transform(frame_name, transform) &&
         get_frame_jacobian(frame_name, jacobian);
}

controller_interface::return_type AdmittanceRule::reset(const size_t num_joints)
{
  kinematics_cache_valid_ = false;
  cached_kinematics_positions_.clear();
  // reset state message fields
  state_message_.joint_state.name.assign(num_joints, "");
  state_message_.joint_state.position.assign(num_joints, 0);
  state_message_.joint_state.velocity.assign(num_joints, 0);
  state_message_.joint_state.effort.assign(num_joints, 0);
  for (size_t i = 0; i < parameters_.joints.size(); ++i)
  {
    state_message_.joint_state.name = parameters_.joints;
  }
  state_message_.mass.data.resize(NUM_CARTESIAN_DOF, 0.0);
  state_message_.selected_axes.data.resize(NUM_CARTESIAN_DOF, 0);
  state_message_.damping.data.resize(NUM_CARTESIAN_DOF, 0);
  state_message_.stiffness.data.resize(NUM_CARTESIAN_DOF, 0);
  state_message_.wrench_base.header.frame_id = parameters_.kinematics.base;
  state_message_.admittance_velocity.header.frame_id = parameters_.kinematics.base;
  state_message_.admittance_acceleration.header.frame_id = parameters_.kinematics.base;

  // reset admittance state
  admittance_state_ = AdmittanceState(num_joints);

  // reset transforms and rotations
  admittance_transforms_ = AdmittanceTransforms();

  // reset forces
  wrench_world_.setZero();
  end_effector_weight_.setZero();
  observer_impulse_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(num_joints));
  observer_residual_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(num_joints));
  joint_torque_bias_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(num_joints));
  joint_torque_bias_capture_requested_.store(false);
  z_axis_locked_.store(parameters_.admittance.constrain_eef_z_motion);
  momentum_observer_initialized_ = false;
  move_and_stay_quiet_time_ = 0.0;
  move_and_stay_active_time_ = 0.0;
  move_and_stay_latched_ = false;
  upward_motion_enabled_ = false;
  latched_nullspace_offset_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(num_joints));

  // load/initialize Eigen types from parameters
  apply_parameters_update();

  return controller_interface::return_type::OK;
}

void AdmittanceRule::apply_parameters_update()
{
  if (parameter_handler_->is_old(parameters_))
  {
    parameters_ = parameter_handler_->get_params();
  }
  // update param values
  end_effector_weight_[2] = -parameters_.gravity_compensation.CoG.force;
  vec_to_eigen(parameters_.gravity_compensation.CoG.pos, cog_pos_);
  vec_to_eigen(parameters_.admittance.mass, admittance_state_.mass);
  vec_to_eigen(parameters_.admittance.stiffness, admittance_state_.stiffness);
  vec_to_eigen(parameters_.admittance.selected_axes, admittance_state_.selected_axes);

  const auto & configured_observer_gains =
    parameters_.joint_effort_wrench_estimator.observer_gains;
  if (configured_observer_gains.size() != 1 &&
      configured_observer_gains.size() != num_joints_)
  {
    throw std::runtime_error(
      "joint_effort_wrench_estimator.observer_gains must contain one value or one value per "
      "controller joint");
  }
  observer_gains_.resize(static_cast<Eigen::Index>(num_joints_));
  if (configured_observer_gains.size() == 1)
  {
    observer_gains_.setConstant(configured_observer_gains.front());
  }
  else
  {
    for (size_t index = 0; index < num_joints_; ++index)
    {
      observer_gains_[static_cast<Eigen::Index>(index)] = configured_observer_gains[index];
    }
  }

  const auto & explicit_damping = parameters_.admittance.damping;
  if (!explicit_damping.empty() && explicit_damping.size() != NUM_CARTESIAN_DOF)
  {
    throw std::runtime_error("admittance.damping must be empty or contain exactly six values");
  }

  for (size_t i = 0; i < NUM_CARTESIAN_DOF; ++i)
  {
    auto idx = static_cast<Eigen::Index>(i);
    admittance_state_.mass_inv[idx] = 1.0 / parameters_.admittance.mass[i];
    admittance_state_.damping[idx] = explicit_damping.empty()
      ? parameters_.admittance.damping_ratio[i] * 2 *
          sqrt(admittance_state_.mass[idx] * admittance_state_.stiffness[idx])
      : explicit_damping[i];
  }
}

bool AdmittanceRule::get_all_transforms(
  const trajectory_msgs::msg::JointTrajectoryPoint & current_joint_state,
  const trajectory_msgs::msg::JointTrajectoryPoint & reference_joint_state)
{
  bool success = update_pinocchio_kinematics(reference_joint_state.positions);
  success &= get_frame_transform(
    parameters_.ft_sensor.frame.id, admittance_transforms_.ref_base_ft_);

  success &= update_pinocchio_kinematics(current_joint_state.positions);
  success &= get_frame_transform(parameters_.ft_sensor.frame.id, admittance_transforms_.base_ft_);
  success &= get_frame_transform(parameters_.kinematics.tip, admittance_transforms_.base_tip_);
  success &= get_frame_transform(
    parameters_.fixed_world_frame.frame.id, admittance_transforms_.world_base_);
  success &= get_frame_transform(
    parameters_.gravity_compensation.frame.id, admittance_transforms_.base_cog_);
  success &= get_frame_transform(parameters_.control.frame.id, admittance_transforms_.base_control_);

  return success;
}

bool AdmittanceRule::compute_joint_torque_terms(
  const trajectory_msgs::msg::JointTrajectoryPoint & current_joint_state,
  const Eigen::VectorXd & acceleration, JointTorqueTerms & terms)
{
  if (current_joint_state.positions.size() != num_joints_ ||
      current_joint_state.velocities.size() != num_joints_ ||
      acceleration.size() != static_cast<Eigen::Index>(num_joints_))
  {
    return false;
  }

  Eigen::VectorXd model_inverse_dynamics;
  if (!compute_joint_model_torque(current_joint_state, acceleration, model_inverse_dynamics))
  {
    return false;
  }

  pinocchio_v_.setZero();
  pinocchio_a_.setZero();
  for (size_t index = 0; index < num_joints_; ++index)
  {
    if (!std::isfinite(current_joint_state.velocities[index]) ||
        !std::isfinite(acceleration[static_cast<Eigen::Index>(index)]))
    {
      return false;
    }
    const Eigen::Index model_index = controller_velocity_indices_[index];
    pinocchio_v_[model_index] = current_joint_state.velocities[index];
    pinocchio_a_[model_index] = acceleration[static_cast<Eigen::Index>(index)];
  }

  pinocchio::crba(pinocchio_model_, *pinocchio_data_, pinocchio_q_);
  pinocchio_data_->M.triangularView<Eigen::StrictlyLower>() =
    pinocchio_data_->M.transpose().triangularView<Eigen::StrictlyLower>();
  const Eigen::MatrixXd model_coriolis = pinocchio::computeCoriolisMatrix(
    pinocchio_model_, *pinocchio_data_, pinocchio_q_, pinocchio_v_);
  const Eigen::VectorXd model_gravity = pinocchio::computeGeneralizedGravity(
    pinocchio_model_, *pinocchio_data_, pinocchio_q_);
  const Eigen::Index joint_count = static_cast<Eigen::Index>(num_joints_);
  terms.mass.resize(joint_count, joint_count);
  terms.coriolis.resize(joint_count, joint_count);
  terms.gravity.resize(joint_count);
  terms.viscous.resize(joint_count);
  const auto & damping_override = parameters_.joint_effort_wrench_estimator.joint_viscous_damping;
  if (!damping_override.empty() && damping_override.size() != num_joints_)
  {
    return false;
  }
  for (size_t row = 0; row < num_joints_; ++row)
  {
    const Eigen::Index controller_row = static_cast<Eigen::Index>(row);
    const Eigen::Index model_row = controller_velocity_indices_[row];
    terms.gravity[controller_row] = model_gravity[model_row];
    const double viscous_damping = damping_override.empty()
      ? pinocchio_model_.damping[model_row]
      : damping_override[row];
    terms.viscous[controller_row] = viscous_damping * pinocchio_v_[model_row];
    for (size_t column = 0; column < num_joints_; ++column)
    {
      const Eigen::Index controller_column = static_cast<Eigen::Index>(column);
      const Eigen::Index model_column = controller_velocity_indices_[column];
      terms.mass(controller_row, controller_column) = pinocchio_data_->M(model_row, model_column);
      terms.coriolis(controller_row, controller_column) =
        model_coriolis(model_row, model_column);
    }
  }

  terms.total.resize(joint_count);
  for (size_t index = 0; index < num_joints_; ++index)
  {
    const Eigen::Index controller_index = static_cast<Eigen::Index>(index);
    terms.total[controller_index] = model_inverse_dynamics[controller_index];
  }
  return terms.mass.allFinite() && terms.coriolis.allFinite() && terms.gravity.allFinite() &&
         terms.viscous.allFinite() && terms.total.allFinite();
}

bool AdmittanceRule::compute_joint_model_torque(
  const trajectory_msgs::msg::JointTrajectoryPoint & current_joint_state,
  const Eigen::VectorXd & acceleration, Eigen::VectorXd & model_torque)
{
  if (current_joint_state.positions.size() != num_joints_ ||
      current_joint_state.velocities.size() != num_joints_ ||
      acceleration.size() != static_cast<Eigen::Index>(num_joints_) ||
      !update_pinocchio_kinematics(current_joint_state.positions))
  {
    return false;
  }
  pinocchio_v_.setZero();
  pinocchio_a_.setZero();
  for (size_t index = 0; index < num_joints_; ++index)
  {
    if (!std::isfinite(current_joint_state.velocities[index]) ||
        !std::isfinite(acceleration[static_cast<Eigen::Index>(index)]))
    {
      return false;
    }
    const Eigen::Index model_index = controller_velocity_indices_[index];
    pinocchio_v_[model_index] = current_joint_state.velocities[index];
    pinocchio_a_[model_index] = acceleration[static_cast<Eigen::Index>(index)];
  }
  const Eigen::VectorXd inverse_dynamics = pinocchio::rnea(
    pinocchio_model_, *pinocchio_data_, pinocchio_q_, pinocchio_v_, pinocchio_a_);
  const auto & damping_override = parameters_.joint_effort_wrench_estimator.joint_viscous_damping;
  if (!damping_override.empty() && damping_override.size() != num_joints_)
  {
    return false;
  }
  model_torque.resize(static_cast<Eigen::Index>(num_joints_));
  for (size_t index = 0; index < num_joints_; ++index)
  {
    const Eigen::Index model_index = controller_velocity_indices_[index];
    const double damping = damping_override.empty() ? pinocchio_model_.damping[model_index]
                                                     : damping_override[index];
    model_torque[static_cast<Eigen::Index>(index)] =
      inverse_dynamics[model_index] + damping * pinocchio_v_[model_index];
  }
  return model_torque.allFinite();
}

void AdmittanceRule::invalidate_momentum_observer()
{
  momentum_observer_initialized_ = false;
  if (observer_impulse_.size() > 0)
  {
    observer_impulse_.setZero();
  }
  if (observer_residual_.size() > 0)
  {
    observer_residual_.setZero();
  }
}

bool AdmittanceRule::compute_joint_momentum_terms(
  const trajectory_msgs::msg::JointTrajectoryPoint & current_joint_state,
  Eigen::VectorXd & momentum, Eigen::VectorXd & known_impulse_rate)
{
  if (!pinocchio_data_ || current_joint_state.positions.size() != num_joints_ ||
      current_joint_state.velocities.size() != num_joints_ ||
      !update_pinocchio_kinematics(current_joint_state.positions))
  {
    return false;
  }

  pinocchio_v_.setZero();
  for (size_t index = 0; index < num_joints_; ++index)
  {
    if (!std::isfinite(current_joint_state.velocities[index]))
    {
      return false;
    }
    pinocchio_v_[controller_velocity_indices_[index]] = current_joint_state.velocities[index];
  }

  pinocchio::crba(pinocchio_model_, *pinocchio_data_, pinocchio_q_);
  pinocchio_data_->M.triangularView<Eigen::StrictlyLower>() =
    pinocchio_data_->M.transpose().triangularView<Eigen::StrictlyLower>();
  const Eigen::MatrixXd model_coriolis = pinocchio::computeCoriolisMatrix(
    pinocchio_model_, *pinocchio_data_, pinocchio_q_, pinocchio_v_);
  const Eigen::VectorXd model_gravity = pinocchio::computeGeneralizedGravity(
    pinocchio_model_, *pinocchio_data_, pinocchio_q_);

  const auto & damping_override = parameters_.joint_effort_wrench_estimator.joint_viscous_damping;
  if (!damping_override.empty() && damping_override.size() != num_joints_)
  {
    return false;
  }

  const Eigen::Index joint_count = static_cast<Eigen::Index>(num_joints_);
  momentum = Eigen::VectorXd::Zero(joint_count);
  known_impulse_rate = Eigen::VectorXd::Zero(joint_count);
  for (size_t row = 0; row < num_joints_; ++row)
  {
    const Eigen::Index controller_row = static_cast<Eigen::Index>(row);
    const Eigen::Index model_row = controller_velocity_indices_[row];
    for (size_t column = 0; column < num_joints_; ++column)
    {
      const Eigen::Index model_column = controller_velocity_indices_[column];
      const double velocity = pinocchio_v_[model_column];
      momentum[controller_row] += pinocchio_data_->M(model_row, model_column) * velocity;
      known_impulse_rate[controller_row] += model_coriolis(model_column, model_row) * velocity;
    }
    const double viscous_damping = damping_override.empty()
      ? pinocchio_model_.damping[model_row]
      : damping_override[row];
    known_impulse_rate[controller_row] -=
      model_gravity[model_row] + viscous_damping * pinocchio_v_[model_row];
  }
  return momentum.allFinite() && known_impulse_rate.allFinite();
}

bool AdmittanceRule::estimate_wrench_from_joint_efforts(
  const trajectory_msgs::msg::JointTrajectoryPoint & current_joint_state,
  const std::vector<double> & joint_efforts, const std::string & link_name, double damping,
  double period, geometry_msgs::msg::Wrench & estimated_wrench)
{
  if (!pinocchio_data_ || current_joint_state.positions.size() != num_joints_ ||
      current_joint_state.velocities.size() != num_joints_ || joint_efforts.size() != num_joints_)
  {
    invalidate_momentum_observer();
    return false;
  }
  if (!update_pinocchio_kinematics(current_joint_state.positions))
  {
    invalidate_momentum_observer();
    return false;
  }

  Eigen::VectorXd measured_tau(static_cast<Eigen::Index>(num_joints_));
  for (size_t index = 0; index < num_joints_; ++index)
  {
    if (!std::isfinite(current_joint_state.velocities[index]) ||
        !std::isfinite(joint_efforts[index]))
    {
      invalidate_momentum_observer();
      return false;
    }
    measured_tau[static_cast<Eigen::Index>(index)] = joint_efforts[index];
  }

  Eigen::VectorXd external_tau;
  if (parameters_.joint_effort_wrench_estimator.effort_mode == "external")
  {
    invalidate_momentum_observer();
    external_tau = measured_tau;
  }
  else
  {
    if (!std::isfinite(period) || period <= 0.0 ||
        observer_gains_.size() != static_cast<Eigen::Index>(num_joints_))
    {
      invalidate_momentum_observer();
      return false;
    }

    Eigen::VectorXd momentum;
    Eigen::VectorXd known_impulse_rate;
    if (!compute_joint_momentum_terms(current_joint_state, momentum, known_impulse_rate))
    {
      invalidate_momentum_observer();
      return false;
    }

    const double measured_effort_sign =
      parameters_.joint_effort_wrench_estimator.measured_effort_sign;
    Eigen::VectorXd signed_measured_tau = measured_effort_sign * measured_tau;
    if (joint_torque_bias_capture_requested_.exchange(false))
    {
      const Eigen::VectorXd zero_acceleration =
        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(num_joints_));
      Eigen::VectorXd model_torque;
      if (!compute_joint_model_torque(current_joint_state, zero_acceleration, model_torque))
      {
        invalidate_momentum_observer();
        return false;
      }
      joint_torque_bias_ = model_torque - signed_measured_tau;
      invalidate_momentum_observer();
    }
    signed_measured_tau += joint_torque_bias_;
    if (!momentum_observer_initialized_)
    {
      observer_impulse_ = momentum;
      observer_residual_.setZero();
      momentum_observer_initialized_ = true;
    }
    else
    {
      observer_impulse_ +=
        period * (signed_measured_tau + known_impulse_rate + observer_residual_);
      observer_residual_ =
        observer_gains_.cwiseProduct(momentum - observer_impulse_);
    }
    if (!observer_impulse_.allFinite() || !observer_residual_.allFinite())
    {
      invalidate_momentum_observer();
      return false;
    }
    external_tau = observer_residual_;
  }

  Eigen::Matrix<double, 6, Eigen::Dynamic> jacobian(6, static_cast<Eigen::Index>(num_joints_));
  if (!get_frame_jacobian(link_name, jacobian))
  {
    invalidate_momentum_observer();
    return false;
  }

  damping = std::max(0.0, damping);
  const double lambda_squared = damping * damping;
  const Eigen::Matrix<double, 6, 6> regularized =
    jacobian * jacobian.transpose() +
    lambda_squared * Eigen::Matrix<double, 6, 6>::Identity();
  const Eigen::Matrix<double, 6, 1> wrench_base =
    regularized.ldlt().solve(jacobian * external_tau);

  Eigen::Isometry3d transform_base_link;
  if (!wrench_base.allFinite() || !get_frame_transform(link_name, transform_base_link))
  {
    invalidate_momentum_observer();
    return false;
  }

  // The admittance rule accepts a wrench expressed in the configured sensor
  // frame and transforms it to base. The Jacobian is expressed in base, so
  // rotate the estimate back to the link frame before handing it downstream.
  const Eigen::Matrix3d rotation_link_base = transform_base_link.rotation().transpose();
  Eigen::Matrix<double, 6, 1> wrench_link;
  wrench_link.head<3>() = rotation_link_base * wrench_base.head<3>();
  wrench_link.tail<3>() = rotation_link_base * wrench_base.tail<3>();

  estimated_wrench.force.x = wrench_link[0];
  estimated_wrench.force.y = wrench_link[1];
  estimated_wrench.force.z = wrench_link[2];
  estimated_wrench.torque.x = wrench_link[3];
  estimated_wrench.torque.y = wrench_link[4];
  estimated_wrench.torque.z = wrench_link[5];
  return true;
}

// Update from reference joint states
controller_interface::return_type AdmittanceRule::update(
  const trajectory_msgs::msg::JointTrajectoryPoint & current_joint_state,
  const geometry_msgs::msg::Wrench & measured_wrench,
  const trajectory_msgs::msg::JointTrajectoryPoint & reference_joint_state,
  const rclcpp::Duration & period, trajectory_msgs::msg::JointTrajectoryPoint & desired_joint_state)
{
  const double dt = period.seconds();

  if (parameters_.enable_parameter_update_without_reactivation)
  {
    apply_parameters_update();
  }

  bool success = get_all_transforms(current_joint_state, reference_joint_state);

  // apply filter and update wrench_world_ vector
  Eigen::Matrix<double, 3, 3> rot_world_sensor =
    admittance_transforms_.world_base_.rotation() * admittance_transforms_.base_ft_.rotation();
  Eigen::Matrix<double, 3, 3> rot_world_cog =
    admittance_transforms_.world_base_.rotation() * admittance_transforms_.base_cog_.rotation();
  process_wrench_measurements(measured_wrench, rot_world_sensor, rot_world_cog);

  // transform wrench_world_ into base frame
  admittance_state_.wrench_base.block<3, 1>(0, 0) =
    admittance_transforms_.world_base_.rotation().transpose() * wrench_world_.block<3, 1>(0, 0);
  admittance_state_.wrench_base.block<3, 1>(3, 0) =
    admittance_transforms_.world_base_.rotation().transpose() * wrench_world_.block<3, 1>(3, 0);

  // Compute admittance control law
  vec_to_eigen(current_joint_state.positions, admittance_state_.current_joint_pos);
  vec_to_eigen(reference_joint_state.positions, admittance_state_.reference_joint_pos);
  if (parameters_.admittance.state_synchronization)
  {
    for (size_t i = 0; i < num_joints_; ++i)
    {
      const auto idx = static_cast<Eigen::Index>(i);
      const double measured_offset =
        current_joint_state.positions[i] - reference_joint_state.positions[i];
      const double tracking_error = admittance_state_.joint_pos[idx] - measured_offset;
      const double max_tracking_error = parameters_.admittance.max_tracking_error;
      if (max_tracking_error > 0.0 && std::abs(tracking_error) > max_tracking_error)
      {
        admittance_state_.joint_pos[idx] = measured_offset +
          std::copysign(max_tracking_error, tracking_error);
        // Resynchronize velocity only when anti-windup actually corrects a
        // tracking error. Continuously replacing the virtual velocity with a
        // near-zero measured velocity prevents spring acceleration from
        // accumulating and can leave the robot stalled away from equilibrium.
        admittance_state_.joint_vel[idx] =
          current_joint_state.velocities[i] - reference_joint_state.velocities[i];
      }
    }
  }
  admittance_state_.rot_base_control = admittance_transforms_.base_control_.rotation();
  admittance_state_.ref_trans_base_ft = admittance_transforms_.ref_base_ft_;
  admittance_state_.ft_sensor_frame = parameters_.ft_sensor.frame.id;
  success &= calculate_admittance_rule(admittance_state_, dt);

  // if a failure occurred during any kinematics interface calls, return an error and don't
  // modify the desired reference
  if (!success)
  {
    desired_joint_state = reference_joint_state;
    return controller_interface::return_type::ERROR;
  }

  // update joint desired joint state
  for (size_t i = 0; i < num_joints_; ++i)
  {
    auto idx = static_cast<Eigen::Index>(i);
    desired_joint_state.positions[i] =
      reference_joint_state.positions[i] + admittance_state_.joint_pos[idx];
    desired_joint_state.velocities[i] =
      reference_joint_state.velocities[i] + admittance_state_.joint_vel[idx];
    desired_joint_state.accelerations[i] =
      reference_joint_state.accelerations[i] + admittance_state_.joint_acc[idx];
  }

  return controller_interface::return_type::OK;
}

bool AdmittanceRule::calculate_admittance_rule(AdmittanceState & admittance_state, double dt)
{
  // Create stiffness matrix in base frame. The user-provided values of admittance_state.stiffness
  // correspond to the six diagonal elements of the stiffness matrix expressed in the control frame
  auto rot_base_control = admittance_state.rot_base_control;
  Eigen::Matrix<double, 6, 6> K = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 3, 3> K_pos = Eigen::Matrix<double, 3, 3>::Zero();
  Eigen::Matrix<double, 3, 3> K_rot = Eigen::Matrix<double, 3, 3>::Zero();
  K_pos.diagonal() = admittance_state.stiffness.block<3, 1>(0, 0);
  K_rot.diagonal() = admittance_state.stiffness.block<3, 1>(3, 0);
  // Transform to the control frame
  // A reference is here:  https://users.wpi.edu/~jfu2/rbe502/files/force_control.pdf
  // Force Control by Luigi Villani and Joris De Schutter
  // Page 200
  K_pos = rot_base_control * K_pos * rot_base_control.transpose();
  K_rot = rot_base_control * K_rot * rot_base_control.transpose();
  K.block<3, 3>(0, 0) = K_pos;
  K.block<3, 3>(3, 3) = K_rot;

  // The same for damping
  Eigen::Matrix<double, 6, 6> D = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 3, 3> D_pos = Eigen::Matrix<double, 3, 3>::Zero();
  Eigen::Matrix<double, 3, 3> D_rot = Eigen::Matrix<double, 3, 3>::Zero();
  D_pos.diagonal() = admittance_state.damping.block<3, 1>(0, 0);
  D_rot.diagonal() = admittance_state.damping.block<3, 1>(3, 0);
  D_pos = rot_base_control * D_pos * rot_base_control.transpose();
  D_rot = rot_base_control * D_rot * rot_base_control.transpose();
  D.block<3, 3>(0, 0) = D_pos;
  D.block<3, 3>(3, 3) = D_rot;

  // calculate admittance relative offset in base frame
  Eigen::Isometry3d desired_trans_base_ft;
  std::vector<double> current_position(
    admittance_state.current_joint_pos.data(),
    admittance_state.current_joint_pos.data() + admittance_state.current_joint_pos.size());
  bool success = update_pinocchio_kinematics(current_position) &&
    get_frame_transform(admittance_state.ft_sensor_frame, desired_trans_base_ft);
  if (!success)
  {
    return false;
  }
  Eigen::Matrix<double, 6, 1> X;
  X.block<3, 1>(0, 0) =
    desired_trans_base_ft.translation() - admittance_state.ref_trans_base_ft.translation();
  auto R_ref = admittance_state.ref_trans_base_ft.rotation();
  auto R_desired = desired_trans_base_ft.rotation();
  const Eigen::Matrix3d rotation_error = R_desired * R_ref.transpose();
  X.block<3, 1>(3, 0) = pinocchio::log3(rotation_error);
  admittance_state.admittance_position.setIdentity();
  admittance_state.admittance_position.translation() = X.block<3, 1>(0, 0);
  admittance_state.admittance_position.linear() = rotation_error;

  // get admittance relative velocity
  auto X_dot = Eigen::Matrix<double, 6, 1>(admittance_state.admittance_velocity.data());

  // external force expressed in the base frame
  auto F_base = admittance_state.wrench_base;

  if (z_axis_locked_.load())
  {
    F_base[2] = 0.0;
  }

  if (parameters_.admittance.move_and_stay.enabled)
  {
    const double upward_start =
      parameters_.admittance.move_and_stay.upward_force_start_threshold;
    const double upward_stop =
      parameters_.admittance.move_and_stay.upward_force_stop_threshold;
    if (upward_start > 0.0)
    {
      // "Up" is defined by base-frame +Z, independent of the rotating probe
      // control frame. Hysteresis rejects the steady gel reaction while still
      // permitting a deliberate, larger upward pull.
      if (upward_stop > upward_start)
      {
        return false;
      }
      if (upward_motion_enabled_)
      {
        if (F_base[2] <= upward_stop)
        {
          upward_motion_enabled_ = false;
        }
      }
      else if (F_base[2] >= upward_start)
      {
        upward_motion_enabled_ = true;
      }

      if (!upward_motion_enabled_ && F_base[2] > 0.0)
      {
        F_base[2] = 0.0;
      }
    }
    else
    {
      upward_motion_enabled_ = false;
    }
  }
  else
  {
    upward_motion_enabled_ = false;
  }

  // zero out any forces in the control frame
  Eigen::Matrix<double, 6, 1> F_control;
  F_control.block<3, 1>(0, 0) = rot_base_control.transpose() * F_base.block<3, 1>(0, 0);
  F_control.block<3, 1>(3, 0) = rot_base_control.transpose() * F_base.block<3, 1>(3, 0);
  F_control = F_control.cwiseProduct(admittance_state.selected_axes);

  if (parameters_.admittance.move_and_stay.enabled)
  {
    bool wrench_is_quiet = true;
    for (Eigen::Index i = 0; i < 6; ++i)
    {
      const double release_threshold = i < 3
        ? parameters_.admittance.move_and_stay.force_deadband[static_cast<size_t>(i)]
        : parameters_.admittance.move_and_stay.torque_deadband[static_cast<size_t>(i - 3)];
      const double magnitude = std::abs(F_control[i]);
      if (magnitude <= release_threshold)
      {
        F_control[i] = 0.0;
      }
      else
      {
        // The threshold is only a contact-release detector. Do not subtract it
        // from an active wrench: the full operator-applied wrench drives motion.
        wrench_is_quiet = false;
      }
    }

    if (parameters_.admittance.constrain_eef_orientation)
    {
      // Latch translation only. A full joint-space latch would also freeze the
      // orientation correction, which is why the constrained path must keep
      // running through IK even after contact is released.
      if (move_and_stay_latched_)
      {
        move_and_stay_active_time_ = wrench_is_quiet ? 0.0 : move_and_stay_active_time_ + dt;
        if (move_and_stay_active_time_ >= parameters_.admittance.move_and_stay.restart_time)
        {
          move_and_stay_latched_ = false;
          move_and_stay_active_time_ = 0.0;
          move_and_stay_quiet_time_ = 0.0;
        }
        else
        {
          // Suppress isolated force spikes until restart hysteresis confirms
          // intentional contact. Angular correction remains active below.
          F_control.head<3>().setZero();
        }
      }

      if (!move_and_stay_latched_)
      {
        if (wrench_is_quiet)
        {
          move_and_stay_quiet_time_ += dt;
          if (move_and_stay_quiet_time_ >= parameters_.admittance.move_and_stay.settle_time)
          {
            move_and_stay_latched_ = true;
            move_and_stay_active_time_ = 0.0;
            F_control.head<3>().setZero();
          }
        }
        else
        {
          move_and_stay_quiet_time_ = 0.0;
          move_and_stay_active_time_ = 0.0;
        }
      }
    }
    else
    {
      if (move_and_stay_latched_)
      {
        if (wrench_is_quiet)
        {
          move_and_stay_active_time_ = 0.0;
        }
        else
        {
          move_and_stay_active_time_ += dt;
        }

        if (move_and_stay_active_time_ < parameters_.admittance.move_and_stay.restart_time)
        {
          // Remain in the latched hold through isolated estimator spikes. An
          // intentional operator input must remain above the hysteretic restart
          // threshold continuously before integration resumes.
          admittance_state.joint_pos = latched_nullspace_offset_;
          admittance_state.joint_vel.setZero();
          admittance_state.joint_acc.setZero();
          admittance_state.admittance_velocity.setZero();
          admittance_state.admittance_acceleration.setZero();
          return success;
        }

        move_and_stay_latched_ = false;
        move_and_stay_active_time_ = 0.0;
        move_and_stay_quiet_time_ = 0.0;
      }

      if (wrench_is_quiet)
      {
        move_and_stay_quiet_time_ += dt;
        if (!move_and_stay_latched_ &&
            move_and_stay_quiet_time_ >= parameters_.admittance.move_and_stay.settle_time)
        {
          // Contact has been released. Preserve the current posture; the hold
          // block below clears virtual momentum on this and every later update.
          latched_nullspace_offset_ = admittance_state.joint_pos;
          move_and_stay_latched_ = true;
        }
        if (move_and_stay_latched_)
        {
          // state_synchronization refreshes measured velocity before every call to
          // this function. A one-shot reset therefore allows velocity and
          // nullspace acceleration to re-enter on the next update and causes a
          // slow post-release drift. While released, make this a true hold state:
          // continuously preserve the latched command and bypass integration.
          admittance_state.joint_pos = latched_nullspace_offset_;
          admittance_state.joint_vel.setZero();
          admittance_state.joint_acc.setZero();
          admittance_state.admittance_velocity.setZero();
          admittance_state.admittance_acceleration.setZero();
          return success;
        }
      }
      else
      {
        move_and_stay_quiet_time_ = 0.0;
        move_and_stay_active_time_ = 0.0;
        move_and_stay_latched_ = false;
      }
    }
  }
  else
  {
    move_and_stay_quiet_time_ = 0.0;
    move_and_stay_active_time_ = 0.0;
    move_and_stay_latched_ = false;
    latched_nullspace_offset_.setZero();
  }
  F_base.block<3, 1>(0, 0) = rot_base_control * F_control.block<3, 1>(0, 0);
  F_base.block<3, 1>(3, 0) = rot_base_control * F_control.block<3, 1>(3, 0);

  // Compute admittance control law in the base frame: F = M*x_ddot + D*x_dot + K*x
  Eigen::Matrix<double, 6, 1> X_ddot =
    admittance_state.mass_inv.cwiseProduct(F_base - D * X_dot - K * X);
  if (z_axis_locked_.load())
  {
    X_ddot[2] = 0.0;
  }
  if (parameters_.admittance.constrain_eef_orientation && move_and_stay_latched_)
  {
    X_ddot.head<3>().setZero();
  }
  if (parameters_.admittance.constrain_eef_orientation)
  {
    // The activation/reference orientation is a kinematic task, not a
    // rotational admittance spring. Ignore applied torque and continuously
    // command the angular acceleration required to remove orientation error.
    // Critical damping at 80 s^-2 gives a responsive lock without adding more
    // launch-time tuning knobs; the normal Cartesian/joint limits below remain
    // the final safety bounds.
    constexpr double orientation_error_gain = 80.0;
    constexpr double angular_velocity_gain = 18.0;
    X_ddot.tail<3>() =
      -orientation_error_gain * X.tail<3>() - angular_velocity_gain * X_dot.tail<3>();
  }
  const double max_cartesian_acceleration =
    parameters_.admittance.max_cartesian_acceleration;
  if (max_cartesian_acceleration > 0.0)
  {
    X_ddot = X_ddot.cwiseMax(-max_cartesian_acceleration)
               .cwiseMin(max_cartesian_acceleration);
  }
  Eigen::VectorXd nullspace_acceleration = Eigen::VectorXd::Zero(
    admittance_state.joint_pos.size());
  const double nullspace_stiffness = parameters_.admittance.nullspace_stiffness;
  if (nullspace_stiffness > 0.0)
  {
    const double nullspace_damping = 2.0 * parameters_.admittance.nullspace_damping_ratio *
      std::sqrt(nullspace_stiffness);
    const Eigen::VectorXd nullspace_error =
      admittance_state.joint_pos - latched_nullspace_offset_;
    nullspace_acceleration = -nullspace_stiffness * nullspace_error -
      nullspace_damping * admittance_state.joint_vel;
  }
  success &= cartesian_to_joint_delta(
    admittance_state.current_joint_pos, X_ddot, admittance_state.ft_sensor_frame,
    admittance_state.joint_acc,
    nullspace_stiffness > 0.0 ? &nullspace_acceleration : nullptr);

  // add damping if cartesian velocity falls below threshold
  for (int64_t i = 0; i < admittance_state.joint_acc.size(); ++i)
  {
    admittance_state.joint_acc[i] -=
      parameters_.admittance.joint_damping * admittance_state.joint_vel[i];
  }

  const double max_joint_acceleration = parameters_.admittance.max_joint_acceleration;
  if (max_joint_acceleration > 0.0)
  {
    admittance_state.joint_acc = admittance_state.joint_acc
      .cwiseMax(-max_joint_acceleration).cwiseMin(max_joint_acceleration);
  }

  // Smoothly suppress only motion toward a bounded physical joint limit. Motion
  // back into the usable range remains fully available. This is applied after
  // Cartesian and nullspace terms have been combined so neither can push a
  // bounded joint farther outward.
  const double joint_limit_margin = parameters_.admittance.joint_limit_margin;
  const double joint_limit_soft_zone = parameters_.admittance.joint_limit_soft_zone;
  for (Eigen::Index i = 0; i < admittance_state.joint_acc.size(); ++i)
  {
    // Never jump a joint on activation if it already starts inside the reserved
    // margin. In that case its reference becomes the outward boundary and only
    // motion back toward the normal usable range is allowed.
    const double lower = std::min(
      controller_position_lower_limits_[i] + joint_limit_margin,
      admittance_state.reference_joint_pos[i]);
    const double upper = std::max(
      controller_position_upper_limits_[i] - joint_limit_margin,
      admittance_state.reference_joint_pos[i]);
    if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper)
    {
      continue;
    }
    const double commanded_position =
      admittance_state.reference_joint_pos[i] + admittance_state.joint_pos[i];
    const bool toward_lower = admittance_state.joint_acc[i] < 0.0;
    const double distance = toward_lower ? commanded_position - lower : upper - commanded_position;
    if (distance <= 0.0)
    {
      admittance_state.joint_acc[i] = 0.0;
      if ((toward_lower && admittance_state.joint_vel[i] < 0.0) ||
          (!toward_lower && admittance_state.joint_vel[i] > 0.0))
      {
        admittance_state.joint_vel[i] = 0.0;
      }
    }
    else if (joint_limit_soft_zone > 0.0 && distance < joint_limit_soft_zone)
    {
      const double scale = std::clamp(distance / joint_limit_soft_zone, 0.0, 1.0);
      admittance_state.joint_acc[i] *= scale * scale * (3.0 - 2.0 * scale);
    }
  }

  // integrate motion in joint space
  admittance_state.joint_vel += (admittance_state.joint_acc) * dt;
  if (parameters_.admittance.constrain_eef_orientation)
  {
    // Acceleration-level task priority alone cannot remove angular momentum
    // already present in the integrated joint velocity. Re-project every
    // velocity command through the same hierarchical IK before integrating
    // position: orientation remains the primary task and XYZ velocity is
    // retained only where it does not tilt the tool.
    Eigen::Matrix<double, 6, 1> constrained_cartesian_velocity;
    bool constraint_success = joint_to_cartesian_delta(
      admittance_state.current_joint_pos, admittance_state.joint_vel,
      admittance_state.ft_sensor_frame, constrained_cartesian_velocity);
    constexpr double orientation_velocity_gain = 8.0;
    if (move_and_stay_latched_)
    {
      constrained_cartesian_velocity.head<3>().setZero();
    }
    constrained_cartesian_velocity.tail<3>() =
      -orientation_velocity_gain * X.tail<3>();
    Eigen::VectorXd constrained_joint_velocity;
    constraint_success = constraint_success && cartesian_to_joint_delta(
      admittance_state.current_joint_pos, constrained_cartesian_velocity,
      admittance_state.ft_sensor_frame, constrained_joint_velocity);
    success &= constraint_success;
    if (constraint_success)
    {
      admittance_state.joint_vel = constrained_joint_velocity;
    }
  }
  if (z_axis_locked_.load())
  {
    // Remove existing base-Z momentum as well as new Z acceleration. Re-solving
    // the Cartesian velocity preserves the remaining enabled motion instead of
    // freezing the complete joint posture.
    Eigen::Matrix<double, 6, 1> z_locked_cartesian_velocity;
    bool z_lock_success = joint_to_cartesian_delta(
      admittance_state.current_joint_pos, admittance_state.joint_vel,
      admittance_state.ft_sensor_frame, z_locked_cartesian_velocity);
    z_locked_cartesian_velocity[2] = 0.0;
    Eigen::VectorXd z_locked_joint_velocity;
    z_lock_success = z_lock_success && cartesian_to_joint_delta(
      admittance_state.current_joint_pos, z_locked_cartesian_velocity,
      admittance_state.ft_sensor_frame, z_locked_joint_velocity);
    success &= z_lock_success;
    if (z_lock_success)
    {
      admittance_state.joint_vel = z_locked_joint_velocity;
    }
  }
  const double max_joint_velocity = parameters_.admittance.max_joint_velocity;
  if (max_joint_velocity > 0.0)
  {
    admittance_state.joint_vel = admittance_state.joint_vel
      .cwiseMax(-max_joint_velocity).cwiseMin(max_joint_velocity);
  }
  for (Eigen::Index i = 0; i < admittance_state.joint_vel.size(); ++i)
  {
    const double lower = std::min(
      controller_position_lower_limits_[i] + joint_limit_margin,
      admittance_state.reference_joint_pos[i]);
    const double upper = std::max(
      controller_position_upper_limits_[i] - joint_limit_margin,
      admittance_state.reference_joint_pos[i]);
    if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper)
    {
      continue;
    }
    const double commanded_position =
      admittance_state.reference_joint_pos[i] + admittance_state.joint_pos[i];
    const bool toward_lower = admittance_state.joint_vel[i] < 0.0;
    const double distance = toward_lower ? commanded_position - lower : upper - commanded_position;
    if (distance <= 0.0)
    {
      admittance_state.joint_vel[i] = 0.0;
    }
    else if (joint_limit_soft_zone > 0.0 && distance < joint_limit_soft_zone)
    {
      const double scale = std::clamp(distance / joint_limit_soft_zone, 0.0, 1.0);
      admittance_state.joint_vel[i] *= scale * scale * (3.0 - 2.0 * scale);
    }
  }
  admittance_state.joint_pos += admittance_state.joint_vel * dt;

  // The smooth avoidance above is the normal control path; this final clamp is
  // a roundoff/integration guard at the reserved physical boundary.
  for (Eigen::Index i = 0; i < admittance_state.joint_pos.size(); ++i)
  {
    const double lower = std::min(
      controller_position_lower_limits_[i] + joint_limit_margin,
      admittance_state.reference_joint_pos[i]);
    const double upper = std::max(
      controller_position_upper_limits_[i] - joint_limit_margin,
      admittance_state.reference_joint_pos[i]);
    if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper)
    {
      continue;
    }
    const double desired_position =
      admittance_state.reference_joint_pos[i] + admittance_state.joint_pos[i];
    const double clamped_position = std::clamp(desired_position, lower, upper);
    if (clamped_position != desired_position)
    {
      admittance_state.joint_pos[i] = clamped_position - admittance_state.reference_joint_pos[i];
      if ((desired_position > upper && admittance_state.joint_vel[i] > 0.0) ||
          (desired_position < lower && admittance_state.joint_vel[i] < 0.0))
      {
        admittance_state.joint_vel[i] = 0.0;
      }
    }
  }
  const double max_joint_displacement = parameters_.admittance.max_joint_displacement;
  if (max_joint_displacement > 0.0)
  {
    const Eigen::VectorXd unclamped = admittance_state.joint_pos;
    admittance_state.joint_pos = admittance_state.joint_pos
      .cwiseMax(-max_joint_displacement).cwiseMin(max_joint_displacement);
    for (Eigen::Index i = 0; i < admittance_state.joint_pos.size(); ++i)
    {
      if (admittance_state.joint_pos[i] != unclamped[i] &&
          admittance_state.joint_vel[i] * unclamped[i] > 0.0)
      {
        admittance_state.joint_vel[i] = 0.0;
      }
    }
  }

  // calculate admittance velocity corresponding to joint velocity ("base_link" frame)
  success &= joint_to_cartesian_delta(
    admittance_state.current_joint_pos, admittance_state.joint_vel,
    admittance_state.ft_sensor_frame, admittance_state.admittance_velocity);
  success &= joint_to_cartesian_delta(
    admittance_state.current_joint_pos, admittance_state.joint_acc,
    admittance_state.ft_sensor_frame, admittance_state.admittance_acceleration);

  return success;
}

void AdmittanceRule::process_wrench_measurements(
  const geometry_msgs::msg::Wrench & measured_wrench,
  const Eigen::Matrix<double, 3, 3> & sensor_world_rot,
  const Eigen::Matrix<double, 3, 3> & cog_world_rot)
{
  Eigen::Matrix<double, 3, 2, Eigen::ColMajor> new_wrench;
  new_wrench(0, 0) = measured_wrench.force.x;
  new_wrench(1, 0) = measured_wrench.force.y;
  new_wrench(2, 0) = measured_wrench.force.z;
  new_wrench(0, 1) = measured_wrench.torque.x;
  new_wrench(1, 1) = measured_wrench.torque.y;
  new_wrench(2, 1) = measured_wrench.torque.z;

  // transform to world frame
  Eigen::Matrix<double, 3, 2> new_wrench_base = sensor_world_rot * new_wrench;

  // apply gravity compensation
  new_wrench_base(2, 0) -= end_effector_weight_[2];
  new_wrench_base.block<3, 1>(0, 1) -= (cog_world_rot * cog_pos_).cross(end_effector_weight_);

  // apply smoothing filter
  for (Eigen::Index i = 0; i < 6; ++i)
  {
    wrench_world_(i) = filters::exponentialSmoothing(
      new_wrench_base(i), wrench_world_(i), parameters_.ft_sensor.filter_coefficient);
  }
}

const control_msgs::msg::AdmittanceControllerState & AdmittanceRule::get_controller_state()
{
  for (size_t i = 0; i < NUM_CARTESIAN_DOF; ++i)
  {
    auto idx = static_cast<Eigen::Index>(i);
    state_message_.stiffness.data[i] = admittance_state_.stiffness[idx];
    state_message_.damping.data[i] = admittance_state_.damping[idx];
    state_message_.selected_axes.data[i] = static_cast<bool>(admittance_state_.selected_axes[idx]);
    state_message_.mass.data[i] = admittance_state_.mass[idx];
  }

  for (size_t i = 0; i < parameters_.joints.size(); ++i)
  {
    auto idx = static_cast<Eigen::Index>(i);
    state_message_.joint_state.name[i] = parameters_.joints[i];
    state_message_.joint_state.position[i] = admittance_state_.joint_pos[idx];
    state_message_.joint_state.velocity[i] = admittance_state_.joint_vel[idx];
    state_message_.joint_state.effort[i] = admittance_state_.joint_acc[idx];
  }

  state_message_.wrench_base.wrench.force.x = admittance_state_.wrench_base[0];
  state_message_.wrench_base.wrench.force.y = admittance_state_.wrench_base[1];
  state_message_.wrench_base.wrench.force.z = admittance_state_.wrench_base[2];
  state_message_.wrench_base.wrench.torque.x = admittance_state_.wrench_base[3];
  state_message_.wrench_base.wrench.torque.y = admittance_state_.wrench_base[4];
  state_message_.wrench_base.wrench.torque.z = admittance_state_.wrench_base[5];

  state_message_.admittance_velocity.twist.linear.x = admittance_state_.admittance_velocity[0];
  state_message_.admittance_velocity.twist.linear.y = admittance_state_.admittance_velocity[1];
  state_message_.admittance_velocity.twist.linear.z = admittance_state_.admittance_velocity[2];
  state_message_.admittance_velocity.twist.angular.x = admittance_state_.admittance_velocity[3];
  state_message_.admittance_velocity.twist.angular.y = admittance_state_.admittance_velocity[4];
  state_message_.admittance_velocity.twist.angular.z = admittance_state_.admittance_velocity[5];

  state_message_.admittance_acceleration.twist.linear.x =
    admittance_state_.admittance_acceleration[0];
  state_message_.admittance_acceleration.twist.linear.y =
    admittance_state_.admittance_acceleration[1];
  state_message_.admittance_acceleration.twist.linear.z =
    admittance_state_.admittance_acceleration[2];
  state_message_.admittance_acceleration.twist.angular.x =
    admittance_state_.admittance_acceleration[3];
  state_message_.admittance_acceleration.twist.angular.y =
    admittance_state_.admittance_acceleration[4];
  state_message_.admittance_acceleration.twist.angular.z =
    admittance_state_.admittance_acceleration[5];

  state_message_.admittance_position = tf2::eigenToTransform(admittance_state_.admittance_position);
  state_message_.admittance_position.header.frame_id = parameters_.kinematics.base;
  state_message_.admittance_position.child_frame_id = "admittance_offset";

  state_message_.ref_trans_base_ft = tf2::eigenToTransform(admittance_state_.ref_trans_base_ft);
  state_message_.ref_trans_base_ft.header.frame_id = parameters_.kinematics.base;
  state_message_.ref_trans_base_ft.child_frame_id = parameters_.ft_sensor.frame.id;

  Eigen::Quaterniond quat(admittance_state_.rot_base_control);
  state_message_.rot_base_control.w = quat.w();
  state_message_.rot_base_control.x = quat.x();
  state_message_.rot_base_control.y = quat.y();
  state_message_.rot_base_control.z = quat.z();

  state_message_.ft_sensor_frame.data =
    admittance_state_.ft_sensor_frame;  // TODO(anyone) remove dynamic allocation here

  return state_message_;
}

template <typename T1, typename T2>
void AdmittanceRule::vec_to_eigen(const std::vector<T1> & data, T2 & matrix)
{
  for (auto col = 0; col < matrix.cols(); col++)
  {
    for (auto row = 0; row < matrix.rows(); row++)
    {
      matrix(row, col) = data[static_cast<size_t>(row + col * matrix.rows())];
    }
  }
}

}  // namespace admittance_controller

#endif  // ADMITTANCE_CONTROLLER__ADMITTANCE_RULE_IMPL_HPP_
