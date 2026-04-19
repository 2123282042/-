#include <simple_local_planner.h>

#include <pluginlib/class_list_macros.h>
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <locale.h>

namespace {

// 限制数值范围的工具函数
template <typename T>
T constrainValue(T val, T lower_bound, T upper_bound) {
    if (val < lower_bound) return lower_bound;
    if (val > upper_bound) return upper_bound;
    return val;
}

// 计算两个位姿之间的欧氏距离平方
double computeDistanceSquared(const geometry_msgs::PoseStamped& pose_a,
                               const geometry_msgs::PoseStamped& pose_b) {
    const double delta_x = pose_a.pose.position.x - pose_b.pose.position.x;
    const double delta_y = pose_a.pose.position.y - pose_b.pose.position.y;
    return delta_x * delta_x + delta_y * delta_y;
}

}  // namespace

PLUGINLIB_EXPORT_CLASS(simple_local_planner::SimpleLocalPlannerROS,
                       nav_core::BaseLocalPlanner)

namespace simple_local_planner {

SimpleLocalPlannerROS::SimpleLocalPlannerROS()
    : tf_buffer_(nullptr),
      costmap_ros_(nullptr),
      initialized_(false),
      goal_reached_(false),
      plan_cursor_(0),
      yaw_tolerance_(0.08),
      xy_goal_tolerance_(0.08),
      lookahead_distance_(0.35),
      min_lookahead_distance_(0.15),
      closest_pose_search_window_(40),
      goal_slowdown_distance_(0.5),
      heading_error_slowdown_(1.5),
      heading_error_gain_(1.8),
      curvature_gain_(0.8),
      final_heading_gain_(1.5),
      min_linear_speed_(0.04),
      max_linear_speed_(0.22),
      max_angular_speed_(0.8),
      allow_final_rotation_(true),
      rotate_in_place_heading_threshold_(1.2) {
    // 构造函数：初始化所有成员变量为默认值
}

SimpleLocalPlannerROS::~SimpleLocalPlannerROS() {
    // 析构函数：清理资源
}

void SimpleLocalPlannerROS::initialize(std::string name, tf2_ros::Buffer* tf,
                                       costmap_2d::Costmap2DROS* costmap_ros) {
    if (initialized_) {
        ROS_WARN("局部规划器已经完成初始化，跳过重复初始化");
        return;
    }

    setlocale(LC_ALL, "");

    ros::NodeHandle private_nh("~/" + name);

    tf_buffer_ = tf;
    costmap_ros_ = costmap_ros;
    base_frame_ = costmap_ros_->getBaseFrameID();

    // Load configuration parameters from parameter server
    private_nh.param("yaw_tolerance", yaw_tolerance_, yaw_tolerance_);
    private_nh.param("xy_goal_tolerance", xy_goal_tolerance_, xy_goal_tolerance_);
    private_nh.param("lookahead_distance", lookahead_distance_, lookahead_distance_);
    private_nh.param("min_lookahead_distance", min_lookahead_distance_, min_lookahead_distance_);
    private_nh.param("closest_pose_search_window", closest_pose_search_window_,
                     closest_pose_search_window_);
    private_nh.param("goal_slowdown_distance", goal_slowdown_distance_, goal_slowdown_distance_);
    private_nh.param("heading_error_slowdown", heading_error_slowdown_, heading_error_slowdown_);
    private_nh.param("heading_error_gain", heading_error_gain_, heading_error_gain_);
    private_nh.param("curvature_gain", curvature_gain_, curvature_gain_);
    private_nh.param("final_heading_gain", final_heading_gain_, final_heading_gain_);
    private_nh.param("min_linear_speed", min_linear_speed_, min_linear_speed_);
    private_nh.param("max_linear_speed", max_linear_speed_, max_linear_speed_);
    private_nh.param("max_angular_speed", max_angular_speed_, max_angular_speed_);
    private_nh.param("allow_final_rotation", allow_final_rotation_, allow_final_rotation_);
    private_nh.param("rotate_in_place_heading_threshold", rotate_in_place_heading_threshold_,
                     rotate_in_place_heading_threshold_);

    // Parameter validation and boundary constraints
    min_lookahead_distance_ = std::max(0.01, min_lookahead_distance_);
    lookahead_distance_ = std::max(min_lookahead_distance_, lookahead_distance_);
    goal_slowdown_distance_ = std::max(xy_goal_tolerance_, goal_slowdown_distance_);
    min_linear_speed_ = std::max(0.0, min_linear_speed_);
    max_linear_speed_ = std::max(min_linear_speed_, max_linear_speed_);
    max_angular_speed_ = std::max(0.0, max_angular_speed_);
    rotate_in_place_heading_threshold_ =
        std::max(0.0, rotate_in_place_heading_threshold_);

    // Create local path publisher
    plan_pub_ = private_nh.advertise<nav_msgs::Path>("local_plan", 1, true);

    initialized_ = true;
    ROS_INFO("纯路径跟踪局部规划器初始化成功");
}

bool SimpleLocalPlannerROS::setPlan(
    const std::vector<geometry_msgs::PoseStamped>& plan) {
    if (!initialized_) {
        ROS_ERROR("局部规划器尚未初始化，无法设置路径");
        return false;
    }
    if (plan.empty()) {
        ROS_ERROR("接收到空的全局路径，拒绝设置");
        return false;
    }

    global_plan_ = plan;
    goal_reached_ = false;
    plan_cursor_ = 0;

    publishPlan(global_plan_);
    ROS_INFO("局部规划器接收到新的全局路径，包含 %zu 个位姿点",
             global_plan_.size());
    return true;
}

bool SimpleLocalPlannerROS::isGoalReached() {
    return goal_reached_;
}

// 将角度规范化到 [-π, π] 区间
double SimpleLocalPlannerROS::normalizeAngle(double angle) const {
    while (angle > M_PI) {
        angle -= 2.0 * M_PI;
    }
    while (angle < -M_PI) {
        angle += 2.0 * M_PI;
    }
    return angle;
}

// Get current robot pose
bool SimpleLocalPlannerROS::getCurrentPose(
    geometry_msgs::PoseStamped& robot_pose) const {
    geometry_msgs::PoseStamped identity_pose;
    identity_pose.header.frame_id = base_frame_;
    identity_pose.header.stamp = ros::Time(0);
    tf2::toMsg(tf2::Transform::getIdentity(), identity_pose.pose);

    try {
        robot_pose = tf_buffer_->transform(identity_pose,
                                           costmap_ros_->getGlobalFrameID());
    } catch (tf2::TransformException& ex) {
        ROS_ERROR("获取机器人位姿失败: %s", ex.what());
        return false;
    }
    return true;
}

// Publish local path for visualization
void SimpleLocalPlannerROS::publishPlan(
    const std::vector<geometry_msgs::PoseStamped>& path) const {
    if (!initialized_) {
        return;
    }

    nav_msgs::Path visualization_path;
    visualization_path.header.frame_id = costmap_ros_->getGlobalFrameID();
    visualization_path.header.stamp = ros::Time::now();
    visualization_path.poses = path;
    plan_pub_.publish(visualization_path);
}

// Find closest point in global path to robot
std::size_t SimpleLocalPlannerROS::findClosestPlanIndex(
    const geometry_msgs::PoseStamped& robot_pose) const {
    if (global_plan_.empty()) {
        return 0;
    }

    const std::size_t search_start =
        std::min(plan_cursor_, global_plan_.size() - 1);
    std::size_t search_end = global_plan_.size() - 1;
    if (closest_pose_search_window_ > 0) {
        search_end = std::min(search_end,
                             search_start + static_cast<std::size_t>(closest_pose_search_window_));
    }

    std::size_t closest_idx = search_start;
    double min_dist_sq = std::numeric_limits<double>::infinity();

    for (std::size_t i = search_start; i <= search_end; ++i) {
        const double dist_sq = computeDistanceSquared(robot_pose, global_plan_[i]);
        if (dist_sq < min_dist_sq) {
            min_dist_sq = dist_sq;
            closest_idx = i;
        }
    }

    return closest_idx;
}

// Advance along path by specified distance to find target index
std::size_t SimpleLocalPlannerROS::findLookaheadPlanIndex(
    std::size_t start_index, double lookahead_distance) const {
    if (global_plan_.empty()) {
        return 0;
    }

    std::size_t target_idx =
        std::min(start_index, global_plan_.size() - 1);
    double path_length = 0.0;

    for (std::size_t i = target_idx + 1; i < global_plan_.size(); ++i) {
        const double delta_x = global_plan_[i].pose.position.x -
                          global_plan_[i - 1].pose.position.x;
        const double delta_y = global_plan_[i].pose.position.y -
                          global_plan_[i - 1].pose.position.y;
        path_length += std::hypot(delta_x, delta_y);
        if (path_length >= lookahead_distance) {
            return i;
        }
    }

    return global_plan_.size() - 1;
}

// Calculate remaining distance from robot to path end
double SimpleLocalPlannerROS::remainingPlanDistance(
    const geometry_msgs::PoseStamped& robot_pose, std::size_t start_index) const {
    if (global_plan_.empty()) {
        return 0.0;
    }

    const std::size_t valid_start =
        std::min(start_index, global_plan_.size() - 1);
    double total_distance =
        std::hypot(global_plan_[valid_start].pose.position.x - robot_pose.pose.position.x,
                   global_plan_[valid_start].pose.position.y - robot_pose.pose.position.y);

    for (std::size_t i = valid_start + 1; i < global_plan_.size(); ++i) {
        const double delta_x = global_plan_[i].pose.position.x -
                          global_plan_[i - 1].pose.position.x;
        const double delta_y = global_plan_[i].pose.position.y -
                          global_plan_[i - 1].pose.position.y;
        total_distance += std::hypot(delta_x, delta_y);
    }

    return total_distance;
}

bool SimpleLocalPlannerROS::computeVelocityCommands(
    geometry_msgs::Twist& cmd_vel) {
    // Initialize velocity command to zero
    cmd_vel.linear.x = 0.0;
    cmd_vel.linear.y = 0.0;
    cmd_vel.linear.z = 0.0;
    cmd_vel.angular.x = 0.0;
    cmd_vel.angular.y = 0.0;
    cmd_vel.angular.z = 0.0;

    if (!initialized_) {
        ROS_ERROR("局部规划器尚未初始化，无法计算速度");
        return false;
    }
    if (global_plan_.empty()) {
        ROS_WARN_THROTTLE(1.0, "全局路径为空，无法进行路径跟踪");
        return true;
    }
    if (goal_reached_) {
        return true;
    }

    geometry_msgs::PoseStamped current_pose;
    if (!getCurrentPose(current_pose)) {
        return false;
    }

    plan_cursor_ = findClosestPlanIndex(current_pose);

    const geometry_msgs::PoseStamped& final_goal_pose = global_plan_.back();
    const double current_yaw = tf2::getYaw(current_pose.pose.orientation);
    const double dist_to_goal =
        std::hypot(final_goal_pose.pose.position.x - current_pose.pose.position.x,
                   final_goal_pose.pose.position.y - current_pose.pose.position.y);
    const double path_remaining =
        remainingPlanDistance(current_pose, plan_cursor_);
    const bool approaching_end =
        (plan_cursor_ + 1U >= global_plan_.size()) ||
        path_remaining <= std::max(lookahead_distance_, xy_goal_tolerance_ * 2.0);

    // Check if goal is reached
    if (dist_to_goal <= xy_goal_tolerance_ && approaching_end) {
        const double goal_yaw = tf2::getYaw(final_goal_pose.pose.orientation);
        const double yaw_error = normalizeAngle(goal_yaw - current_yaw);

        if (!allow_final_rotation_ || std::abs(yaw_error) <= yaw_tolerance_) {
            goal_reached_ = true;
            plan_cursor_ = global_plan_.size() - 1;
            publishPlan(std::vector<geometry_msgs::PoseStamped>(1, final_goal_pose));
            ROS_INFO("目标点已到达");
            return true;
        }

        // Execute final rotation adjustment
        cmd_vel.angular.z = constrainValue(final_heading_gain_ * yaw_error,
                                       -max_angular_speed_, max_angular_speed_);
        publishPlan(std::vector<geometry_msgs::PoseStamped>(1, final_goal_pose));
        return true;
    }

    // Publish remaining path for visualization
    std::vector<geometry_msgs::PoseStamped> remaining_plan(
        global_plan_.begin() + static_cast<std::ptrdiff_t>(plan_cursor_),
        global_plan_.end());
    publishPlan(remaining_plan);

    // Calculate lookahead distance
    const double effective_lookahead =
        std::max(min_lookahead_distance_,
                 std::min(lookahead_distance_, dist_to_goal));
    const std::size_t lookahead_idx =
        findLookaheadPlanIndex(plan_cursor_, effective_lookahead);

    // Get lookahead target point
    geometry_msgs::PoseStamped target_in_map = global_plan_[lookahead_idx];
    target_in_map.header.stamp = ros::Time(0);

    geometry_msgs::PoseStamped target_in_base;
    try {
        target_in_base = tf_buffer_->transform(target_in_map, base_frame_);
    } catch (tf2::TransformException& ex) {
        ROS_ERROR("前瞻点坐标变换失败: %s", ex.what());
        return false;
    }

    const double target_x = target_in_base.pose.position.x;
    const double target_y = target_in_base.pose.position.y;
    const double target_dist = std::hypot(target_x, target_y);
    const double heading_err = std::atan2(target_y, target_x);

    // Adjust speed based on heading error
    double heading_factor = 1.0;
    if (heading_error_slowdown_ > 1e-3) {
        heading_factor = constrainValue(1.0 - std::abs(heading_err) / heading_error_slowdown_,
                                   0.0, 1.0);
    } else if (std::abs(heading_err) > 1e-3) {
        heading_factor = 0.0;
    }

    // Adjust speed based on distance to goal
    double goal_factor = 1.0;
    if (goal_slowdown_distance_ > 1e-3) {
        goal_factor = constrainValue(dist_to_goal / goal_slowdown_distance_, 0.0, 1.0);
    }

    // Calculate linear velocity
    double linear_vel = max_linear_speed_ * heading_factor * goal_factor;
    if (std::abs(heading_err) > rotate_in_place_heading_threshold_) {
        linear_vel = 0.0;
    } else if (linear_vel > 0.0) {
        linear_vel = std::max(min_linear_speed_, linear_vel);
    }

    // Calculate curvature
    double path_curvature = 0.0;
    if (target_dist > 1e-3) {
        path_curvature = 2.0 * target_y / (target_dist * target_dist);
    }

    // Calculate angular velocity
    const double angular_vel =
        heading_error_gain_ * heading_err + curvature_gain_ * path_curvature * linear_vel;

    cmd_vel.linear.x = constrainValue(linear_vel, 0.0, max_linear_speed_);
    cmd_vel.angular.z =
        constrainValue(angular_vel, -max_angular_speed_, max_angular_speed_);
    return true;
}

}  // namespace simple_local_planner
