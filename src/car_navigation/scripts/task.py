#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
机器人任务控制器
负责路径巡航和视觉识别任务的协调执行
"""

import math
import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Int32, String
from std_srvs.srv import Trigger, TriggerRequest
from car_navigation.srv import detect, detectRequest


class TaskController:
    """任务控制器类，管理机器人巡航和识别任务"""

    # 检查点配置
    PERSON_POINT = 2  # 人员识别点（第3个）
    PLATE_POINT = 6   # 车牌识别点（第7个）

    # 识别标志
    FLAG_PERSON = 1
    FLAG_PLATE = 3

    def __init__(self):
        """初始化控制器"""
        self._init_node()
        self._load_params()
        self._init_variables()
        self._setup_services()
        self._wait_services()
        self._setup_topics()

        rospy.loginfo("任务控制器已启动")

    def _init_node(self):
        """初始化ROS节点"""
        rospy.init_node("mission", anonymous=False)
        rospy.on_shutdown(self._on_shutdown)
        self._vel_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)

    def _load_params(self):
        """加载运动参数"""
        self._max_speed = rospy.get_param("~turn_angular_speed", 0.6)
        self._min_speed = rospy.get_param("~turn_min_angular_speed", 0.18)
        self._final_speed = rospy.get_param("~turn_final_angular_speed", 0.06)
        self._kp = rospy.get_param("~turn_kp", 1.8)
        self._slow_deg = rospy.get_param("~turn_slowdown_deg", 20.0)
        self._tolerance = rospy.get_param("~turn_tolerance_deg", 2.0)
        self._settle_time = rospy.get_param("~turn_settle_time", 0.5)
        self._pos_tolerance = rospy.get_param("~task_waypoint_tolerance", 0.15)

    def _init_variables(self):
        """初始化状态变量"""
        self._current_index = -1
        self._nav_status = "IDLE"
        self._robot_yaw = None
        self._robot_pos = None
        self._waypoint_list = []
        self._waypoint_poses = []

        # 检查点完成标志
        self._done_flags = {
            self.PERSON_POINT: False,
            self.PLATE_POINT: False
        }

    def _setup_services(self):
        """创建服务代理"""
        self._start_srv = rospy.ServiceProxy("/waypoint_editor/start_navigation", Trigger)
        self._pause_srv = rospy.ServiceProxy("/waypoint_editor/pause_navigation", Trigger)
        self._resume_srv = rospy.ServiceProxy("/waypoint_editor/resume_navigation", Trigger)
        self._stop_srv = rospy.ServiceProxy("/waypoint_editor/stop_navigation", Trigger)
        self._person_srv = rospy.ServiceProxy("/recognize_person", detect)
        self._plate_srv = rospy.ServiceProxy("/recognize_plate", detect)

    def _wait_services(self):
        """等待服务就绪"""
        rospy.loginfo("等待导航服务...")
        for srv in ["/waypoint_editor/start_navigation", "/waypoint_editor/pause_navigation",
                    "/waypoint_editor/resume_navigation", "/waypoint_editor/stop_navigation"]:
            rospy.wait_for_service(srv)

        rospy.loginfo("等待识别服务...")
        rospy.wait_for_service("/recognize_person")
        rospy.wait_for_service("/recognize_plate")

    def _setup_topics(self):
        """订阅话题"""
        rospy.Subscriber("/waypoint_editor/navigation_index", Int32,
                        self._index_callback, queue_size=10)
        rospy.Subscriber("/waypoint_editor/navigation_status", String,
                        self._status_callback, queue_size=10)
        rospy.Subscriber("/waypoint_editor/waypoints_path", Path,
                        self._path_callback, queue_size=1)

        odom_topic = rospy.get_param("~odom_topic", "/odom")
        rospy.Subscriber(odom_topic, Odometry, self._odom_callback, queue_size=10)

    def _index_callback(self, msg):
        """路径点索引回调"""
        self._current_index = msg.data

    def _status_callback(self, msg):
        """导航状态回调"""
        self._nav_status = msg.data.strip().upper()

    def _odom_callback(self, msg):
        """里程计回调"""
        pos = msg.pose.pose.position
        self._robot_pos = (pos.x, pos.y)

        q = msg.pose.pose.orientation
        self._robot_yaw = self._quat_to_yaw(q)

    def _path_callback(self, msg):
        """路径点回调"""
        self._waypoint_poses = list(msg.poses)
        self._waypoint_list = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]

    @staticmethod
    def _quat_to_yaw(q):
        """四元数转偏航角"""
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny, cosy)

    @staticmethod
    def _normalize_angle(angle):
        """角度归一化到[-π, π]"""
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def _get_point_yaw(self, idx):
        """获取路径点朝向角度（度）"""
        if idx < 0 or idx >= len(self._waypoint_poses):
            rospy.logwarn(f"路径点索引 {idx} 超出范围")
            return None

        q = self._waypoint_poses[idx].pose.orientation
        yaw_rad = self._quat_to_yaw(q)
        return math.degrees(yaw_rad)

    def _compute_distance(self, pos1, pos2):
        """计算两点距离"""
        if pos1 is None or pos2 is None:
            return float('inf')
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        return math.sqrt(dx * dx + dy * dy)

    def _is_near_point(self, point_idx):
        """判断是否接近指定路径点"""
        if point_idx < 0 or point_idx >= len(self._waypoint_list):
            return False

        target_pos = self._waypoint_list[point_idx]
        dist = self._compute_distance(self._robot_pos, target_pos)
        return dist < self._pos_tolerance

    def _call_nav_service(self, service_proxy, service_name):
        """调用导航服务"""
        try:
            resp = service_proxy(TriggerRequest())
            if resp.success:
                rospy.loginfo(f"{service_name} 成功")
                return True
            else:
                rospy.logwarn(f"{service_name} 失败: {resp.message}")
                return False
        except rospy.ServiceException as e:
            rospy.logerr(f"{service_name} 调用异常: {e}")
            return False

    def _start_navigation(self):
        """启动导航"""
        return self._call_nav_service(self._start_srv, "启动导航")

    def _pause_navigation(self):
        """暂停导航"""
        return self._call_nav_service(self._pause_srv, "暂停导航")

    def _resume_navigation(self):
        """恢复导航"""
        return self._call_nav_service(self._resume_srv, "恢复导航")

    def _stop_navigation(self):
        """停止导航"""
        return self._call_nav_service(self._stop_srv, "停止导航")

    def _rotate_to_angle(self, target_deg):
        """旋转到目标角度"""
        if self._robot_yaw is None:
            rospy.logwarn("当前朝向未知，无法旋转")
            return False

        target_rad = math.radians(target_deg)
        rate = rospy.Rate(20)
        start_time = None

        while not rospy.is_shutdown():
            angle_error = self._normalize_angle(target_rad - self._robot_yaw)
            error_deg = abs(math.degrees(angle_error))

            # 判断是否到达目标
            if error_deg < self._tolerance:
                if start_time is None:
                    start_time = rospy.Time.now()
                elif (rospy.Time.now() - start_time).to_sec() >= self._settle_time:
                    self._vel_pub.publish(Twist())
                    rospy.loginfo(f"旋转完成，目标角度: {target_deg:.1f}°")
                    return True
            else:
                start_time = None

            # 计算旋转速度
            if error_deg > self._slow_deg:
                speed = self._max_speed
            else:
                speed = max(self._min_speed, self._kp * math.radians(error_deg))
                speed = min(speed, self._max_speed)

            if error_deg < 5.0:
                speed = max(speed, self._final_speed)

            # 发布速度命令
            cmd = Twist()
            cmd.angular.z = speed if angle_error > 0 else -speed
            self._vel_pub.publish(cmd)

            rate.sleep()

        return False

    def _parse_person_counts(self, result_text):
        """解析人员识别结果"""
        community_count = 0
        non_community_count = 0
        if not result_text:
            return community_count, non_community_count

        for item in result_text.split(','):
            item = item.strip()
            if ':' not in item:
                continue

            key, value = item.split(':', 1)
            key = key.strip().lower()
            try:
                count = int(value.strip())
            except ValueError:
                continue

            if key == 'community':
                community_count += count
            elif key == 'non-community':
                non_community_count += count

        return community_count, non_community_count

    @staticmethod
    def _normalize_degrees(deg):
        """角度归一化到[0, 360)"""
        while deg >= 360:
            deg -= 360
        while deg < 0:
            deg += 360
        return deg

    def _do_person_recognition(self):
        """执行人员识别任务（两个方向）"""
        rospy.loginfo("到达社区开始识别")

        if not self._pause_navigation():
            return

        # 获取路径点朝向
        wp_yaw = self._get_point_yaw(self.PERSON_POINT)
        if wp_yaw is None:
            rospy.logwarn("无法获取路径点朝向")
            return

        # 计算相反方向
        opposite_yaw = int(round(self._normalize_degrees(wp_yaw + 180)))

        # 识别A街
        self._rotate_to_angle(wp_yaw)
        result_a = self._person_srv(detectRequest(detect_flag=1))

        # 识别B街
        self._rotate_to_angle(opposite_yaw)
        result_b = self._person_srv(detectRequest(detect_flag=2))

        # 解析结果
        a_count, outsider_a = self._parse_person_counts(result_a.result)
        b_count, outsider_b = self._parse_person_counts(result_b.result)
        a_total = a_count + outsider_a
        b_total = b_count + outsider_b
        total_count = a_total + b_total

        rospy.loginfo(
            "共检测到 %d 人；其中 A 街总人数 %d 人，B 街总人数 %d 人；"
            "发现 A 街非社区人员 %d 人，B 街非社区人员 %d 人。",
            total_count, a_total, b_total, outsider_a, outsider_b
        )

        self._done_flags[self.PERSON_POINT] = True

        if not self._resume_navigation():
            return

    def _do_plate_recognition(self):
        """执行车牌识别任务"""
        rospy.loginfo("到达停车场开始识别")

        if not self._pause_navigation():
            return

        plate_yaw = self._get_point_yaw(self.PLATE_POINT)
        if plate_yaw is None:
            rospy.logwarn("无法获取路径点朝向")
            return

        self._rotate_to_angle(plate_yaw)
        result = self._plate_srv(detectRequest(detect_flag=3))
        plate_num = result.result.strip() if result.result else "识别失败"
        rospy.loginfo("1 号停车场车牌号为 %s。", plate_num)

        self._done_flags[self.PLATE_POINT] = True

        if not self._resume_navigation():
            return

    def run(self):
        """主循环"""

        if not self._start_navigation():
            rospy.logerr("启动导航失败")
            return

        rospy.loginfo("航点导航已启动")

        rate = rospy.Rate(10)

        while not rospy.is_shutdown():
            # 检查是否完成
            if self._nav_status == "FINISHED":
                rospy.loginfo("全部导航任务完成")
                return

            # 检查人员识别点
            if (self._current_index >= self.PERSON_POINT and
                not self._done_flags[self.PERSON_POINT] and
                self._is_near_point(self.PERSON_POINT)):
                self._do_person_recognition()

            # 检查车牌识别点
            if (self._current_index >= self.PLATE_POINT and
                not self._done_flags[self.PLATE_POINT] and
                self._is_near_point(self.PLATE_POINT)):
                self._do_plate_recognition()

            rate.sleep()

    def _on_shutdown(self):
        """关闭时清理"""
        try:
            if self._nav_status in ["FOLLOWING", "PAUSED"]:
                self._stop_srv(TriggerRequest())
        except rospy.ServiceException:
            pass

        self._vel_pub.publish(Twist())
        rospy.sleep(0.5)


if __name__ == '__main__':
    try:
        TaskController().run()
    except rospy.ROSInterruptException:
        rospy.loginfo("任务结束")
