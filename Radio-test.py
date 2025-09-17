#!/usr/bin/env python3

import rospy
import time
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, SetMode
from geometry_msgs.msg import PoseStamped


class RadioConnectionTest:
    def __init__(self):
        rospy.init_node('radio_connection_test', anonymous=True)

        # 当前连接状态
        self.connected = False
        self.state = None
        self.last_connected = False

        # 测试参数
        self.test_duration = rospy.get_param('~test_duration', 300)  # 默认测试5分钟
        self.command_interval = rospy.get_param('~command_interval', 1.0)  # 命令发送间隔

        # 订阅MAVROS状态
        self.state_sub = rospy.Subscriber('/mavros/state', State, self.state_callback)

        # 发布器 - 用于发送控制指令
        self.local_pos_pub = rospy.Publisher('/mavros/setpoint_position/local', PoseStamped, queue_size=10)

        # 服务客户端 - 用于更改模式和武装
        self.arming_client = rospy.ServiceProxy('/mavros/cmd/arming', CommandBool)
        self.set_mode_client = rospy.ServiceProxy('/mavros/set_mode', SetMode)

        # 统计数据
        self.command_count = 0
        self.failed_commands = 0
        self.disconnection_events = 0
        self.last_connection_time = time.time()
        self.connection_time_total = 0
        self.disconnection_time_total = 0
        self.last_state_change = time.time()

    def state_callback(self, data):
        """处理MAVROS状态更新"""
        self.state = data
        prev_connected = self.connected
        self.connected = data.connected

        # 检测连接状态变化
        if self.connected and not prev_connected:
            current_time = time.time()
            if not self.last_connected:
                self.disconnection_time_total += current_time - self.last_state_change
            else:
                self.connection_time_total += current_time - self.last_state_change

            rospy.loginfo("电台连接已建立")
            self.last_connection_time = current_time
            self.last_state_change = current_time
            self.last_connected = True

        elif not self.connected and prev_connected:
            current_time = time.time()
            self.connection_time_total += current_time - self.last_state_change
            rospy.logwarn("电台连接丢失!")
            self.disconnection_events += 1
            self.last_state_change = current_time
            self.last_connected = False

    def send_dummy_command(self):
        """发送模拟控制指令"""
        try:
            # 创建并发布一个模拟的位置指令
            pose = PoseStamped()
            pose.header.stamp = rospy.Time.now()
            pose.header.frame_id = "map"
            pose.pose.position.x = 0
            pose.pose.position.y = 0
            pose.pose.position.z = 2  # 高度2米
            pose.pose.orientation.w = 1.0  # 无旋转

            self.local_pos_pub.publish(pose)
            self.command_count += 1
            rospy.logdebug("成功发送第 %d 个指令", self.command_count)

        except Exception as e:
            rospy.logerr("发送指令时出错: %s", str(e))
            self.failed_commands += 1

    def run_test(self):
        """运行连接测试"""
        rospy.loginfo("开始电台连接测试，将持续 %d 秒", self.test_duration)

        # 等待MAVROS启动和连接
        rospy.loginfo("等待MAVROS连接...")
        while not rospy.is_shutdown() and not self.connected:
            rospy.sleep(0.1)

        if rospy.is_shutdown():
            return

        rospy.loginfo("MAVROS已连接，开始测试")

        start_time = time.time()
        last_command_time = start_time
        rate = rospy.Rate(10)  # 10Hz

        while not rospy.is_shutdown() and time.time() - start_time < self.test_duration:
            current_time = time.time()

            # 定期发送指令
            if current_time - last_command_time >= self.command_interval:
                if self.connected:
                    self.send_dummy_command()
                    last_command_time = current_time
                else:
                    rospy.logwarn_throttle(5, "等待电台连接...")

            rate.sleep()

        # 更新最后的连接/断开时间统计
        current_time = time.time()
        if self.connected:
            self.connection_time_total += current_time - self.last_state_change
        else:
            self.disconnection_time_total += current_time - self.last_state_change

        # 输出测试结果
        self.print_results()

    def print_results(self):
        """打印测试结果"""
        total_time = self.connection_time_total + self.disconnection_time_total

        rospy.loginfo("===== 电台连接测试结果 =====")
        rospy.loginfo("测试总时间: %.1f 秒", total_time)
        rospy.loginfo("连接正常运行时间: %.1f 秒", self.connection_time_total)
        rospy.loginfo("连接中断时间: %.1f 秒", self.disconnection_time_total)
        rospy.loginfo("连接可用性: %.2f%%",
                      (self.connection_time_total / total_time * 100) if total_time > 0 else 0)
        rospy.loginfo("发送指令总数: %d", self.command_count)
        rospy.loginfo("失败指令数: %d", self.failed_commands)
        rospy.loginfo("指令成功率: %.2f%%",
                      ((self.command_count - self.failed_commands) / self.command_count * 100)
                      if self.command_count > 0 else 0)
        rospy.loginfo("连接中断次数: %d", self.disconnection_events)
        rospy.loginfo("平均连接持续时间: %.1f 秒",
                      (self.connection_time_total / self.disconnection_events)
                      if self.disconnection_events > 0 else self.connection_time_total)


if __name__ == '__main__':
    try:
        tester = RadioConnectionTest()
        # 等待服务可用
        rospy.wait_for_service('/mavros/cmd/arming', timeout=30)
        rospy.wait_for_service('/mavros/set_mode', timeout=30)
        tester.run_test()
    except rospy.ROSException as e:
        rospy.logerr("ROS服务等待超时: %s", str(e))
    except rospy.ROSInterruptException:
        rospy.loginfo("测试被用户中断")