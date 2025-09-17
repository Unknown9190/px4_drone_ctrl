"""
在minecraft中，Allay帮助玩家寻找同样的物品
以此来构建 增加坐标变换的PX4控制类
这个文件命名溯源如下
Dolphin <- FruitPX4Ctrl <- PX4Ctrl
"""

import rospy
import sensor_msgs.msg
import geometry_msgs.msg
import mavros_msgs.msg
import nav_msgs.msg
import mavros_msgs.srv
import math
import numpy as np
from UtilitiesCMD import calcu_theta, calcu_position_for_drone, s_curve_trajectory


# FRAME_LOCAL_NED is x facing the east direction, y facing the north direction
# FRAME_BODY_NED is x facing the front of the vehicle, y facing the vehicle's left


class MavrosCMD:
    def __init__(self):
        self.vector_angle = calcu_theta()
        self.s_curve_max_vel = 3.0
        self.s_curve_max_acc = 5.0

        self.__pos_sub = rospy.Subscriber("/mavros/local_position/odom", nav_msgs.msg.Odometry, self.__pose_callback__)
        self.__imu_sub = rospy.Subscriber("/mavros/imu/data", sensor_msgs.msg.Imu, self.__imu_callback__)

        self.__setpoint_pub = rospy.Publisher('/mavros/setpoint_raw/local', mavros_msgs.msg.PositionTarget, queue_size=10)
        self.__command_service = rospy.ServiceProxy('/mavros/cmd/command', mavros_msgs.srv.CommandLong)
        self.__frame_service = rospy.ServiceProxy('/mavros/setpoint_velocity/mav_frame', mavros_msgs.srv.SetMavFrame)
        self.__arming_service = rospy.ServiceProxy('/mavros/cmd/arming', mavros_msgs.srv.CommandBool)
        self.__land_service = rospy.ServiceProxy('/mavros/cmd/land', mavros_msgs.srv.CommandTOL)
        self.__px4_set_mode = rospy.ServiceProxy('/mavros/set_mode', mavros_msgs.srv.SetMode)
        self.__set_message_interval_service = rospy.ServiceProxy('/mavros/set_message_interval', mavros_msgs.srv.MessageInterval)
        self.__set_param_service = rospy.ServiceProxy('mavros/param/set', mavros_msgs.srv.ParamSet)

        self.current_position_ = geometry_msgs.msg.Point()
        self.current_linear_vel_ = geometry_msgs.msg.Vector3()
        self.current_angular_vel_ = geometry_msgs.msg.Vector3()
        self.current_orientation_ = geometry_msgs.msg.Quaternion()

        self.SETPOINT_POSE = 0
        self.SETPOINT_VEL = 1
        self.SETPOINT_ACCEL = 2

        self.setpoint_mode = self.SETPOINT_POSE
        self.frame_service_ned = mavros_msgs.srv.SetMavFrameRequest().FRAME_LOCAL_NED
        self.frame_service_body = mavros_msgs.srv.SetMavFrameRequest().FRAME_BODY_NED

        self.home_pose_ = geometry_msgs.msg.Point()
        self.home_yaw_ = None
        self.yaw_rate_ = math.radians(10)
        self.rate = rospy.Rate(20)

        rospy.wait_for_service('/mavros/cmd/arming')
        rospy.wait_for_service('/mavros/set_mode')
        rospy.wait_for_service('/mavros/cmd/land')
        rospy.wait_for_service('/mavros/set_message_interval')
        rospy.wait_for_service('mavros/param/set')

        self.set_message_interval(message_id=32, rate_hz=10)    # Local Position NED topic, /mavros/local_position/pose, /mavros/local_position/velocity_local
        self.set_message_interval(message_id=31, rate_hz=10)    # Attitude Quaternion topic, /mavros/imu/data
        self.set_message_interval(message_id=24, rate_hz=1)    # GPS_RAW_INT at 1 Hz
        self.set_message_interval(message_id=30, rate_hz=1)    # ATTITUDE at 1 Hz
        self.set_message_interval(message_id=33, rate_hz=1)    # LOCAL_POSITION_NED at 1 Hz
        self.set_message_interval(message_id=26, rate_hz=1)    # SCALED_IMU at 1 Hz
        self.set_message_interval(message_id=27, rate_hz=1)    # RAW_IMU at 1 Hz
        self.set_message_interval(message_id=00, rate_hz=1)    # HEARTBEAT at 1 Hz

        #self.set_param(param_id="MPC_XY_VEL_MAX", param_value=3.0)


    def __pose_callback__(self, msg: nav_msgs.msg.Odometry()):
        self.current_position_ = msg.pose.pose.position

    def __vel_callback__(self, msg: geometry_msgs.msg.TwistStamped()):
        self.current_linear_vel_ = msg.twist.linear
        self.current_angular_vel_ = msg.twist.angular

    def __imu_callback__(self, msg: sensor_msgs.msg.Imu()):
        self.current_orientation_ = msg.orientation

    def set_message_interval(self, message_id, rate_hz):
        request = mavros_msgs.srv.MessageIntervalRequest()
        request.message_id = message_id
        request.message_rate = rate_hz

        response = self.__set_message_interval_service(request)
        if response.success:
            rospy.loginfo(f"Message ID {message_id} interval set to {rate_hz} hz.")
        else:
            rospy.logwarn(f"Failed to set message ID {message_id} interval.")

    def set_param(self, param_id, param_value):
        # Create a ParamSetRequest object
        request = mavros_msgs.srv.ParamSetRequest()
        request.param_id = param_id

        # Create a ParamValue object and set the values
        value = mavros_msgs.msg.ParamValue()
        value.integer = 0  # Integer should be set to 0 for float values
        value.real = param_value  # Assign the float value

        # Assign the ParamValue object to the request
        request.value = value

        if param_id == "MPC_XY_VEL_MAX":
            self.s_curve_max_vel = param_value
            rospy.loginfo(f"Maximum Velocity for S Trajectory Generator set to {param_value}")

        if param_id == "MPC_ACC_HOR_MAX":
            self.s_curve_max_acc = param_value
            rospy.loginfo(f"Maximum Acceleration for S Trajectory Generator set to {param_value}")

        # Call the service with the constructed request
        try:
            response = self.__set_param_service(request)
            if response.success:
                rospy.loginfo(f"Parameter {param_id} set to {param_value}.")
            else:
                rospy.logwarn(f"Failed to set parameter {param_id}.")
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")

    def send_pose(self, pose_x_, pose_y_, pose_z_, yaw_=None):
        setpoint_pose_ = mavros_msgs.msg.PositionTarget()
        setpoint_pose_.coordinate_frame = self.frame_service_ned
        setpoint_pose_.header.frame_id = 'map'

        if yaw_ is None:
            setpoint_pose_.type_mask = mavros_msgs.msg.PositionTarget.IGNORE_AFX | mavros_msgs.msg.PositionTarget.IGNORE_AFY | mavros_msgs.msg.PositionTarget.IGNORE_AFZ \
                                     | mavros_msgs.msg.PositionTarget.IGNORE_VX | mavros_msgs.msg.PositionTarget.IGNORE_VY | mavros_msgs.msg.PositionTarget.IGNORE_VZ \
                                     | mavros_msgs.msg.PositionTarget.IGNORE_YAW | mavros_msgs.msg.PositionTarget.IGNORE_YAW_RATE

            setpoint_pose_.position.x = pose_x_ + self.home_pose_.x
            setpoint_pose_.position.y = pose_y_ + self.home_pose_.y
            setpoint_pose_.position.z = pose_z_ + self.home_pose_.z

            self.__setpoint_pub.publish(setpoint_pose_)

        elif yaw_ is not None:
            setpoint_pose_.type_mask = mavros_msgs.msg.PositionTarget.IGNORE_AFX | mavros_msgs.msg.PositionTarget.IGNORE_AFY | mavros_msgs.msg.PositionTarget.IGNORE_AFZ \
                                     | mavros_msgs.msg.PositionTarget.IGNORE_VX | mavros_msgs.msg.PositionTarget.IGNORE_VY | mavros_msgs.msg.PositionTarget.IGNORE_VZ \
                                     | mavros_msgs.msg.PositionTarget.IGNORE_YAW_RATE

            setpoint_pose_.position.x = pose_x_ + self.home_pose_.x
            setpoint_pose_.position.y = pose_y_ + self.home_pose_.y
            setpoint_pose_.position.z = pose_z_ + self.home_pose_.z
            setpoint_pose_.yaw = yaw_

            self.__setpoint_pub.publish(setpoint_pose_)

    def send_vel(self, vel_x_, vel_y_, vel_z_, yaw_=None):
        setpoint_vel_ = mavros_msgs.msg.PositionTarget()
        setpoint_vel_.coordinate_frame = self.frame_service_body
        setpoint_vel_.header.frame_id = 'map'

        if yaw_ is None:
            setpoint_vel_.type_mask = mavros_msgs.msg.PositionTarget.IGNORE_PX | mavros_msgs.msg.PositionTarget.IGNORE_PY | mavros_msgs.msg.PositionTarget.IGNORE_PZ \
                                    | mavros_msgs.msg.PositionTarget.IGNORE_AFX | mavros_msgs.msg.PositionTarget.IGNORE_AFY | mavros_msgs.msg.PositionTarget.IGNORE_AFZ \
                                    | mavros_msgs.msg.PositionTarget.IGNORE_YAW | mavros_msgs.msg.PositionTarget.IGNORE_YAW_RATE

            setpoint_vel_.velocity.x = vel_x_
            setpoint_vel_.velocity.y = vel_y_
            setpoint_vel_.velocity.z = vel_z_

            self.__setpoint_pub.publish(setpoint_vel_)

        elif yaw_ is not None:
            setpoint_vel_.type_mask = mavros_msgs.msg.PositionTarget.IGNORE_PX | mavros_msgs.msg.PositionTarget.IGNORE_PY | mavros_msgs.msg.PositionTarget.IGNORE_PZ \
                                    | mavros_msgs.msg.PositionTarget.IGNORE_AFX | mavros_msgs.msg.PositionTarget.IGNORE_AFY | mavros_msgs.msg.PositionTarget.IGNORE_AFZ \
                                    | mavros_msgs.msg.PositionTarget.IGNORE_YAW_RATE

            setpoint_vel_.velocity.x = vel_x_
            setpoint_vel_.velocity.y = vel_y_
            setpoint_vel_.velocity.z = vel_z_
            setpoint_vel_.yaw = yaw_

            self.__setpoint_pub.publish(setpoint_vel_)

    def arm_and_takeoff(self, altitude=2.0, error=0.15, error_time=1):
        while (self.current_position_.x == self.current_position_.y == self.current_position_.z == 0.0) or (self.current_orientation_.x == self.current_orientation_.y == self.current_orientation_.z == self.current_orientation_.w == 0.0):
            self.rate.sleep()

        print('(+) Position active and ready for Takeoff!')

        x = self.current_orientation_.x
        y = self.current_orientation_.y
        z = self.current_orientation_.z
        w = self.current_orientation_.w

        self.home_pose_ = self.current_position_
        self.home_yaw_ = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        print('(+) Home set at current position and yaw angle! {}'.format(self.home_pose_))

        for i in range(8):
            self.send_pose(0.0, 0.0, altitude)
            rospy.sleep(0.1)

        mode_response = self.__px4_set_mode(custom_mode='OFFBOARD')
        if not mode_response.mode_sent:
            raise Exception("(!) Failed to set OFFBOARD mode!")

        print('*' * 30 + '\n(+) ARMING FOR TAKEOFF!')

        arming_response = self.__arming_service(value=True)
        if not arming_response.success:
            #raise Exception("(!) Failed to arm the drone!")
            print("(!) Failed to arm the drone!")

        print('(+) ARMED AND READY!\n' + '*' * 30)

        self.flyto(0.0, 0.0, altitude, error=error, error_time=error_time)

    def flyto(self, pose_x_, pose_y_, pose_z_, yaw_=None, error=0.2, error_time=1):
        keep_time = 0
        force_time = 0
        flag = 0
        # 误差内保持1秒，表示锁定成功，停止锁定；或者超过5秒，强制停止锁定
        while keep_time < error_time or force_time < 3:
            self.send_pose(pose_x_, pose_y_, pose_z_, yaw_)
            self.rate.sleep()
            if (abs(self.current_position_.x - pose_x_ - self.home_pose_.x) <= error and
                abs(self.current_position_.y - pose_y_ - self.home_pose_.y) <= error and
                abs(self.current_position_.z - pose_z_ - self.home_pose_.z) <= error):
                keep_time += 0.2
                flag = 1
            else:
                keep_time = 0
            if flag == 1:
                force_time += 0.2

        print("Arrived at designated position (%.2f, %.2f, %.2f)" % (pose_x_, pose_y_, pose_z_))


    def sflyto(self, pose_x_, pose_y_, pose_z_, yaw_=None, error=0.2, error_time=1):
        start = np.array([
            self.current_position_.x,
            self.current_position_.y,
            self.current_position_.z
        ])
        goal = np.array([
            pose_x_ + self.home_pose_.x,
            pose_y_ + self.home_pose_.y,
            pose_z_ + self.home_pose_.z
        ])

        traj = s_curve_trajectory(start, goal, v_max=self.s_curve_max_vel, a_max=self.s_curve_max_acc, dt=self.rate.sleep_dur.to_sec())

        rospy.loginfo("Starting smooth trajectory to target (%.2f, %.2f, %.2f)" %
                      (pose_x_, pose_y_, pose_z_))

        for pos, vel, acc in traj:
            # call your existing publisher
            self.send_pose(pos[0], pos[1], pose_z_, yaw_)
            self.rate.sleep()

        keep_time = 0
        force_time = 0
        flag = 0
        # 误差内保持1秒，表示锁定成功，停止锁定；或者超过5秒，强制停止锁定
        while keep_time < error_time or force_time < 3:
            self.send_pose(pose_x_, pose_y_, pose_z_, yaw_)
            self.rate.sleep()
            if (abs(self.current_position_.x - pose_x_ - self.home_pose_.x) <= error and
                abs(self.current_position_.y - pose_y_ - self.home_pose_.y) <= error and
                abs(self.current_position_.z - pose_z_ - self.home_pose_.z) <= error):
                keep_time += 0.2
                flag = 1
            else:
                keep_time = 0
            if flag == 1:
                force_time += 0.2

        print("Arrived at designated position (%.2f, %.2f, %.2f)" % (pose_x_, pose_y_, pose_z_))

    def land(self):
        response = self.__land_service(min_pitch=0.0, yaw=0.0, latitude=0.0, longitude=0.0, altitude=0.0)

        if response.success:
            print("(+) LANDING COMMAND SENT!")
        else:
            print("(!) Landing Command failed to sent, retrying indefinetely!")

            while not response.success:
                response = self.__land_service(min_pitch=0.0, yaw=0.0, latitude=0.0, longitude=0.0, altitude=0.0)
                self.rate.sleep()

    def position_keephere(self, duration=1.0):
        start_time_ = rospy.Time.now()
        end_time_ = rospy.Time.now()

        x = self.current_orientation_.x
        y = self.current_orientation_.y
        z = self.current_orientation_.z
        w = self.current_orientation_.w

        yaw_ = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        pose_x_ = self.current_position_.x - self.home_pose_.x
        pose_y_ = self.current_position_.y - self.home_pose_.y
        pose_z_ = self.current_position_.z - self.home_pose_.z

        while (end_time_ - start_time_).to_sec() <= duration:
            self.send_pose(pose_x_, pose_y_, pose_z_, yaw_)
            end_time_ = rospy.Time.now()
            self.rate.sleep()

    def servo_ctrl(self, pwm):
        print('Begin to throw!')
        self.__command_service(
            0,  # broadcast or not
            187,  # MAV_CMD_DO_SET_ACTUATOR   !!!!!!!!!!
            0,  # confirmation
            pwm, 0, 0, 0, 0, 0, 0)


    def vflyto(self, pose_x_, pose_y_, pose_z_, error=0.15, error_time=1):
        x_, y_ = calcu_position_for_drone(pose_x_, pose_y_)
        self.flyto(x_, y_, pose_z_, yaw_=self.vector_angle, error=error, error_time=error_time)

    def vsflyto(self, pose_x_, pose_y_, pose_z_, error=0.15, error_time=1):
        x_, y_ = calcu_position_for_drone(pose_x_, pose_y_)
        self.sflyto(x_, y_, pose_z_, yaw_=self.vector_angle, error=error, error_time=error_time)