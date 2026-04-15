"""
Main Control class object for ROS and MAVLINK, invloves functions call for simple controls
Responsible for all topics/services communication between PX4 flight controller and base station
"""

import rospy
import sensor_msgs.msg
import geometry_msgs.msg
import mavros_msgs.msg
import nav_msgs.msgt
import mavros_msgs.srv
import math
import numpy as np
from UtilitiesCMD import calc_theta, calc_new_coords, s_curve_trajectory

# FRAME_LOCAL_NED is x facing the east direction, y facing the north direction
# FRAME_BODY_NED is x facing the front of the vehicle, y facing the vehicle's left

class MavrosCMD:
    def __init__(self):
        self.vector_angle = calc_theta()
        self.s_curve_max_vel = 5.0
        self.s_curve_max_acc = 3.5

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

        self.frame_service_ned = mavros_msgs.srv.SetMavFrameRequest().FRAME_LOCAL_NED
        self.frame_service_body = mavros_msgs.srv.SetMavFrameRequest().FRAME_BODY_NED

        self.home_pose_ = geometry_msgs.msg.Point()
        self.home_yaw_ = None
        self.yaw_rate_ = math.radians(0)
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

        self.set_param(param_id="MPC_XY_VEL_MAX", param_value=3.0)


    def __pose_callback__(self, msg: nav_msgs.msg.Odometry()):
        self.current_position_ = msg.pose.pose.position

    def __vel_callback__(self, msg: geometry_msgs.msg.TwistStamped()):
        self.current_linear_vel_ = msg.twist.linear
        self.current_angular_vel_ = msg.twist.angular

    def __imu_callback__(self, msg: sensor_msgs.msg.Imu()):
        self.current_orientation_ = msg.orientation

    def set_message_interval(self, message_id, rate_hz):
        """
        Set the message interval of topics being published by MAVROS onboard the PX4 flight controller, with reference to MAVLINK Common Message Set
        :param message_id: corresponding MAVROS message ID as defined in the Common Message Set, for example ID value 32 corresponds to Local Position NED related topics
        :param rate_hz: the desired publishing rate of the predefined topics
        """
        request = mavros_msgs.srv.MessageIntervalRequest()
        request.message_id = message_id
        request.message_rate = rate_hz

        response = self.__set_message_interval_service(request)
        if response.success:
            rospy.loginfo(f"(+) Message ID {message_id} interval set to {rate_hz} hz.")
        else:
            rospy.logwarn(f"(-) Warning: Unable to set message ID {message_id} interval.")

    def set_param(self, param_id, param_value):
        """
        Set parameter values for PX4 via /mavros/param/set service remotely via MAVROS
        :param param_id: PX4 parameter ID, as defined in the PX4 Parameter Reference
        :param param_value: desired changed value for the PX4 parameter stated prior
        """
        request = mavros_msgs.srv.ParamSetRequest()
        request.param_id = param_id

        value = mavros_msgs.msg.ParamValue()
        value.integer = 0
        value.real = param_value

        request.value = value

        if param_id == "MPC_XY_VEL_MAX":
            self.s_curve_max_vel = param_value
            rospy.loginfo(f"(+) Maximum Velocity for S Trajectory Generator set to {param_value}")

        if param_id == "MPC_ACC_HOR_MAX":
            self.s_curve_max_acc = param_value
            rospy.loginfo(f"(+) Maximum Acceleration for S Trajectory Generator set to {param_value}")

        try:
            response = self.__set_param_service(request)
            if response.success:
                rospy.loginfo(f"(+) Parameter {param_id} set to {param_value}.")
            else:
                rospy.logwarn(f"(-) Warning: Unable to set parameter {param_id}.")
        except rospy.ServiceException as e:
            rospy.logerr(f"(!) Error: Service call failed - {e}")

    def pose_pub(self, pose_x_, pose_y_, pose_z_, yaw_=None):
        """
        Publish position setpoint to /mavros/setpoint_raw/local topic, with position type mask active, where earth's east direction is the forward x direction, and earth's north direction is the left y direction.
        :param pose_x_: x coordinate to be published in PX4 absolute frame of reference
        :param pose_y_: y coordinate to be published in PX4 absolute frame of reference
        :param pose_z_: z coordinate to be published in PX4 absolute frame of reference
        :param yaw_: yaw angle with reference to the east-axis, in anti-clockwise direction
        """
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

    def vel_pub(self, vel_x_, vel_y_, vel_z_, yaw_=None, yaw_rate_=None):
        """
        Publish velocity setpoint to /mavros/setpoint_raw/local topic, with velocity type mask active, where drone's forward direction is the forward x direction, and drone's left direction is the left y direction.
        :param vel_x_: x coordinate to be published in Drone's local frame
        :param vel_y_: y coordinate to be published in Drone's local frame
        :param vel_z_: z coordinate to be published in Drone's local frame
        :param yaw_: yaw angle with reference to the east-axis, in anti-clockwise direction
        :param yaw_rate_: angular velocity with reference to the forward-axis, in anti-clockwise direction
        """
        setpoint_vel_ = mavros_msgs.msg.PositionTarget()
        setpoint_vel_.coordinate_frame = self.frame_service_body
        setpoint_vel_.header.frame_id = 'map'

        if yaw_ is None and yaw_rate_ is None:
            rospy.logwarn(f"(-) Both Yaw and Yaw Rate are not given, flight heading is not guarenteed!")
        elif yaw_ is not None and yaw_rate_ is not None:
            rospy.logwarn(f"(-) Both Yaw and Yaw Rate are given, Yaw Rate will be ignored!")

        if yaw_ is None:
            if yaw_rate_ is None:
                setpoint_vel_.type_mask = mavros_msgs.msg.PositionTarget.IGNORE_PX | mavros_msgs.msg.PositionTarget.IGNORE_PY | mavros_msgs.msg.PositionTarget.IGNORE_PZ \
                                        | mavros_msgs.msg.PositionTarget.IGNORE_AFX | mavros_msgs.msg.PositionTarget.IGNORE_AFY | mavros_msgs.msg.PositionTarget.IGNORE_AFZ \
                                        | mavros_msgs.msg.PositionTarget.IGNORE_YAW | mavros_msgs.msg.PositionTarget.IGNORE_YAW_RATE

                setpoint_vel_.velocity.x = vel_x_
                setpoint_vel_.velocity.y = vel_y_
                setpoint_vel_.velocity.z = vel_z_

                self.__setpoint_pub.publish(setpoint_vel_)

            elif yaw_rate_ is not None:
                setpoint_vel_.type_mask = mavros_msgs.msg.PositionTarget.IGNORE_PX | mavros_msgs.msg.PositionTarget.IGNORE_PY | mavros_msgs.msg.PositionTarget.IGNORE_PZ \
                                        | mavros_msgs.msg.PositionTarget.IGNORE_AFX | mavros_msgs.msg.PositionTarget.IGNORE_AFY | mavros_msgs.msg.PositionTarget.IGNORE_AFZ \
                                        | mavros_msgs.msg.PositionTarget.IGNORE_YAW

                setpoint_vel_.velocity.x = vel_x_
                setpoint_vel_.velocity.y = vel_y_
                setpoint_vel_.velocity.z = vel_z_
                setpoint_vel_.yaw_rate = yaw_rate_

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

    def arm_and_takeoff(self, altitude=2.0, deviation=0.5, min_time=1.0):
        """
        Initiate the arming sequence of the drone, and takeoff automatically if all checks is passed
        :param altitude: final takeoff height of the drone
        :param deviation: maximum allowed deviation in meters between the drone's position and the predefined position setpoint in 3D space
        :param min_time: minimum time required for the drone to stay in the allowed deviation sphere before considered success in arriving at the designated setpoint
        """
        while (self.current_position_.x == self.current_position_.y == self.current_position_.z == 0.0) or (self.current_orientation_.x == self.current_orientation_.y == self.current_orientation_.z == self.current_orientation_.w == 0.0):
            self.rate.sleep()

        rospy.loginfo(f"(+) Position Estimate Stable, Ready for Takeoff!")

        x = self.current_orientation_.x
        y = self.current_orientation_.y
        z = self.current_orientation_.z
        w = self.current_orientation_.w

        self.home_pose_ = self.current_position_
        self.home_yaw_ = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        rospy.loginfo(f"(+) Home set at current position and yaw angle: {self.home_pose_}")

        for i in range(20):
            self.pose_pub(0.0, 0.0, altitude)
            self.rate.sleep()

        mode_response = self.__px4_set_mode(custom_mode='OFFBOARD')
        if not mode_response.mode_sent:
            rospy.logerr(f"(!) Error: Failed to set OFFBOARD mode!")
            raise Exception("(!) Flight Mode Error, Exiting ... ")

        print('*' * 80 + '\n')
        rospy.loginfo(f"(+) Offboard Mode Set, Ready for Arming!")

        arming_response = self.__arming_service(value=True)
        if not arming_response.success:
            rospy.logerr(f"(!) Error: Failed to arm the drone!")
            raise Exception("(!) Drone Arming Failed, Exiting ... ")

        rospy.loginfo(f"(+) Drone Armed, Lift Off Sequence Initiated!")
        print('\n' + '*' * 80)

        self.flyto(0.0, 0.0, altitude, deviation=deviation, min_time=min_time)

    def flyto(self, pose_x_, pose_y_, pose_z_, yaw_=None, deviation=0.25, min_time=1.0):
        """
        Controls the drone to fly towards a position setpoint in 3D space, with reference to the PX4 absolute frame of reference
        :param pose_x_: setpoint x coordinate value in absolute frame
        :param pose_y_: setpoint y coordinate value in absolute frame
        :param pose_z_: setpoint z coordinate value in absolute frame
        :param yaw_: the desired yaw attitude of drone at the final setpoint with reference to east-axis, anti-clockwise direction.
        :param deviation: maximum allowed deviation in meters between the drone's position and the predefined position setpoint in 3D space
        :param min_time: minimum time required for the drone to stay in the allowed deviation sphere before considered success in arriving at the designated setpoint
        """
        keep_time = 0.0
        force_time = 0.0
        flag = 0

        while keep_time < min_time or force_time < 5.0:
            self.pose_pub(pose_x_, pose_y_, pose_z_, yaw_)
            self.rate.sleep()

            if (abs(self.current_position_.x - pose_x_ - self.home_pose_.x) <= deviation and
                abs(self.current_position_.y - pose_y_ - self.home_pose_.y) <= deviation and
                abs(self.current_position_.z - pose_z_ - self.home_pose_.z) <= deviation):
                keep_time += self.rate.sleep_dur.to_sec()
                flag = 1
            else:
                keep_time = 0.0
            if flag == 1:
                force_time += self.rate.sleep_dur.to_sec()

        rospy.loginfo(f"(+) Arrived at designated position x: {pose_x_:.2f} y: {pose_y_:.2f}, z: {pose_z_:.2f}")

    def s_flyto(self, pose_x_, pose_y_, pose_z_, yaw_=None, deviation=0.25, min_time=1.0):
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

        traj = s_curve_trajectory(start, goal, v_max=self.s_curve_max_vel, a_max=self.s_curve_max_acc,
                                  dt=self.rate.sleep_dur.to_sec())

        rospy.loginfo("Starting smooth trajectory to target (%.2f, %.2f, %.2f)" %
                      (pose_x_, pose_y_, pose_z_))

        for pos, vel, acc in traj:
            # call your existing publisher
            self.pose_pub(pos[0], pos[1], pose_z_, yaw_)
            self.rate.sleep()

        keep_time = 0.0
        force_time = 0.0
        flag = 0

        while keep_time < min_time or force_time < 5.0:
            self.pose_pub(pose_x_, pose_y_, pose_z_, yaw_)
            self.rate.sleep()

            if (abs(self.current_position_.x - pose_x_ - self.home_pose_.x) <= deviation and
                abs(self.current_position_.y - pose_y_ - self.home_pose_.y) <= deviation and
                abs(self.current_position_.z - pose_z_ - self.home_pose_.z) <= deviation):
                keep_time += self.rate.sleep_dur.to_sec()
                flag = 1
            else:
                keep_time = 0.0
            if flag == 1:
                force_time += self.rate.sleep_dur.to_sec()

        rospy.loginfo(f"(+) Arrived at designated position x: {pose_x_:.2f} y: {pose_y_:.2f}, z: {pose_z_:.2f}")

    def land(self):
        """
        Land at current position and attitude.
        """
        response = self.__land_service(min_pitch=0.0, yaw=0.0, latitude=0.0, longitude=0.0, altitude=0.0)

        if response.success:
            rospy.loginfo(f"(+) Landing Sequence Initiated! Landing at Current Position ... ")
        else:
            rospy.logwarn(f"(-) Landing Sequence Failed to Initiate, Retrying Indefinitely!")
            rospy.logwarn(f"(-) Manual Control Highly Recommended!")

            while not response.success:
                response = self.__land_service(min_pitch=0.0, yaw=0.0, latitude=0.0, longitude=0.0, altitude=0.0)
                self.rate.sleep()

            rospy.loginfo(f"(+) Landing Sequence Initiated! Landing at Current Position ... ")

    def hover(self, duration=1.0):
        """
        Hover at current position and maintain the attitude for the duration specified.
        :param duration: duration for drone to keep its position.
        """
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
            self.pose_pub(pose_x_, pose_y_, pose_z_, yaw_)
            end_time_ = rospy.Time.now()
            self.rate.sleep()

    def servo_ctrl(self, pwm):
        """
        Commands the PX4 Flight Controller to change the PWM value of the predifined servo pins.
        :param pwm: set to between 1 and -1 to output a range of PWM values
        """
        rospy.loginfo(f"(+) Servo Release Command Initiated")
        self.__command_service(
            0,  # broadcast or not
            187,  # MAV_CMD_DO_SET_ACTUATOR
            0,  # confirmation
            pwm, 0, 0, 0, 0, 0, 0
        )

    def v_flyto(self, pose_x_, pose_y_, pose_z_, yaw_=0.0, deviation=0.25, min_time=1.0):
        """
        Controls the drone to fly towards a position setpoint in 3D space, with reference to the relative local frame of reference as defined in the UtilitiesCMD.py
        :param pose_x_: setpoint x coordinate value in local frame
        :param pose_y_: setpoint y coordinate value in local frame
        :param pose_z_: setpoint z coordinate value in local frame
        :param yaw_: the desired yaw attitude of drone at the final setpoint with reference to the local frame forward-axis, anti-cloclwise direction.
        :param deviation: maximum allowed deviation in meters between the drone's position and the predefined position setpoint in 3D space
        :param min_time: minimum time required for the drone to stay in the allowed deviation sphere before considered success in arriving at the designated setpoint
        """
        x_, y_ = calc_new_coords(pose_x_, pose_y_)
        self.flyto(x_, y_, pose_z_, yaw_=(self.vector_angle + yaw_), deviation=deviation, min_time=min_time)

    def vs_flyto(self, pose_x_, pose_y_, pose_z_, yaw_=0.0, deviation=0.25, min_time=1.0):
        x_, y_ = calc_new_coords(pose_x_, pose_y_)
        self.s_flyto(x_, y_, pose_z_, yaw_=(self.vector_angle + yaw_), deviation=deviation, min_time=min_time)