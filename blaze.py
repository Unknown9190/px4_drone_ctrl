"""
此文件用于在gazebo中进行仿真测试
"""


def calcu_position_with_h(x, y, h=4.0):
    """
    x: 检测目标的x
    y: 检测目标的y
    """
    xc, yc = img_width / 2, img_height / 2
    px = (x - xc)
    py = (yc - y)

    # 因为摄像头和无人机坐标轴不同，因此相反，且倒置一个坐标
    return py, -px


# 投放区搜索点


# 侦查区搜索点
scan_point = (57.7, 0, 4.1)
# 图像宽度和高度
img_width, img_height = 320,240

import math
from simple_pid import PID
import numpy as np
from Allay import Allay
import rospy
from ESYolo import ESYolo
import threading
from ender_eye import cluster_set, dijkstra_path

yolo = ESYolo(['bucket_high.pt'], "/iris/usb_cam/image_raw")
t1 = threading.Thread(target=yolo.start_normal, daemon=True)
t1.start()
rospy.init_node('ALEX')
ALEX = Allay()
# 无人机朝向比赛场地
pos_angle = ALEX.vector_angle
# 无人机和比赛场地之间速度夹角，东为-90
vel_angle = pos_angle - math.pi / 2

# px4 v6x
# func_z = (160 - d_)
# pid_x = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)
# pid_y = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)
# pid_z = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)
# error = 0.05

# cubepilotorange
# pid_x = PID(Kp=0.00175, Ki=0.001, Kd=0.00175, setpoint=0)
# pid_y = PID(Kp=0.00175, Ki=0.001, Kd=0.00175, setpoint=0)
# pid_z = PID(Kp=0.00175, Ki=0.001, Kd=0.00175, setpoint=0)


def search_and_throw_continous(max_error=0.05):
    """
    无人机如果在20s内没有完成对准，则放弃搜索，直接投放
    :param max_error: 误差阈值
    """
    # 飞到投放区中心
    ALEX.vflyto(search_point[0], search_point[1], search_point[2], 0.5, 0.3)
    # 无人机摄像头回传的图像中心，用来做对准PID
    img_xc, img_yc = 160,120
    # 对焦时间和强制时间
    keep_time, force_time = 0, 0
    # 锁定桶图像位置
    locked_pos = 0, 0
    search_time = 0

    # 锁定投放桶，默认为最大桶，此过程中持续最多10s
    while True:
        rospy.sleep(0.1)
        # 锁定投放桶
        if yolo.temp:
            print("searched")
            boxes = yolo.temp.copy()
            # 有多个目标，选择距离无人机最近的
            boxes.sort(key=lambda x: abs(x[0]-img_xc) + abs(x[1]-img_yc), reverse=False)
            # 此即为要投放的桶
            locked_pos = boxes[0][0], boxes[0][1]
            break
        # 没有发现目标，直接投放，舍弃搜索
        elif search_time > 5:
            ALEX.servo_ctrl(True)
            return
        else:
            ALEX.send_vel(0, 0, 0.5, vel_angle)
            search_time += 0.11

    # 对准投放桶
    while keep_time < 0.75 and force_time < 30:
        rospy.sleep(0.1)
        force_time += 0.11
        boxes = yolo.temp.copy()
        boxes.sort(key=lambda x: abs(x[0] - locked_pos[0]) + abs(x[1] - locked_pos[1]), reverse=False)
        if len(boxes) == 0 or ALEX.current_position_.z - ALEX.home_pose_.z < 0.5:
            # 没有检测到目标或者无人机过低
            ALEX.send_vel(0, 0, 0.5, vel_angle)
            rospy.sleep(0.1)
            continue
        else:
            locked_pos = boxes[0][0], boxes[0][1]
            # 检测到目标
            box = boxes[0]
            xc, yc = box[0], box[1]
            d_ = max(box[2], box[3])
            # 检测到目标

            func_x = (yc - img_yc)
            func_y = (xc - img_xc)
            # func_z = (enderman.current_position_.z - enderman.home_pose_.z) - 0.5
            func_z = (100 - d_)

            # Cubepilotorange不好无人机参数
            # pid_x = PID(Kp=0.001735, Ki=0.001, Kd=0.002, setpoint=0)
            # pid_y = PID(Kp=0.001735, Ki=0.001, Kd=0.002, setpoint=0)
            # pid_z = PID(Kp=0.001735, Ki=0.001, Kd=0.002, setpoint=0)

            # 国宝特工好无人机参数
            pid_x = PID(Kp=0.0025, Ki=0, Kd=0.1, setpoint=0)
            pid_y = PID(Kp=0.0025, Ki=0, Kd=0.1, setpoint=0)
            pid_z = PID(Kp=0.004, Ki=0.001, Kd=0, setpoint=0)

            pid_x.output_limits = (-0.3, 0.3)  # 更适合微调
            pid_y.output_limits = (-0.3, 0.3)
            pid_z.output_limits = (-0.35, 0.35)

            vx = pid_x(func_x)
            vy = pid_y(func_y)
            vz = pid_z(func_z)
            print("targeting")
            print(f"图像坐标: xc: {xc}, yc: {yc}")
            print(f"图像中心: {img_xc}, {img_yc}")
            print(f"像素偏移 dx: {func_x}, dy: {func_y}")
            print(f"下发速度 vx: {vx}, vy: {vy}, vz: {vz}")
            ALEX.send_vel(vx, vy, vz, vel_angle)

            if abs(vx) < max_error and abs(vy) < max_error and abs(vz) < max_error:
                print('focusing')
                keep_time += 0.11
            else:
                print('bias')
                keep_time = 0
    print('keep_time:', keep_time)
    print('force_time:', force_time)
    ALEX.servo_ctrl(True)
    ALEX.position_keephere(1)


def detect_target(max_error=0.25):
    """
    由scan_and_detect()调用，飞向某目标后对准区域内目标
    """
    # 飞到投放区中心
    img_xc, img_yc = img_width / 2, img_height / 2
    # 各方向比例系数
    Kpx, Kpy, Kpz = 2 / img_width, 2 / img_height, 2 / (img_width + img_height)
    # 对焦时间和强制时间
    keep_time, force_time = 0, 0
    # 锁定桶图像位置
    locked_pos = img_xc, img_yc

    # 对准投放桶
    while keep_time < 0.5 and force_time < 3:
        rospy.sleep(0.1)
        force_time += 0.11
        boxes = yolo.temp.copy()
        boxes.sort(key=lambda x: abs(x[0] - locked_pos[0]) + abs(x[1] - locked_pos[1]), reverse=False)
        if len(boxes) == 0 or ALEX.current_position_.z - ALEX.home_pose_.z < 0.42:
            # 没有检测到目标或者无人机过低
            # ALEX.send_vel(0, 0, 0.5, vel_angle)
            rospy.sleep(0.1)
            continue
        else:
            locked_pos = boxes[0][0], boxes[0][1]
            # 检测到目标
            box = boxes[0]
            xc, yc = box[0], box[1]
            d_ = max(box[2], box[3])
            # 检测到目标
            vx = Kpx * (img_yc - yc) / (d_ / 50)
            vy = Kpy * (img_xc - xc) / (d_ / 50)
            vz = Kpz * (d_ - 200)
            ALEX.send_vel(vx, vy, vz, vel_angle)
            if abs(vx) < max_error and abs(vy) < max_error and abs(vz) < max_error:
                keep_time += 0.11
            else:
                keep_time = 0


def scan_and_detect():
    """
    基本原理：
    1. 无人机飞行至侦查区中心，精度给0.5使得快速进入识别阶段
    2. 无人机悬停5s，在此期间yolo独立工作进行识别，并将这期间识别的所有结果记录到一个列表里
    3. 对yolo给出的点进行聚类，并选择每一类别的最后一点为侦查点
    4. 判断类别是否大于4，如果大于4，很可能所有目标都被侦测到
                      否则表示没有搜索到全部点，则直接扫描整个场地
    """

    # 飞到侦查区中心
    ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=2.0)
    ALEX.vflyto(scan_point[0], scan_point[1], scan_point[2], 0.2, 1)

    # 悬停获得足够样本
    h, record_time = scan_point[2], 5
    yolo.rem_mark = True # 开始记录识别结果ss
    ALEX.vflyto(scan_point[0], scan_point[1], scan_point[2], 0.5, record_time)
    yolo.rem_mark = False # 停止记录识别结果

    # 将所有点换算成坐标，并筛选错误点
    all_points = []
    for point_ in yolo.rem:
        x_, y_ = calcu_position_with_h(point_[0], point_[1], h)
        # 去除不可用点，场地为5 * 8，无人机在中间时取一半
        if abs(x_) > 2.4 or abs(y_) > 3.9:
            continue
        all_points.append(
            [x_, y_]
        )

    # 聚类并侦察
    calcu_suc = False # 是否成功采集到所有点
    # 因为至少有五个识别框，因此点数大于4时，采集点数可进行聚类
    if len(all_points) > 4:
        all_points = np.array(all_points)
        # 聚类半径为0.6
        points, points_mean = cluster_set(all_points, max_distance=0.6)
        # 聚类结果大于4，也就是把点划分成至少五个区域，大概率扫描成功，执行定点侦查
        if len(points_mean) > 4:
            # 成功，越过后面的if语句
            calcu_suc = True
            # 路径规划
            _, sorted_points = dijkstra_path(points_mean)
            # 按照路径遍历所有点
            for index_ in sorted_points:
                ALEX.vflyto(
                    points[index_][-1][0]+scan_point[0],
                    points[index_][-1][1]+scan_point[1],
                    1.0,
                    1.0,
                    0.5)
                # ALEX.position_keephere(1)
                # 飞到目标后执行对准程序
                # detect_target()
            # 完成全部扫描，结束
    # 采集点数不足，必须完全扫描场地
    if not calcu_suc:
        scan_height = 2
        # 扫描点
        points = [
            (2, 3), (-2, 3),
            (2, 1), (-2, 1),
            (2, -1), (-2, -1),
            (2, -3), (-2, -3)
        ]
        # 将速度调低进行扫描
        ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=1.0)
        for point in points:
            ALEX.vflyto(point[0] + scan_point[0], point[1] + scan_point[1], scan_height, 0.75, 0.5)
            ALEX.position_keephere(0.5)
    ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=2.0)


ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=2.0)
ALEX.arm_and_takeoff(2, 1, 0.5)

search_point = (32.5, -2.8, 1.5)
search_and_throw_continous(0.05)

search_point = (32.5, -0.1, 1.5)
search_and_throw_continous(0.05)
scan_and_detect()

ALEX.vflyto(2, 0, 2, 1.0)

ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=2.0)
ALEX.vflyto(0, 0, 1, 0.25)

ALEX.land()

