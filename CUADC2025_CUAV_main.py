import math
from simple_pid import PID
import numpy as np
from MavrosCMD import MavrosCMD
import rospy
from YoloDetectionCMD import YoloDetectionCMD
import threading
from UtilitiesCMD import calc_dpp_with_height, cluster_set, tsp_shortest_path, calc_pose_relative


#投放目标点设置
tar1=(32.5,  2.0,  2.0)
tar2=(32.5, -2.0,  2.0)

tar = (0, 2)

# 首先，进入ender_eye.py标定场地长边的方向
# 投放区搜索点

search_point = (32.5, -1.0, 4.0)
search_point_default = (32.5, -1.0, 4.0)
# 侦查区搜索点
scan_point = (57.5, -1.0, 4)       ##CUADC比赛实际距离
# scan_point = (9.6, 0, 3)
# 图像宽度和高度
img_width, img_height = 1236, 536
rospy.init_node('ALEX')
yolo = YoloDetectionCMD(['./bucket_low_pov.pt', './bucket_high_pov.pt'], 0)
t1 = threading.Thread(target=yolo.init_rect, daemon=True)
t1.start() #挪到了按Enter之后启动
yolo.set_model(1)
ALEX = MavrosCMD()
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


def search_and_throw_continuous(xc, yc, step, max_error=0.05):
    """
    无人机如果在20s内没有完成对准，则放弃搜索，直接投放
    :param max_error: 误差阈值
    """
    # 飞到投放区中心
    yolo.set_model(0)
    ALEX.v_flyto(search_point[0], search_point[1], search_point[2], 0.0, 0.5, 0.3)
    # 无人机摄像头回传的图像中心，用来做对准PID
    img_xc, img_yc = xc,yc
    # 对焦时间和强制时间
    keep_time, force_time = 0, 0
    # 锁定桶图像位置
    locked_pos = 0, 0
    search_time = 0

    # 锁定投放桶，默认为最大桶，此过程中持续最多10s
    while True:
        rospy.sleep(0.1)
        # 锁定投放桶
        if yolo.temp_predictions:
            boxes = yolo.temp_predictions.copy()
            # 有多个目标，选择距离无人机最近的
            boxes.sort(key=lambda x: abs(x[0]-img_xc) + abs(x[1]-img_yc), reverse=False)
            # 此即为要投放的桶
            locked_pos = boxes[0][0], boxes[0][1]
            break
        # 没有发现目标，直接投放，舍弃搜索
        elif search_time > 5:
            ALEX.servo_ctrl(1)
            return
        else:
            ALEX.vel_pub(0, 0, 0.5, vel_angle)
            search_time += 0.11

    # 对准投放桶
    while keep_time < 0.54 and force_time < 20:
        ALEX.rate.sleep()
        force_time += 0.11
        boxes = yolo.temp_predictions.copy()
        boxes.sort(key=lambda x: abs(x[0] - locked_pos[0]) + abs(x[1] - locked_pos[1]), reverse=False)
        if len(boxes) == 0 or ALEX.current_position_.z - ALEX.home_pose_.z < 0.5:

            # 没有检测到目标或者无人机过低
            ALEX.vel_pub(0, 0, 0.5, vel_angle)
            ALEX.rate.sleep()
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
            # func_z = (150 - d_)  #括号内数字越小对准高度越高
            func_z = (145 - d_)  # 括号内数字越小对准高度越高

            # 国宝特工好无人机参数
            # pid_x = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)
            # pid_y = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)
            # pid_z = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)


            # 2025测试无人机参数
            pid_x = PID(Kp=0.001675, Ki=0.001, Kd=0.00105, setpoint=0)
            pid_y = PID(Kp=0.001675, Ki=0.001, Kd=0.00105, setpoint=0)
            pid_z = PID(Kp=0.001925, Ki=0.001, Kd=0.00105, setpoint=0)

            pid_x.output_limits = (-0.75, 0.75)
            pid_y.output_limits = (-0.75, 0.75)
            pid_z.output_limits = (-0.75, 0.75)

            vx = pid_x(func_x)
            vy = pid_y(func_y)
            vz = pid_z(func_z)

            print('vx:', vx, 'vy:', vy, 'vz:', vz)
            ALEX.vel_pub(vx, vy, vz, vel_angle)

            if abs(vx) < max_error and abs(vy) < max_error and abs(vz) < max_error:
                print('focusing')
                keep_time += 0.11
            else:
                print('bias')
                keep_time = 0
    print('keep_time:', keep_time)
    print('force_time:', force_time)
    ALEX.servo_ctrl(step)
    ALEX.hover(0.5)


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
    # ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=2.0)
    ALEX.v_flyto(scan_point[0], scan_point[1], scan_point[2], 0.0, 0.5, 0.3)
    #现在是每秒10hz 每轮叠加0.2  errortime=2换算实际时间是1s

    # 悬停获得足够样本
    h, record_time = scan_point[2], 0.5  #recordtime=4换算是2s
    yolo.rem = []
    yolo.rem_mark = True # 开始记录识别结果ss
    # ALEX.vflyto(scan_point[0], scan_point[1], scan_point[2], 0.5, record_time)
    ALEX.hover(record_time)
    yolo.rem_mark = False # 停止记录识别结果

    # 将所有点换算成坐标，并筛选错误点
    all_points = []
    for point_ in yolo.rem:
        x_, y_ = calc_dpp_with_height(point_[0], point_[1], ALEX.current_position_.z - ALEX.home_pose_.z)
        # 去除不可用点，场地为5 * 8，无人机在中间时取一半
        # if abs(x_) > 2.4 or abs(y_) > 3.9:
        #     continue
        all_points.append(
            [x_, y_]
        )

    # 聚类并侦察
    calcu_suc = False # 是否成功采集到所有点
    # 因为至少有五个识别框，因此点数大于4时，采集点数可进行聚类tt
    if len(all_points) > 4:
        all_points = np.array(all_points)
        # 聚类半径为0.6
        points, points_mean = cluster_set(all_points, max_distance=0.6)
        # 聚类结果大于4，也就是把点划分成至少五个区域，大概率扫描成功，执行定点侦查
        if len(points_mean) > 4:
            # 成功，越过后面的if语句
            calcu_suc = True
            # 路径规划
            _, sorted_points = tsp_shortest_path(points_mean)
            # 按照路径遍历所有点
            ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=3.0)
            print(f"all_points {all_points}")
            print(f"sorted_points {sorted_points}")
            print(f"points_mean {points_mean}")
            print(f"points {points}")
            relative_x, relative_y = calc_pose_relative((ALEX.current_position_.x - ALEX.home_pose_.x),
                                                        (ALEX.current_position_.y - ALEX.home_pose_.y))
            for index_ in sorted_points:
                ALEX.v_flyto(
                    points[index_][-1][0]+relative_x,
                    points[index_][-1][1]+relative_y,
                    1.25,
                    0.0,
                    0.35,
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
            (-2,-2.5),(-2,2.5),
            (0,2.5),(0,-2.5),
            (2,-2.5),(2,2.5)
        ]
        # 将速度调低进行扫描
        ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=1.5)
        for point in points:
            ALEX.v_flyto(point[0] + scan_point[0], point[1] + scan_point[1], scan_height, 0.0, 0.5, 0.75)
            ALEX.hover(0.5)
    ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=4.0)


def cluster_and_throw(first, second):
    """
    基本原理：
    1. 无人机飞行至侦查区中心，精度给0.5使得快速进入识别阶段
    2. 无人机悬停5s，在此期间yolo独立工作进行识别，并将这期间识别的所有结果记录到一个列表里
    3. 对yolo给出的点进行聚类，并选择每一类别的最后一点为侦查点
    4. 判断类别是否大于4，如果大于4，很可能所有目标都被侦测到
                      否则表示没有搜索到全部点，则直接扫描整个场地
    """
    print("executing cluster for bottle ejection")
    global search_point
    # 飞到侦查区中心
    # ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=2.0)
    ALEX.v_flyto(search_point[0], search_point[1], search_point[2], 0.0, 0.5, 0.3)

    # 悬停获得足够样本
    h, record_time = search_point[2], 0.5
    yolo.rem = []
    yolo.rem_mark = True # 开始记录识别结果ss
    # ALEX.vflyto(search_point[0], search_point[1], search_point[2], 0.5, record_time)
    ALEX.hover(record_time)
    yolo.rem_mark = False # 停止记录识别结果

    # 将所有点换算成坐标，并筛选错误点
    all_points = []
    for point_ in yolo.rem:
        x_, y_ = calc_dpp_with_height(point_[0], point_[1], ALEX.current_position_.z - ALEX.home_pose_.z)
        # 去除不可用点，场地为5 * 8，无人机在中间时取一半
        # if abs(x_) > 2.4 or abs(y_) > 3.9:
        #     continue
        all_points.append(
            [x_, y_]
        )

    # 聚类并侦察
    calcu_suc = False # 是否成功采集到所有点
    # 因为至少有五个识别框，因此点数大于4时，采集点数可进行聚类tt
    print(all_points)
    print(f"all points: {len(all_points)}")
    if len(all_points) > 2:
        all_points = np.array(all_points)
        # 聚类半径为0.6
        points, points_mean = cluster_set(all_points, max_distance=0.6)
        # 聚类结果大于4，也就是把点划分成至少五个区域，大概率扫描成功，执行定点侦查
        if len(points_mean) > 2:
            # 成功，越过后面的if语句
            ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=5.0)  # 设定第一阶段速度
            print(f"points: {points}")
            print(f"points mean: {points_mean}")
            calcu_suc = True

            sorted_data = sorted(points_mean, key=lambda x: x[1], reverse=True)
            print(f"sorted data: {sorted_data}")

            relative_x, relative_y = calc_pose_relative((ALEX.current_position_.x - ALEX.home_pose_.x), (ALEX.current_position_.y - ALEX.home_pose_.y))
            print("relative x and y")
            print(relative_x)
            print(relative_y)

            print(f"going to {first} {sorted_data[first]}")
            search_point = (sorted_data[first][0] + relative_x, sorted_data[first][1] + relative_y, 1.0)
            search_and_throw_continuous(630, 230, 0, 0.05)

            print(f"going to {second} {sorted_data[second]}")
            search_point = (sorted_data[second][0] + relative_x, sorted_data[second][1] + relative_y, 1.0)
            search_and_throw_continuous(640, 320, 1, 0.05)

    if not calcu_suc:
        # 投桶阶段
        print("calc not success!")
        search_point = (tar1[0], tar1[1], 2.0)  # 第一个投桶侦查点，参数分别为x,y,z坐标，前为x正方向，左为y正方向，上为z正方向
        search_and_throw_continuous(630,230,0,0.05) # 无人机投桶搜索，参数分别为图像中心坐标，图像宽、高，舵机位置，投桶误差
        search_point = (tar2[0], tar2[1], 2.0)  # 第二个投桶侦查点
        search_and_throw_continuous(640,320,1,0.05)


""" ********【注意事项，使用必读】*******
(1) 启动程序前必须在ender_eye.py中重新标定场地方向，并检查是否为正方向
(2) 起飞前通过camera.py检查摄像头是否正常工作
(3) 起飞前设置好2个投桶侦查点
(4) *****严禁站在无人机正后方测试程序*****
"""
# ***************主程序任务开始*****************
ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=3.0)  #设定第一阶段速度
ALEX.set_param(param_id="MPC_ACC_HOR_MAX", param_value=5.0)  #设定第一阶段速度
input("Press <enter>")  # 等待按下回车键继续
#rospy.sleep(1)
# t1.start() # 启动yolo识别线程

# 起飞阶段
ALEX.arm_and_takeoff(2.0, 1.25, 0.1)   # 无人机起飞,高度为2m, 误差为1m,  起飞时间为0.5s

# 投桶阶段
# search_point = (tar1[0], tar1[1], tar1[2])  # 第一个投桶侦查点，参数分别为x,y,z坐标，前为x正方向，左为y正方向，上为z正方向
# search_and_throw_continous(630,230,0,0.05) # 无人机投桶搜索，参数分别为图像中心坐标，图像宽、高，舵机位置，投桶误差
#
# search_point = (tar2[0],tar2[1],tar2[2])   # 第二个投桶侦查点
# search_and_throw_continous(640,320,1,0.05)
cluster_and_throw(tar[0], tar[1])

# ALEX.servo_ctrl(1) # 舵机完全打开，防止因通信问题导致的舵机没有执行

yolo.set_model(1)

# 侦查阶段
ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=5.0) # 设定返回阶段速度
scan_and_detect() # 执行侦查程序

# 返回阶段
ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=5.0) # 设定返回阶段速度
ALEX.v_flyto(2, 0, 2, 0.0, 1.0, 0.5)

# 降落阶段
ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=2.0) # 设定降落段速度
ALEX.v_flyto(0, 0, 2, 0.0, 0.15, 1.0)
# ALEX.servo_ctrl(-1)
ALEX.land()
