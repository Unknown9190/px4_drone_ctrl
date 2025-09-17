import math
from simple_pid import PID
from Allay import Allay
import rospy
from ESYolo import ESYolo
import threading


# 投放区搜索点
search_point = (32.5, 0, 2.0)
# 侦查区搜索点
scan_point = (56.5, 0, 4)
# 图像宽度和高度
img_width, img_height = 1236, 564


yolo = ESYolo(['bucket_high.pt'], 2)
t1 = threading.Thread(target=yolo.start_rect, daemon=True)
t1.start()
rospy.init_node('ALEX')
ALEX = Allay()
# 无人机朝向比赛场地
pos_angle = ALEX.vector_angle
# 无人机和比赛场地之间速度夹角，东为-90
vel_angle = pos_angle - math.pi / 2





def search_and_throw_continous(xc, yc, step, max_error=1):
    """
    无人机如果在20s内没有完成对准，则放弃搜索，直接投放
    :param max_error: 误差阈值
    """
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
        if yolo.temp:
            boxes = yolo.temp.copy()
            # 有多个目标，选择距离无人机最近的
            boxes.sort(key=lambda x: abs(x[0]-img_xc) + abs(x[1]-img_yc), reverse=False)
            # 此即为要投放的桶
            locked_pos = boxes[0][0], boxes[0][1]
            break

    # 对准投放桶
    while keep_time < 0.75 and force_time < 30:
        rospy.sleep(0.1)
        force_time += 0.11
        print('force_time', force_time)
        boxes = yolo.temp.copy()
        boxes.sort(key=lambda x: abs(x[0] - locked_pos[0]) + abs(x[1] - locked_pos[1]), reverse=False)
        # 没有检测到目标或者无人机过低
        ALEX.send_vel(0, 0, 0.5, vel_angle)
        rospy.sleep(0.1)
        locked_pos = boxes[0][0], boxes[0][1]
        # 检测到目标
        box = boxes[0]
        xc, yc = box[0], box[1]
        d_ = max(box[2], box[3])
        # 检测到目标

        func_x=  (yc - img_yc)
        func_y = (xc - img_xc)
        # func_z = (enderman.current_position_.z - enderman.home_pose_.z) - 0.5
        func_z = (160 - d_)

        # 国宝特工好无人机参数
        pid_x = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)
        pid_y = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)
        pid_z = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)

        pid_x.output_limits = (-0.75, 0.75)
        pid_y.output_limits = (-0.75, 0.75)
        pid_z.output_limits = (-0.35, 0.35)

        vx = pid_x(func_x)
        vy = pid_y(func_y)
        vz = pid_z(func_z)

        print('vx:', vx, 'vy:', vy, 'vz:', vz)
        print('x:', boxes[0][0], 'y', boxes[0][1], 'func_x', func_x, 'func_y', func_y)
        ALEX.send_vel(vx, vy, vz, vel_angle)

        # if abs(vx) < max_error and abs(vy) < max_error and abs(vz) < max_error:
        if abs(func_x) < 10 and func_y < 10:
            print('focusing')
            keep_time += 0.11
        else:
            print('bias')
            keep_time = 0
    print('keep_time:', keep_time)
    print('force_time:', force_time)
    ALEX.servo_ctrl(step)
    # ALEX.position_keephere(1)


def detect_target(max_error=0.25):
    """
    由scan_and_detect()调用，飞向某目标后对准区域内目标
    """
    # 飞到投放区中心
    img_xc, img_yc = img_width / 2, img_height / 2
    # 速度（控制量） = 偏差 × 比例系数（Kp）
    Kpx, Kpy, Kpz = 2 / img_width, 2 / img_height, 2 / (img_width + img_height)  # 各方向比例系数 （2：比例增益）
    # 对焦时间和强制时间
    keep_time, force_time = 0, 0
    # 锁定桶图像位置
    locked_pos = img_xc, img_yc

    # 对准投放桶
    while keep_time < 0.5 and force_time < 3:
        rospy.sleep(0.1)
        force_time += 0.11
        boxes = yolo.temp.copy()  # copy啥？浅拷贝和直接修改有啥区别？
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




ALEX.set_param(param_id="MPC_XY_VEL_MAX", param_value=5.0)
# search_and_throw_continous(624,194,0,0.05)
# rospy.sleep(5)
search_and_throw_continous(624,363,1,0.05)
rospy.sleep(5)

