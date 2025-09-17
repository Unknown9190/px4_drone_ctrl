"""
末影人喜欢搬运物品，以其命名投掷文件
数据：
(x, y, w, h)
    大桶 634 340 266 266
    小桶 655 335 230 238

文件溯源
enderman <- banana
"""
import rospy
from Allay import Allay
from ESYolo import ESYolo
import threading
import math
from ender_eye import calcu_position_for_drone


# 初始化yolo
yolo = ESYolo(['bucket_high.pt'], 2)
t1 = threading.Thread(target=yolo.start_rect, daemon=True)
t1.start()
# 初始化ros
rospy.init_node('enderman')
# 初始化无人机控制
enderman = Allay()
# 设定PID调节时的图像参数
img_width, img_height = 1236, 564
# 无人机和比赛场地之间的位置夹角
pos_angle = math.radians(0)
# 无人机和比赛场地之间速度夹角，东为-90
vel_angle = pos_angle - math.pi / 2


def search_and_throw_continuous(max_error=0.05):
    """
    无人机如果在20s内没有完成对准，则放弃搜索，直接投放
    :param max_error: 误差阈值
    """
    search_point = (6.6, 2.1)
    # 飞到投放区中心
    search_point = calcu_position_for_drone(search_point[0], search_point[1])
    enderman.flyto(search_point[0], search_point[1], height, pos_angle, 0.5)
    # 无人机摄像头回传的图像中心，用来做对准PID
    img_xc, img_yc = 644, 370
    # 各方向比例系数
    Kpx, Kpy, Kpz = 2 / img_width, 2 / img_height, 4 / (img_width+img_height)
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
        # 没有发现目标，直接投放，舍弃搜索
        elif search_time > 5:
            enderman.servo_ctrl(True)
            return
        else:
            enderman.send_vel(0, 0, 0.5, vel_angle)
            search_time += 0.11

    # 对准投放桶
    while keep_time < 1 and force_time < 20:
        rospy.sleep(0.1)
        force_time += 0.11
        boxes = yolo.temp.copy()
        boxes.sort(key=lambda x: abs(x[0] - locked_pos[0]) + abs(x[1] - locked_pos[1]), reverse=False)
        if len(boxes) == 0 or enderman.current_position_.z - enderman.home_pose_.z < 0.5:
            # 没有检测到目标或者无人机过低
            enderman.send_vel(0, 0, 0.5, vel_angle)
            rospy.sleep(0.1)
            continue
        else:
            locked_pos = boxes[0][0], boxes[0][1]
            # 检测到目标
            box = boxes[0]
            xc, yc = box[0], box[1]
            d_ = max(box[2], box[3])
            # 检测到目标
            vx = Kpx * (img_yc - yc) / (d_ / 30)
            vy = Kpy * (img_xc - xc) / (d_ / 30)
            vz = Kpz * (d_ - 160)

            print(vx, vy, vz)
            enderman.send_vel(vx, vy, vz, vel_angle)
            if abs(vx) < max_error and abs(vy) < max_error and abs(vz) < max_error:
                print('focusing')
                keep_time += 0.11
            else:
                print('bias')
                keep_time = 0
    print('keep_time:', keep_time)
    print('force_time:', force_time)
    enderman.servo_ctrl(True)
    enderman.position_keephere(1)


# 无人机起飞高度
height = 2
# 起飞
enderman.arm_and_takeoff(height, 1)

search_and_throw_continuous()
# 逐渐接近而非立即，防止飞出场外
enderman.flyto(0, 0, 2, pos_angle, 0.1)
enderman.land()
