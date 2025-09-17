"""
aim the target, and shoot it!
                     ------skeleton
"""
import matplotlib.pyplot as plt
import rospy
from Allay import Allay
from ESYolo import ESYolo
import threading
import math
from ender_eye import calcu_position_with_h, dijkstra_path, cluster_set
import numpy as np

rospy.init_node('skeleton')
yolo = ESYolo(['./bucket_high.pt'], 4)
t1 = threading.Thread(target=yolo.start_rect, daemon=True)
t1.start()
skeleton = Allay()
# 设定PID调节时的图像参数
img_width, img_height = 1236, 564
# 无人机和比赛场地之间的位置夹角
pos_angle = skeleton.vector_angle
# 无人机和比赛场地之间速度夹角，东为-90
vel_angle = pos_angle - math.pi / 2


def detect_target(max_error=0.1):
    """
    无人机如果在20s内没有完成对准，则放弃搜索，直接投放
    :param max_error: 误差阈值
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
    while keep_time < 0.5 and force_time < 2:
        rospy.sleep(0.1)
        force_time += 0.107
        boxes = yolo.temp.copy()
        boxes.sort(key=lambda x: abs(x[0] - locked_pos[0]) + abs(x[1] - locked_pos[1]), reverse=False)
        if len(boxes) == 0 or skeleton.current_position_.z - skeleton.home_pose_.z < 0.4:
            # 没有检测到目标或者无人机过低
            skeleton.send_vel(0, 0, 0.1, vel_angle)
            rospy.sleep(0.1)
            continue
        else:
            # 检测到目标
            locked_pos = boxes[0][0], boxes[0][1]
            box = boxes[0]
            xc, yc = box[0], box[1]
            d_ = max(box[2], box[3])
            # 检测到目标
            vx = Kpx * (img_yc - yc) / (d_ / 40)
            vy = Kpy * (img_xc - xc) / (d_ / 40)
            vz = Kpz * (d_ - 200)
            print(vx, vy, vz)
            skeleton.send_vel(vx, vy, vz)
            if abs(vx) < max_error and abs(vy) < max_error and abs(vz) < max_error:
                print('focusing')
                keep_time += 0.11
            else:
                print('bias')
                keep_time = 0


def scan_and_detect():
    """
    基本原理：无人机在侦查区域悬停，同时向下拍照并识别，然后将框挨个追加到存储列表中
    之后进行聚类
    """

    # 飞到投放区中心
    skeleton.set_param(param_id="MPC_XY_VEL_MAX", param_value=5.0)
    skeleton.vflyto(scan_point[0], scan_point[1], scan_point[2], 0.3, 0.5)
    all_points = []
    h, down_time = scan_point[2], 0
    # 悬停获得足够样本

    while down_time < 3:
        skeleton.send_pose(scan_point[0], scan_point[1], scan_point[2], skeleton.vector_angle)
        down_time += 0.103
        points_ = yolo.temp.copy()
        for point_ in points_:
            x_, y_ = calcu_position_with_h(point_[0], point_[1], h)
            # 去除不可用点
            if abs(x_) > 2.4 or abs(y_) > 3.9:
                continue
            all_points.append(
                [x_, y_]
            )

    # 聚类
    calcu_suc = False
    if len(all_points) > 0:
        # 采集点数可进行聚类
        all_points = np.array(all_points)
        points, points_mean = cluster_set(all_points, max_distance=0.6)
        if len(points_mean) > 4:
            calcu_suc = True
            # 聚类点数大于4，大概率扫描到所有点
            _, sorted_points = dijkstra_path(points_mean)
            for index_ in sorted_points:
                skeleton.vflyto(
                    points_mean[index_][0]+scan_point[0],
                    points_mean[index_][1]+scan_point[1],
                    2,
                    0.3,
                    0.7)
                detect_target()
            # 完成全部扫描，结束
    if not calcu_suc:
        # 采集点数不足，必须完全扫描场地
        scan_height = 2
        points = [
            (2, 3), (-2, 3),
            (2, 1), (-2, 1),
            (2, -1), (-2, -1),
            (2, -3), (-2, -3)
        ]

        skeleton.set_param(param_id="MPC_XY_VEL_MAX", param_value=1.0)
        for point in points:
            skeleton.vflyto(point[0] + scan_point[0], point[1]+scan_point[1], scan_height, 0.3)
            skeleton.position_keephere(0.5)
    skeleton.set_param(param_id="MPC_XY_VEL_MAX", param_value=8.0)

# 无人机起飞高度
takeoff_height = 2
skeleton.arm_and_takeoff(takeoff_height, 1)
scan_point = (32.5, 0, 6)
scan_and_detect()
# 逐渐接近而非立即，防止飞出场外
skeleton.flyto(0, 0, 2, pos_angle, 0.1)
skeleton.land()
plt.show()
