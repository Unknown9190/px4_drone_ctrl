import math
from simple_pid import PID
from Allay import Allay
import rospy
from ESYolo import ESYolo
import threading
import cv2
import heapq
import os
from ender_eye import calcu_position_with_h

yolo = ESYolo(['bucket_high.pt'], 2)
t1 = threading.Thread(target=yolo.start_rect, daemon=True)
t1.start()
rospy.init_node('STEVE')
STEVE = Allay()
img_width, img_height = 1236, 564
pos_angle = STEVE.vector_angle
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

def dijkstra_visit_all(coordinates):
    n = len(coordinates)
    distances = {}
    visited_states = set()

    # (distance, current_index, visited_mask, path)
    priority_queue = [(0, 0, 1 << 0, [0])]
    distances[(0, 1 << 0)] = 0
    best_path = None
    best_distance = float('inf')

    while priority_queue:
        current_distance, current_index, visited_mask, path_ = heapq.heappop(priority_queue)

        # If we've already processed this state, skip it
        if (current_index, visited_mask) in visited_states:
            continue
        visited_states.add((current_index, visited_mask))

        # If all nodes are visited
        if visited_mask == (1 << n) - 1:
            # Check if we have found a better distance
            if current_distance < best_distance:
                best_distance = current_distance
                best_path = path_
            continue

        # Check all neighbors
        for neighbor_index in range(n):
            if neighbor_index == current_index:
                continue

            # Calculate the new visited mask and the new distance
            new_visited_mask = visited_mask | (1 << neighbor_index)
            distance = math.sqrt((coordinates[current_index][0] - coordinates[neighbor_index][0]) ** 2 + (coordinates[current_index][1] - coordinates[neighbor_index][1]) ** 2)
            new_distance = current_distance + distance
            new_path = path_ + [neighbor_index]

            # If this path is shorter, consider it
            if (neighbor_index, new_visited_mask) not in distances or new_distance < distances[(neighbor_index, new_visited_mask)]:
                distances[(neighbor_index, new_visited_mask)] = new_distance
                heapq.heappush(priority_queue, (int(new_distance), neighbor_index, new_visited_mask, new_path))

    return best_distance, best_path


def search_and_throw_continous(max_error=0.05):
    """
    无人机如果在20s内没有完成对准，则放弃搜索，直接投放
    :param max_error: 误差阈值
    """
    # 飞到投放区中心
    STEVE.vflyto(search_point[0], search_point[1], search_point[2],0.5, 0.3)
    # 无人机摄像头回传的图像中心，用来做对准PID
    img_xc, img_yc = 630, 353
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
            STEVE.servo_ctrl(True)
            return
        else:
            STEVE.send_vel(0, 0, 0.5, vel_angle)
            search_time += 0.11

    # 对准投放桶
    while keep_time < 0.75 and force_time < 30:
        rospy.sleep(0.1)
        force_time += 0.11
        boxes = yolo.temp.copy()
        boxes.sort(key=lambda x: abs(x[0] - locked_pos[0]) + abs(x[1] - locked_pos[1]), reverse=False)
        if len(boxes) == 0 or STEVE.current_position_.z - STEVE.home_pose_.z < 0.5:
            # 没有检测到目标或者无人机过低
            STEVE.send_vel(0, 0, 0.5, vel_angle)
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
            func_z = (160 - d_)

            pid_x = PID(Kp=0.00175, Ki=0.001, Kd=0.00175, setpoint=0)
            pid_y = PID(Kp=0.00175, Ki=0.001, Kd=0.00175, setpoint=0)
            pid_z = PID(Kp=0.00175, Ki=0.001, Kd=0.00175, setpoint=0)

            # pid_x = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)
            # pid_y = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)
            # pid_z = PID(Kp=0.001775, Ki=0.001, Kd=0.00095, setpoint=0)

            pid_x.output_limits = (-0.75, 0.75)
            pid_y.output_limits = (-0.75, 0.75)
            pid_z.output_limits = (-0.35, 0.35)

            vx = pid_x(func_x)
            vy = pid_y(func_y)
            vz = pid_z(func_z)

            print('vx:', vx, 'vy:', vy, 'vz:', vz)
            STEVE.send_vel(vx, vy, vz, vel_angle)

            if abs(vx) < max_error and abs(vy) < max_error and abs(vz) < max_error:
                print('focusing')
                keep_time += 0.11
            else:
                print('bias')
                keep_time = 0
    print('keep_time:', keep_time)
    print('force_time:', force_time)
    STEVE.servo_ctrl(True)
    STEVE.position_keephere(1)


def cv2_draw_path(image, coordinates, line_thickness=2):
    for index_ in range(len(coordinates)):
        if index_ == len(coordinates) - 1:
            break

        cv2.line(image, (int(coordinates[index_][0]), int(coordinates[index_][1])), (int(coordinates[index_ + 1][0]), int(coordinates[index_ + 1][1])), (0, 255, 0), int(line_thickness))

    return image


# ================================================================================================================================================

def scan_and_detect():
    """
    基本原理：无人机在侦查区域悬停，同时向下拍照并识别，然后将框挨个追加到存储列表中
    每次追加时，检测新增的框是否与之前的重合，如果是，则跳过当前框
    """

    # ------------------------ 扫描阶段 -----------------------------
    scan_point = (20*0.6, -1.8, 3)
    # 飞到投放区中心
    STEVE.vflyto(scan_point[0], scan_point[1], scan_point[2], pos_angle, 0.1)

    # shulker.position_keephere(1)
    current_detections_arr_ = yolo.temp
    print("yolo detections: {}".format(current_detections_arr_))

    current_detections_arr_.insert(0, [img_width / 2, img_height / 2])
    shortest_distance, path = dijkstra_visit_all(current_detections_arr_)
    distance_sort_arr_ = [current_detections_arr_[index] for index in path]

    img_with_path_ = cv2_draw_path(yolo.output_image, distance_sort_arr_)

    # Save the image as a JPG file
    output_image_path = "dijkstra.jpg"
    cv2.imwrite(output_image_path, img_with_path_)

    # Open the image using the default Linux image viewer
    os.system(f'xdg-open {output_image_path}')

    # plot_path(current_detections_arr_, path)
    distance_sort_arr_.pop(0)
    print("sorted detections: {}".format(distance_sort_arr_))
    for i in range(len(distance_sort_arr_)):
        x, y = calcu_position_with_h(distance_sort_arr_[i][0], distance_sort_arr_[i][1], scan_point[2])
        STEVE.vflyto(x+scan_point[0], y+scan_point[1], 0.9)
        print("Arrived at bucket, wait for 1 seconds...")

        STEVE.position_keephere(1)


STEVE.arm_and_takeoff(2, 1, 0.5)
search_point = (6.6, -7 * 0.6, 1.5)
search_and_throw_continous(0.05)
scan_and_detect()
STEVE.vflyto(0, 0, 2, 0.25)
# STEVE.vflyto(0, 0, 1)
STEVE.land()
