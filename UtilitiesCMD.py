"""
在minecraft中，末影之眼引导玩家走向末地
这个文件包含和计算相关的一些函数，这是一个辅助程序
这个文件溯源为
ender_eye <- coconut
"""

import numpy as np
import math
import heapq

# 天津大学南场足球场场地标定
p_o = np.array([44.610, -1.125])  # Origin point of drone, position measured using RTK or GPS
p_forward = np.array([44.643, 45.245])    # Drone forward direction vector in x, y absolute frame of reference, position measured using RTK or GPS
p_left = np.array([-9.892, -1.122])   # Drone left direction vector in x, y absolute frame of reference, position measured using RTK or GPS

# 天津大学48教实验室楼下场地标定
# p_o = np.array([-6.89,-2.24])              # 原点，取右下角一个位置作为原点
# p_forward = np.array([-6.94,-22.68])   # 向前，从原点沿着正前方向前移动，大概30-50米
# p_left = np.array([3.90,-2.27])          # 向左，返回原点，沿着原点向正左方向移动大概10米（越远越精确）

# flight site forward direction vector
e_x_ = (p_forward - p_o) / np.linalg.norm(p_forward - p_o)
# flight site left direction vector
e_y_ = (p_left - p_o) / np.linalg.norm(p_left - p_o)

# *********************如果实际方向与标定飞行方向相反，加上这两行**************************
# e_x_ = -e_x_
# e_y_ = -e_y_

# 与东方向的夹角
def calc_theta(target_vector=e_x_) -> float:
    """
    Calculate the angle between relative x-axis and absolute x-axis, in anticlockwise direction
    :param target_vector: relative x-axis, ie the relative forward direction vector
    :return: returns the angle between relative x-axis and absolute x-axis
    """
    theta = np.arccos(np.dot(target_vector, np.array([1, 0])) / np.linalg.norm(target_vector))

    if p_forward[1] < 0:
        return float(math.pi - theta + math.pi)

    return float(theta)


def calc_pose_relative(position_x, position_y):
    """
    Calculates the relative position of the drone inside the e_x_ and e_y_ coordinate frame.
    :param position_x: the current position x of the drone in global coordinate frame
    :param position_y: the current position y of the drone in global coordinate frame
    :return: returns relative position of the drone in e_x_ and e_y_ coordinate frame
    """
    rt_vector = np.array([position_x, position_y])
    scalar_vector_x = np.dot(rt_vector, e_x_)
    scalar_vector_y = np.dot(rt_vector, e_y_)

    print(f"ex: {e_x_}")
    print(f"ex: {e_y_}")

    print(f"current x: {position_x}")
    print(f"current y: {position_y}")

    return scalar_vector_x, scalar_vector_y


# 我们在3037.5 / (h + 0.16) * d
def calc_dpp_with_height(x, y, height=4):
    """
    Calculate the Distance per Pixel(DPP) for various heights, formula varies for each camera.
    :param x: x pixel coordinates of the detected object.
    :param y: y pixel coordinates of the detected object.
    :param height: the shortest distance between camera center and ground.
    :return: returns distance between camera center and object center.
    """
    # xc, yc = 618, 282
    xc, yc = 618, 293
    px = (x - xc) / 437.5 * (height + 0.16) * 0.95
    py = (yc - y) / 437.5 * (height + 0.16) * 0.95
    # 因为摄像头和无人机坐标轴不同，因此相反，且倒置一个坐标
    return py, -px


def cluster_set(coordinates, max_distance=0.5):
    """
    Cumulative addition of the detected object's center xy coordinates value.
    :param coordinates: all the xy coordinates of detected object center over a course of time, in numpy array form.
    :param max_distance: the maximum distance between all the points before they are considered a new distinct point.
    :return: returns a 2D array of clustered points (distance between each point lower than max_distance) and an array of mean value of clustered points.
    """
    clusters = []
    for i in range(len(coordinates)):
        if i == 0:
            clusters.append([coordinates[i]])
        else:
            for j in range(len(clusters)):
                if np.linalg.norm(coordinates[i] - clusters[j][-1]) < max_distance:
                    clusters[j].append(coordinates[i])
                    break
            else:
                clusters.append([coordinates[i]])
    clusters_mean = []
    # 求各聚类的平均点
    for i in range(len(clusters)):
        clusters_mean.append(np.mean(clusters[i], axis=0))
    return clusters, clusters_mean


def calcu_front_angle_rel_east():
    """
    calculate the angle of error yaw rotation based on the vectors provided
    :return: relative yaw angle between e_x_ front vector and east vector.
    """
    dot_product = np.dot(e_x_, np.array([1, 0]))

    magnitude_v1 = np.linalg.norm(e_x_)
    magnitude_v2 = np.linalg.norm(np.array([1, 0]))

    cos_angle = dot_product / (magnitude_v1 * magnitude_v2)

    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    angle = np.arccos(cos_angle)

    return angle


def calc_new_coords(x: float, y: float):
    """
    Coordinate system transformation based on the given forward and left direction vectors, as applied to unit vectors.
    :param x: relative x coordinate value in the new coordinate system.
    :param y: relative y coordinate value in the new coordinate system.
    :return: returns x, y coordinates value in absolute frame of reference.
    """
    px, py = x * e_x_ + y * e_y_
    return float(px), float(py)


def tsp_shortest_path(coordinates):
    """
    Calculate the shortest distance to travel starting from camera center frame of reference to all given coordinates, using Travelling Salesman Problem(TSP) logic.
    :param coordinates: a 2D array containing a sets of distinct x, y coordinates of points
    :return: returns the shortest distance achieved travelling from start to end, and a 2D array of sorted coordinates that would result in the shortest overall distance
    """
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


def s_curve_trajectory(start, goal, v_max=2.0, a_max=1.0, dt=0.05):
    """
    Generate smooth trapezoidal trajectory from start to goal.
    :param: start: array containing the x y z coordinate value of current drone position.
    :param: goal: array containing the x y z coordinate value of the final goal position.
    :param: v_max: maximum velocity allowed for the entire planned S-Curve trajectory.
    :param: a_max: maximum acceleration allowed for the entire planned S-Curve trajectory.
    :param: dt: the loop rate of the main program, turned into seconds duration.
    :return: returns list of (pos, vel, acc).
    """
    distance = np.linalg.norm(goal - start)
    if distance < 1e-3:
        return [(start, np.zeros(3), np.zeros(3))]

    # Estimate times
    t_acc = v_max / a_max
    d_acc = 0.5 * a_max * t_acc**2
    if 2 * d_acc > distance:  # triangular profile
        t_acc = np.sqrt(distance / a_max)
        t_total = 2 * t_acc
    else:  # trapezoidal
        d_cruise = distance - 2 * d_acc
        t_cruise = d_cruise / v_max
        t_total = 2 * t_acc + t_cruise

    n_steps = int(np.ceil(t_total / dt))
    direction = (goal - start) / distance

    traj = []
    for i in range(n_steps + 1):
        t = i * dt
        if t < t_acc:  # accel phase
            pos = 0.5 * a_max * t**2
            vel = a_max * t
            acc = a_max
        elif t < t_total - t_acc:  # cruise
            pos = d_acc + v_max * (t - t_acc)
            vel = v_max
            acc = 0.0
        else:  # decel
            t_dec = t - (t_total - t_acc)
            pos = distance - (0.5 * a_max * (t_acc - t_dec)**2)
            vel = a_max * (t_acc - t_dec)
            acc = -a_max
        pos_vec = start + direction * pos
        vel_vec = direction * vel
        acc_vec = direction * acc
        traj.append((pos_vec, vel_vec, acc_vec))
    return traj