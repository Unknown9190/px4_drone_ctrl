from ender_eye import cluster_set, dijkstra_path
from random import shuffle
from random import randint
import matplotlib.pyplot as plt
import numpy as np

def plot_points(coordinates, mark='o'):
    plt.plot([x[0] for x in coordinates], [x[1] for x in coordinates], mark)


def generate_points(n):
    points = [
        [1, 0], [0, 2], [-2, 3], [2, -3.5], [-2, -2]
    ]

    all_points = []
    for point in points:
        for i in range(n):
            all_points.append(
                np.array(
                    [
                    point[0] + (randint(-9, 9) / 40),
                    point[1] + (randint(-9, 9) / 40)
                    ]
                )
            )
    shuffle(all_points)
    return all_points


def main():
    plt.xlim(-2.5, 2.5)
    plt.ylim(-4, 4)
    points = generate_points(20)
    points, points_mean = cluster_set(points, max_distance=0.6)
    for cluster in points:
        plot_points(cluster, 'o')
    for point in points_mean:
        plot_points([point], 'x')
    _, sorted_points = dijkstra_path(points_mean)
    plt.plot([x[0] for x in points_mean], [x[1] for x in points_mean], '*-')
    plt.show()


main()