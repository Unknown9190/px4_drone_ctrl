"""
用来测试相机和yolo是否正常运行的文件
"""
import rospy

from ESYolo import ESYolo
yolo = ESYolo(['./bucket_high.pt'], 0)

# from Allay import Allay
#
# rospy.init_node('STEVE')
# STEVE = Allay()

while True:
    yolo.predict_rect()
    # yolo.get_camera()   
    if not yolo.temp:
        continue
    box = yolo.temp[0]
    print(box)
