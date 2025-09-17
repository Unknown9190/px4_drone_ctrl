import cv2
from typing import List
from ultralytics import YOLO
from sensor_msgs.msg import Image
import rospy
import cv_bridge

class ESYolo:
    def image_callback(self, ros_img_):
        cv_img_ = cv_bridge.CvBridge().imgmsg_to_cv2(ros_img_)
        cv_img_ = cv2.cvtColor(cv_img_, cv2.COLOR_BGR2RGB)
        self.img = cv_img_

    def __init__(self, pt_paths: List[str], ros_topic):
        """构造函数内传入模型文件路径，图像话题"""
        # 定义模型
        self.models = []
        for path_ in pt_paths:
            self.models.append(YOLO(path_))
        self.model = self.models[0]
        # 定义摄像头
        self.img = None
        self.img_sub = rospy.Subscriber(ros_topic, Image, callback=self.image_callback)
        self.temp = []
        self.stop = False
        self.rem_mark = False
        self.rem = []

    def start_normal(self, conf=0):
        while not self.stop:
            self.predict_once(conf)
            if self.rem_mark:
                self.rem += self.temp.copy()

    def predict_once(self, conf=0):
        img = self.model(self.img, verbose=False)[0]
        image = img.plot()
        cv2.imshow("YOLO_DETECT", image)
        cv2.waitKey(1)
        self.temp = [i[0].xywh.tolist()[0] + [i[1]] for i in zip(img.boxes, img.boxes.conf.tolist()) if i[1] > conf]

    def set_model(self, index_):
        self.model = self.models[index_]

    def __del__(self):
        cv2.destroyAllWindows()
