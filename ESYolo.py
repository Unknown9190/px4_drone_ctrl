import cv2
from typing import List
from ultralytics import YOLO
import numpy as np

zoom_factor_ = 2

# camera matrix of the cuadc drone for bottle ejection
camera_matrix = np.array([
    [629.600379, 0.000000, 653.214410],
    [0.000000, 633.383546, 358.538125],
    [0.000000, 0.000000, 1.000000]
])

distortion_coeffs = np.array([-0.297912, 0.072836, -0.000192, -0.000802, 0.000000])


class ESYolo:
    def __init__(self, pt_paths: List[str], cap_id=0):
        """构造函数内传入模型文件路径，以及摄像头的索引"""
        # 定义模型
        self.models = []
        for path_ in pt_paths:
            self.models.append(YOLO(path_))
        self.model = self.models[0]
        # 定义摄像头
        self.cap = cv2.VideoCapture(cap_id)
        self.img_height_, self.img_width_ = 720,1280
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.img_width_)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.img_height_)

        self.temp = []
        self.stop = False
        self.output_image = []
        self.rem_mark = False
        self.rem = []

    def start_normal(self, conf=0):
        while not self.stop:
            self.predict_once(conf)
            if self.rem_mark:
                self.rem += self.temp.copy()

    def start_rect(self, conf=0):
        while not self.stop:
            self.predict_rect(conf)
            if self.rem_mark:
                self.rem += self.temp.copy()

    def predict_once(self, conf=0):
        ret, img = self.cap.read()
        if not ret:
            return
        img = self.model(img, verbose=False)[0]
        image = img.plot()
        cv2.imshow("YOLO_DETECT", image)
        cv2.waitKey(1)
        self.temp = [i[0].xywh.tolist()[0] + [i[1]] for i in zip(img.boxes, img.boxes.conf.tolist()) if i[1] > conf]
        self.output_image = image

    def predict_rect(self, conf=0):
        ret, img = self.cap.read()
        if not ret:
            return

        self.img_height_, self.img_width_ = img.shape[:2]
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, distortion_coeffs,
                                                               (self.img_width_, self.img_height_), 1,
                                                               (self.img_width_, self.img_height_))
        img = cv2.undistort(img, camera_matrix, distortion_coeffs, None, new_camera_matrix)
        x, y, self.img_width_, self.img_height_ = roi
        # print(f"{self.img_width_}, {self.img_height_}")
        img = img[y:y + self.img_height_, x:x + self.img_width_]
        img = self.model(img, verbose=False)[0]
        image = img.plot()
        cv2.imshow("YOLO_DETECT", image)
        cv2.waitKey(1)
        self.temp = [i[0].xywh.tolist()[0] + [i[1]] for i in zip(img.boxes, img.boxes.conf.tolist()) if i[1] > conf]
        self.output_image = image

    def set_model(self, index_):
        self.model = self.models[index_]
        # print(f"using yolo model {self.model}")

    def __del__(self):
        return
        self.cap.release()
        cv2.destroyAllWindows()

    def get_camera(self):
        ret, img = self.cap.read()
        if ret:
            cv2.imshow('camera', img)
            cv2.waitKey(1)