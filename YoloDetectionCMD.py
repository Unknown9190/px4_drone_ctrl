"""
Main Control Class object for YOLO, recommended to be initiated as a separate thread
Giving YOLO model .pt paths and the video feed ID as parameters when initializing the object
Used for live video feed YOLO predictions, contains camera matrix and distortion coeffs for distortion correcting
"""

import cv2
import rospy
import sensor_msgs.msg
from typing import List
import threading
from ultralytics import YOLO
import numpy as np
from cv_bridge import CvBridge
import pyrealsense2 as rs

# camera matrix of the cuadc drone for bottle ejection
camera_matrix = np.array([
    [629.600379, 0.000000, 653.214410],
    [0.000000, 633.383546, 358.538125],
    [0.000000, 0.000000, 1.000000]
])

distortion_coeffs = np.array(
    [-0.297912, 0.072836, -0.000192, -0.000802, 0.000000]
)

class YoloDetectionCMD:
    def __init__(self, pt_paths: List[str], cap_id=None, image_topic=None, use_rs_cam=None, img_width=1280, img_height=720, fps=30, depth_topic=None, enable_viewport=True):
        """
        Initialization for the YOLO class, with support for direct OpenCV camera reading, ROS image topic subscribing, and RealSense camera streaming. The priority for each supported video streaming method is ROS > OpenCV > RealSense.
        :param pt_paths: paths to reach the desired YOLO model
        :param cap_id: camera ID for OpenCV (int)
        :param image_topic: ROS image topic name (string)
        :param use_rs_cam: whether to use RealSense stream or not (bool)
        :param img_width: image width of the desired video stream, only for OpenCV and RealSense use case (int)
        :param img_height: image height of the desired video stream, only for OpenCV and RealSense use case (int)
        :param fps: frames per second of the desired video stream, only for OpenCV and RealSense use case (int)
        """
        self.CAM_MODE_CV2 = 1
        self.CAM_MODE_ROS_TOPIC = 2
        self.CAM_MODE_REALSENSE = 3
        self.cam_mode = 0
        self.enable_viewport = enable_viewport

        self.depth_topic = depth_topic

        self.image_received_event = threading.Event()
        self.latest_ros_frame = sensor_msgs.msg.Image()
        self.latest_depth_frame = None
        self.bridge = CvBridge()

        self.img_width_ = int(img_width)
        self.img_height_ = int(img_height)
        self.fps_ = int(fps)

        self.temp_predictions = []
        self.depth_predictions = []
        self.bbox_3d_coords = []
        self.stop = False
        self.output_image = []
        self.rem_mark = False
        self.rem = []
        # self.rate = rospy.Rate(30)

        self.models = []
        for path_ in pt_paths:
            self.models.append(YOLO(path_))
        self.model = self.models[0]

        if image_topic is not None:
            self.__img_sub = rospy.Subscriber(image_topic, sensor_msgs.msg.Image, self.__image_callback__)

            if depth_topic is not None:
                self.__depth_sub = rospy.Subscriber(depth_topic, sensor_msgs.msg.Image, self.__depth_callback__)

            self.cam_mode = self.CAM_MODE_ROS_TOPIC
            rospy.loginfo(f"(+) Subscribed to ROS image topic: {image_topic}")

            rospy.loginfo("(+) Waiting for first image from ROS topic ...")
            self.image_received_event.wait()
            rospy.loginfo("(+) First image received")

        elif cap_id is not None:
            self.cap = cv2.VideoCapture(cap_id)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.img_width_)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.img_height_)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps_)

            ret, frame = self.cap.read()
            if not self.cap.isOpened():
                rospy.logerr(f"(!) Camera with ID {cap_id} could not be opened!")
                raise ValueError(f"Camera with ID {cap_id} could not be opened.")

            if not ret or frame is None:
                rospy.logerr(f"(!) Failed to read from camera ID {cap_id} during YoloDetectionCMD init!")
                raise ValueError(f"Failed to read from camera ID {cap_id} during YoloDetectionCMD init.")

            self.cam_mode = self.CAM_MODE_CV2
            rospy.loginfo(f"(+) Using OpenCV video capture with camera ID: {cap_id}")

        elif use_rs_cam is not None:
            self.pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.color, self.img_width_, self.img_height_, rs.format.bgr8, self.fps_)
            self.pipeline.start(config)

            self.cam_mode = self.CAM_MODE_REALSENSE
            rospy.loginfo(f"(+) Using RealSense Stream to capture video")

        else:
            rospy.logerr(f"(!) Either 'cap_id', 'image_topic' or 'use_rs_cam' must be set when using YOLODetectionCMD!")
            raise ValueError("Either 'cap_id', 'image_topic' or 'use_rs_cam' must be set when using YOLODetectionCMD")

    def __image_callback__(self, msg: sensor_msgs.msg.Image()):
        self.latest_ros_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.img_height_ = msg.height
        self.img_width_ = msg.width
        self.image_received_event.set()

    def __depth_callback__(self, msg: sensor_msgs.msg.Image()):
        self.latest_depth_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

    def init_norm(self, conf=0.2):
        """
        Initialize the YOLO session normally with no distortion correcting.
        :param conf: minimum confidence score for YOLO to be considered a successful detection. (int)
        """
        rospy.loginfo(f"(+) Confidence Score set to {conf * 100}% without Modification")
        while not self.stop:
            self.predict_once(conf)
            # self.rate.sleep()
            if self.rem_mark:
                self.rem += self.temp_predictions.copy()

    def init_rect(self, conf=0.2):
        """
        Initialize the YOLO session with distortion correcting that maps the undistorted image to a flat 2D plane in file YOLODetectionCMD.py.
        :param conf: minimum confidence score for YOLO to be considered a successful detection. (int)
        """
        rospy.loginfo(f"(+) Confidence Score set to {conf * 100}% with Distortion Correction")
        while not self.stop:
            self.predict_rect(conf)
            # self.rate.sleep()
            if self.rem_mark:
                self.rem += self.temp_predictions.copy()

    def predict_once(self, conf=0.2):
        """
        Using the YOLO predefined models to detect objects in the live camera video feed, with each call to this function execute the prediction once, no undistortion.
        :param conf: minimum confidence score for YOLO to be considered a successful detection. (float)
        """
        img = np.zeros((self.img_height_, self.img_width_, 3), np.uint8)

        if self.cam_mode == self.CAM_MODE_CV2:
            ret, img = self.cap.read()

            if not ret:
                rospy.logwarn(f"(-) Warning: Unable to Capture Video Feed! Retrying Indefinitely ... ")
                while not ret:
                    ret, img = self.cap.read()

        elif self.cam_mode == self.CAM_MODE_ROS_TOPIC:
            img = self.latest_ros_frame

        elif self.cam_mode == self.CAM_MODE_REALSENSE:
            frames = self.pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()

            if not color_frame:
                rospy.logwarn(f"(-) Warning: Unable to Get RealSense Stream! Retrying Indefinitely ... ")
                while not color_frame:
                    frames = self.pipeline.wait_for_frames()
                    color_frame = frames.get_color_frame()

            img = np.asanyarray(color_frame.get_data())

        img = self.model(img, verbose=False, conf=conf)[0]
        self.temp_predictions = [i[0].xywh.tolist()[0] + [i[1]] for i in zip(img.boxes, img.boxes.conf.tolist()) if i[1] > conf]
        img = img.plot()

        if self.depth_topic is not None:
            bbox = self.depth_calc()

            for i, detection in enumerate(self.temp_predictions):
                x1_inner = int(bbox[i][0])
                y1_inner = int(bbox[i][1])
                x2_inner = int(bbox[i][2])
                y2_inner = int(bbox[i][3])

                cv2.rectangle(img, (x1_inner, y1_inner), (x2_inner, y2_inner), (0, 255, 0), 2)

                depth_text = f"{self.depth_predictions[i]:.2f} m" if not np.isnan(self.depth_predictions[i]) else "NaN"
                text_x = max(x1_inner, 0)
                text_y = max(y1_inner - 10, 10)
                cv2.putText(img, depth_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            self.deproject_pixel_to_3d()

        self.output_image = img

        if self.enable_viewport is True:
            cv2.imshow("YOLO Detections Norm", self.output_image)
            cv2.waitKey(1)

    def predict_rect(self, conf=0.2):
        """
        Using the YOLO predefined models to detect objects in the live camera video feed, with each call to this function execute the prediction once, with undistortion.
        :param conf: minimum confidence score for YOLO to be considered a successful detection. (float)
        """
        img = np.zeros((self.img_height_, self.img_width_, 3), np.uint8)

        if self.cam_mode == self.CAM_MODE_CV2:
            ret, img = self.cap.read()

            if not ret:
                rospy.logwarn(f"(-) Warning: Unable to Capture Video Feed! Retrying Indefinitely ... ")
                while not ret:
                    ret, img = self.cap.read()

        elif self.cam_mode == self.CAM_MODE_ROS_TOPIC:
            img = self.latest_ros_frame

        elif self.cam_mode == self.CAM_MODE_REALSENSE:
            frames = self.pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()

            if not color_frame:
                rospy.logwarn(f"(-) Warning: Unable to Get RealSense Stream! Retrying Indefinitely ... ")
                while not color_frame:
                    frames = self.pipeline.wait_for_frames()
                    color_frame = frames.get_color_frame()

            img = np.asanyarray(color_frame.get_data())

        self.img_height_, self.img_width_ = img.shape[:2]
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(cameraMatrix=camera_matrix,
                                                               distCoeffs=distortion_coeffs,
                                                               imageSize=(self.img_width_, self.img_height_),
                                                               alpha=1,
                                                               newImgSize=(self.img_width_, self.img_height_))
        img = cv2.undistort(img, camera_matrix, distortion_coeffs, None, new_camera_matrix)

        x, y, self.img_width_, self.img_height_ = roi

        if self.img_width_ == 0 or self.img_height_ == 0:
            rospy.logerr(f"(!) Region of Interest (ROI) results in 0 width or height! Use init_norm instead if using Realsense Camera or Camera with no distortions!")
            raise ValueError(f"Region of Interest (ROI) results in 0 width or height, use init_norm instead if using Realsense Camera or Camera with no distortions")

        img = img[y:y + self.img_height_, x:x + self.img_width_]

        img = self.model(img, verbose=False, conf=conf)[0]
        self.temp_predictions = [i[0].xywh.tolist()[0] + [i[1]] for i in zip(img.boxes, img.boxes.conf.tolist()) if i[1] > conf]
        img = img.plot()

        if self.depth_topic is not None:
            bbox = self.depth_calc()

            for i, detection in enumerate(self.temp_predictions):
                x1_inner = int(bbox[i][0])
                y1_inner = int(bbox[i][1])
                x2_inner = int(bbox[i][2])
                y2_inner = int(bbox[i][3])

                cv2.rectangle(img, (x1_inner, y1_inner), (x2_inner, y2_inner), (0, 255, 0), 2)

                depth_text = f"{self.depth_predictions[i]:.2f} m" if not np.isnan(self.depth_predictions[i]) else "NaN"
                text_x = max(x1_inner, 0)
                text_y = max(y1_inner - 10, 10)
                cv2.putText(img, depth_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            self.deproject_pixel_to_3d()

        self.output_image = img

        if self.enable_viewport is True:
            cv2.imshow("YOLO Detections Rect", self.output_image)
            cv2.waitKey(1)

    def set_model(self, index_):
        self.model = self.models[index_]

    def depth_calc(self):
        if self.latest_depth_frame is None:
            return []

        self.depth_predictions = []
        bbox = []

        for detection in self.temp_predictions:
            x_center, y_center, w, h, conf = detection

            x1_outer = int(max(x_center - w / 2, 0))
            y1_outer = int(max(y_center - h / 2, 0))
            x2_outer = int(min(x_center + w / 2, self.latest_depth_frame.shape[1]))
            y2_outer = int(min(y_center + h / 2, self.latest_depth_frame.shape[0]))

            bbox.append([x1_outer, y1_outer, x2_outer, y2_outer])

            roi_depth = self.latest_depth_frame[y1_outer:y2_outer, x1_outer:x2_outer].astype(np.float32)
            roi_values = roi_depth[roi_depth > 0]

            if roi_values.size > 0:
                # Step 1: Get minimum (foreground) depth
                min_depth = np.min(roi_values)
                diameter_m = 0.37  # meters
                diameter_mm = diameter_m * 1000.0  # convert to mm, because depth image is in mm

                # Foreground = pixels between min depth and min depth + 0.74m
                foreground_mask = (roi_depth >= min_depth) & (roi_depth <= min_depth + diameter_mm)

                # Step 2: Optional - clean up the mask with morphology (requires OpenCV)
                foreground_mask = foreground_mask.astype(np.uint8) * 255
                foreground_mask = cv2.medianBlur(foreground_mask, 5)

                # Step 3: Mask depth and compute mean only from foreground
                filtered_depth_values = roi_depth[foreground_mask == 255]
                filtered_depth_values = filtered_depth_values[filtered_depth_values > 0]

                if filtered_depth_values.size > 0:
                    depth = np.mean(filtered_depth_values) / 1000.0  # convert mm to meters
                else:
                    depth = float('nan')
            else:
                depth = float('nan')

            self.depth_predictions.append(depth)

        return bbox

    def deproject_pixel_to_3d(self):
        self.bbox_3d_coords = []

        for i,detection in enumerate(self.temp_predictions):
            fx = camera_matrix[0, 0]
            fy = camera_matrix[1, 1]
            cx = self.img_width_ / 2.0
            cy = self.img_height_ / 2.0

            east = (self.temp_predictions[i][0] - cx) * self.depth_predictions[i] / fx
            north = self.depth_predictions[i]
            up = - (self.temp_predictions[i][1] - cy) * self.depth_predictions[i] / fy

            self.bbox_3d_coords.append([east, north, up])

    def __del__(self):
        if self.cam_mode == self.CAM_MODE_CV2:
            self.cap.release()

        elif self.cam_mode == self.CAM_MODE_REALSENSE:
            self.pipeline.stop()

        cv2.destroyAllWindows()
        return