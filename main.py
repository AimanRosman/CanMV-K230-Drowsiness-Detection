'''
CanMV K230 Drowsiness Detection - Optimized Web Configuration
Fixed: Non-blocking web server that doesn't interfere with detection
'''

from libs.PipeLine import PipeLine, ScopedTiming
from libs.AIBase import AIBase
from libs.AI2D import Ai2d
import os
from media.media import *
from media.sensor import *
import nncase_runtime as nn
import ulab.numpy as np
import time
import image
import aidemo
import gc
import sys
import math
from machine import Pin

# ==================== Configuration ====================
DISPLAY_MODE = "lcd2_4"  # "hdmi", "lcd3_5", or "lcd2_4"

if DISPLAY_MODE == "hdmi":
    # Original: [1920, 1080] -> becomes [1080, 1920]
    display_size = [1080, 1920]
elif DISPLAY_MODE == "lcd3_5":
    # Original: [800, 480] -> becomes [480, 800]
    display_size = [480, 800]
elif DISPLAY_MODE == "lcd2_4":
    # Original: [640, 480] -> becomes [480, 640]
    display_size = [480, 640]

# Keep sensor at supported resolution
if DISPLAY_MODE == "lcd2_4":
    # Sensor resolution remains 1280x960 (supported)
    rgb888p_size = [1280, 960]
else:
    rgb888p_size = [1920, 1080]

# Model paths
face_det_kmodel_path = "/sdcard/examples/kmodel/face_detection_320.kmodel"
face_landmark_kmodel_path = "/sdcard/examples/kmodel/face_landmark.kmodel"
anchors_path = "/sdcard/examples/utils/prior_data_320.bin"

# Detection parameters
face_det_input_size = [320, 320]
face_landmark_input_size = [192, 192]
confidence_threshold = 0.5
nms_threshold = 0.2
anchor_len = 4200
det_dim = 4

# Configurable thresholds
class Config:
    EYE_AR_THRESH = 0.24
    EYE_CLOSED_FRAMES = 12
    MOUTH_AR_THRESH = 0.6
    YAWN_FRAMES = 15
    EYE_UNDETECTED_FRAMES = 10
    HEAD_TURN_FRAMES = 1  # Frames to confirm head turn
    HEAD_TURN_DELAY_FRAMES = 10  # NEW: Frames delay before showing alert
    HEAD_LEFT_ANGLE = -15
    HEAD_RIGHT_ANGLE = 15

config = Config()

# Landmark indices
LEFT_EYE_INDICES = [35, 36, 33, 37, 39, 42, 40, 41]
RIGHT_EYE_INDICES = [89, 90, 87, 91, 93, 96, 94, 95]
MOUTH_INDICES = [52, 55, 56, 53, 59, 58, 61, 68, 67, 71, 63, 64]

# Colors
COLOR_RED = (255, 255, 0, 0)
COLOR_GREEN = (255, 0, 255, 0)
COLOR_BLUE = (255, 0, 0, 255)
COLOR_YELLOW = (255, 255, 255, 0)
COLOR_WHITE = (255, 255, 255, 255)
COLOR_CYAN = (255, 0, 255, 255)
COLOR_ORANGE = (255, 255, 165, 0)
COLOR_PURPLE = (255, 128, 0, 128)



# ==================== Helper Functions ====================
def ALIGN_UP(x, align):
    return (x + align - 1) // align * align

def euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def calculate_head_pose(landmarks):
    if len(landmarks) < 212:
        return 0.0, "Unknown"
    # Convert to Python floats to avoid numpy scalar issues
    nose_x = float(landmarks[30 * 2])
    left_x = float(landmarks[0 * 2])
    right_x = float(landmarks[16 * 2])
    face_center_x = (left_x + right_x) / 2.0
    nose_offset = nose_x - face_center_x
    face_width = abs(right_x - left_x)
    if face_width < 1:
        return 0.0, "Unknown"
    normalized_offset = nose_offset / (face_width / 2.0)
    yaw_angle = normalized_offset * 45.0
    if abs(yaw_angle) < 100:
        direction = "Left"
    elif yaw_angle > 200:
        direction = "Right"
    else:
        direction = "Front"
    return yaw_angle, direction

def eye_aspect_ratio(eye_points):
    if len(eye_points) < 6:
        return 0.3
    vertical1 = euclidean_distance(eye_points[1], eye_points[7])
    vertical2 = euclidean_distance(eye_points[2], eye_points[6])
    horizontal = euclidean_distance(eye_points[0], eye_points[4])
    if horizontal < 0.001:
        return 0.3
    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear

def mouth_aspect_ratio(mouth_points):
    if len(mouth_points) < 12:
        return 0.3
    vertical = euclidean_distance(mouth_points[2], mouth_points[8])
    horizontal = euclidean_distance(mouth_points[0], mouth_points[6])
    if horizontal < 0.001:
        return 0.3
    mar = vertical / horizontal
    return mar

# ==================== Face Detection ====================
class FaceDetApp(AIBase):
    def __init__(self, kmodel_path, model_input_size, anchors, confidence_threshold=0.25, nms_threshold=0.3, rgb888p_size=[1280,720], display_size=[1920,1080], debug_mode=0):
        super().__init__(kmodel_path, model_input_size, rgb888p_size, debug_mode)
        self.kmodel_path = kmodel_path
        self.model_input_size = model_input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.anchors = anchors
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode
        self.ai2d = Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)

    def config_preprocess(self, input_image_size=None):
        with ScopedTiming("set preprocess config", self.debug_mode > 0):
            ai2d_input_size = input_image_size if input_image_size else self.rgb888p_size
            self.ai2d.pad(self.get_pad_param(), 0, [104, 117, 123])
            self.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
            self.ai2d.build([1,3,ai2d_input_size[1],ai2d_input_size[0]], [1,3,self.model_input_size[1],self.model_input_size[0]])

    def postprocess(self, results):
        with ScopedTiming("postprocess", self.debug_mode > 0):
            res = aidemo.face_det_post_process(self.confidence_threshold, self.nms_threshold, self.model_input_size[0], self.anchors, self.rgb888p_size, results)
            if len(res) == 0:
                return res
            else:
                return res[0]

    def get_pad_param(self):
        dst_w = self.model_input_size[0]
        dst_h = self.model_input_size[1]
        ratio_w = dst_w / self.rgb888p_size[0]
        ratio_h = dst_h / self.rgb888p_size[1]
        if ratio_w < ratio_h:
            ratio = ratio_w
        else:
            ratio = ratio_h
        new_w = int(ratio * self.rgb888p_size[0])
        new_h = int(ratio * self.rgb888p_size[1])
        dw = (dst_w - new_w) / 2
        dh = (dst_h - new_h) / 2
        top = int(round(0))
        bottom = int(round(dh * 2 + 0.1))
        left = int(round(0))
        right = int(round(dw * 2 - 0.1))
        return [0, 0, 0, 0, top, bottom, left, right]

# ==================== Face Landmark ====================
class FaceLandMarkApp(AIBase):
    def __init__(self, kmodel_path, model_input_size, rgb888p_size=[1920,1080], display_size=[1920,1080], debug_mode=0):
        super().__init__(kmodel_path, model_input_size, rgb888p_size, debug_mode)
        self.kmodel_path = kmodel_path
        self.model_input_size = model_input_size
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode
        self.matrix_dst = None
        self.ai2d = Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)

    def config_preprocess(self, det, input_image_size=None):
        with ScopedTiming("set preprocess config", self.debug_mode > 0):
            ai2d_input_size = input_image_size if input_image_size else self.rgb888p_size
            self.matrix_dst = self.get_affine_matrix(det)
            affine_matrix = [self.matrix_dst[0][0], self.matrix_dst[0][1], self.matrix_dst[0][2],
                           self.matrix_dst[1][0], self.matrix_dst[1][1], self.matrix_dst[1][2]]
            self.ai2d.affine(nn.interp_method.cv2_bilinear, 0, 0, 127, 1, affine_matrix)
            self.ai2d.build([1,3,ai2d_input_size[1],ai2d_input_size[0]], [1,3,self.model_input_size[1],self.model_input_size[0]])

    def postprocess(self, results):
        with ScopedTiming("postprocess", self.debug_mode > 0):
            pred = results[0]
            half_input_len = self.model_input_size[0] // 2
            pred = pred.flatten()
            for i in range(len(pred)):
                pred[i] += (pred[i] + 1) * half_input_len
            matrix_dst_inv = aidemo.invert_affine_transform(self.matrix_dst)
            matrix_dst_inv = matrix_dst_inv.flatten()
            half_out_len = len(pred) // 2
            for kp_id in range(half_out_len):
                old_x = pred[kp_id * 2]
                old_y = pred[kp_id * 2 + 1]
                new_x = old_x * matrix_dst_inv[0] + old_y * matrix_dst_inv[1] + matrix_dst_inv[2]
                new_y = old_x * matrix_dst_inv[3] + old_y * matrix_dst_inv[4] + matrix_dst_inv[5]
                pred[kp_id * 2] = new_x
                pred[kp_id * 2 + 1] = new_y
            return pred

    def get_affine_matrix(self, bbox):
        with ScopedTiming("get_affine_matrix", self.debug_mode > 1):
            x1, y1, w, h = map(lambda x: int(round(x, 0)), bbox[:4])
            scale_ratio = (self.model_input_size[0]) / (max(w, h) * 1.5)
            cx = (x1 + w / 2) * scale_ratio
            cy = (y1 + h / 2) * scale_ratio
            half_input_len = self.model_input_size[0] / 2
            matrix_dst = np.zeros((2, 3), dtype=np.float)
            matrix_dst[0, 0] = scale_ratio
            matrix_dst[0, 1] = 0
            matrix_dst[0, 2] = half_input_len - cx
            matrix_dst[1, 0] = 0
            matrix_dst[1, 1] = scale_ratio
            matrix_dst[1, 2] = half_input_len - cy
            return matrix_dst

# ==================== Drowsiness Detector ====================
class DrowsinessDetector:
    def __init__(self, face_det_kmodel, face_landmark_kmodel, det_input_size, landmark_input_size,
                 anchors, config_obj, confidence_threshold=0.5, nms_threshold=0.2,
                 rgb888p_size=[1920,1080], display_size=[1920,1080], debug_mode=0):
        self.face_det_kmodel = face_det_kmodel
        self.face_landmark_kmodel = face_landmark_kmodel
        self.det_input_size = det_input_size
        self.landmark_input_size = landmark_input_size
        self.anchors = anchors
        self.config = config_obj
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode

        self.face_det = FaceDetApp(self.face_det_kmodel, model_input_size=self.det_input_size,
                                   anchors=self.anchors, confidence_threshold=self.confidence_threshold,
                                   nms_threshold=self.nms_threshold, rgb888p_size=self.rgb888p_size,
                                   display_size=self.display_size, debug_mode=0)
        self.face_landmark = FaceLandMarkApp(self.face_landmark_kmodel, model_input_size=self.landmark_input_size,
                                            rgb888p_size=self.rgb888p_size, display_size=self.display_size)
        self.face_det.config_preprocess()

        self.eye_closed_counter = 0
        self.yawn_counter = 0
        self.eye_undetected_counter = 0
        self.head_turned_counter = 0
        self.head_turn_delay_counter = 0  # Counter for configurable delay frames
        self.head_turn_alert_active = False  # Flag to control alert display
        self.drowsy = False
        self.yawning = False
        self.eyes_undetected = False
        self.head_turned_away = False
        self.baseline_mar = 0.0
        self.baseline_samples = []
        self.baseline_calibrated = False
        self.current_yaw_angle = 0.0
        self.current_direction = "Front"
        self.total_frames = 0
        self.drowsy_frames = 0
        self.yawn_frames = 0
        self.start_time = time.ticks_ms()

    def run(self, input_np):
        det_boxes = self.face_det.run(input_np)
        landmark_res = []
        for det_box in det_boxes:
            self.face_landmark.config_preprocess(det_box)
            res = self.face_landmark.run(input_np)
            landmark_res.append(res)
        return det_boxes, landmark_res

    def update_drowsiness(self, landmarks):
        self.total_frames += 1

        if self.baseline_calibrated:
            self.current_yaw_angle, self.current_direction = calculate_head_pose(landmarks)
        else:
            self.current_yaw_angle = 0.0
            self.current_direction = "Calibrating"

        left_eye_pts = []
        right_eye_pts = []
        mouth_pts = []

        for idx in LEFT_EYE_INDICES:
            if idx * 2 + 1 < len(landmarks):
                # Convert to Python floats to avoid numpy scalar issues
                x = float(landmarks[idx * 2])
                y = float(landmarks[idx * 2 + 1])
                left_eye_pts.append((x, y))

        for idx in RIGHT_EYE_INDICES:
            if idx * 2 + 1 < len(landmarks):
                # Convert to Python floats to avoid numpy scalar issues
                x = float(landmarks[idx * 2])
                y = float(landmarks[idx * 2 + 1])
                right_eye_pts.append((x, y))

        for idx in MOUTH_INDICES:
            if idx * 2 + 1 < len(landmarks):
                # Convert to Python floats to avoid numpy scalar issues
                x = float(landmarks[idx * 2])
                y = float(landmarks[idx * 2 + 1])
                mouth_pts.append((x, y))

        eyes_detected = len(left_eye_pts) >= 6 and len(right_eye_pts) >= 6

        if eyes_detected:
            left_ear = eye_aspect_ratio(left_eye_pts)
            right_ear = eye_aspect_ratio(right_eye_pts)
            ear = (left_ear + right_ear) / 2.0
            self.eye_undetected_counter = 0
            self.eyes_undetected = False
        else:
            ear = 0.0
            self.eye_undetected_counter += 1
            if self.eye_undetected_counter >= self.config.EYE_UNDETECTED_FRAMES:
                if not self.eyes_undetected:
                    print("ALERT: Eyes not detected!")
                self.eyes_undetected = True

        if len(mouth_pts) >= 8:
            mar = mouth_aspect_ratio(mouth_pts)
        else:
            mar = 0.3

        if not self.baseline_calibrated and mar < self.config.MOUTH_AR_THRESH:
            self.baseline_samples.append(mar)
            if len(self.baseline_samples) >= 30:
                self.baseline_mar = sum(self.baseline_samples) / len(self.baseline_samples)
                self.baseline_calibrated = True
                print("Baseline: " + str(round(self.baseline_mar, 3)))

        if eyes_detected and ear < self.config.EYE_AR_THRESH:
            self.eye_closed_counter += 1
            if self.eye_closed_counter >= self.config.EYE_CLOSED_FRAMES:
                if not self.drowsy:
                    print("ALERT: Eyes closed!")
                self.drowsy = True
                self.drowsy_frames += 1
        else:
            if eyes_detected:
                self.eye_closed_counter = 0
                if self.drowsy and not self.eyes_undetected:
                    self.drowsy = False

        if self.eyes_undetected:
            self.drowsy = True
            self.drowsy_frames += 1

        # Head turn detection with configurable delay
        if self.current_direction in ["Left", "Right"]:  # Only trigger for actual left/right turns
            self.head_turned_counter += 1
            if self.head_turned_counter >= self.config.HEAD_TURN_FRAMES:
                if not self.head_turned_away:
                    print("ALERT: Head not facing front!")
                    self.head_turn_delay_counter = 0  # Reset delay counter when head first turns
                self.head_turned_away = True

                # Increment delay counter and check if configured frames have passed
                self.head_turn_delay_counter += 1
                if self.head_turn_delay_counter >= self.config.HEAD_TURN_DELAY_FRAMES:
                    if not self.head_turn_alert_active:
                        print("ALERT: Head turned for " + str(self.config.HEAD_TURN_DELAY_FRAMES) + " frames!")
                    self.head_turn_alert_active = True
        else:
            if self.head_turned_away:
                print("Head returned front")
            self.head_turned_counter = 0
            self.head_turned_away = False
            self.head_turn_alert_active = False  # Reset alert state when head returns to front
            self.head_turn_delay_counter = 0

        if mar > self.config.MOUTH_AR_THRESH:
            self.yawn_counter += 1
            if self.yawn_counter >= self.config.YAWN_FRAMES:
                if not self.yawning:
                    print("ALERT: Yawn detected!")
                self.yawning = True
                self.yawn_frames += 1
        else:
            self.yawn_counter = 0
            self.yawning = False

        return ear, mar

    def get_yawn_intensity(self, mar):
        if not self.baseline_calibrated:
            if mar < self.config.MOUTH_AR_THRESH:
                return 0.0
            return min(100.0, (mar - self.config.MOUTH_AR_THRESH) * 200)
        mar_increase = mar - self.baseline_mar
        if mar_increase <= 0:
            return 0.0
        intensity = min(100.0, 100.0 * (1 - math.exp(-3 * mar_increase)))
        return intensity

    def draw_result(self, pl, det_boxes, landmark_res, ear, mar):
        pl.osd_img.clear()

        if det_boxes:
            for det in det_boxes:
                x, y, w, h = map(lambda x: int(round(x, 0)), det[:4])
                x = x * self.display_size[0] // self.rgb888p_size[0]
                y = y * self.display_size[1] // self.rgb888p_size[1]
                w = w * self.display_size[0] // self.rgb888p_size[0]
                h = h * self.display_size[1] // self.rgb888p_size[1]
                pl.osd_img.draw_rectangle(x, y, w, h, color=COLOR_BLUE, thickness=2)

            for pred in landmark_res:
                for i in range(len(pred) // 2):
                    x = int(pred[i * 2] * self.display_size[0] // self.rgb888p_size[0])
                    y = int(pred[i * 2 + 1] * self.display_size[1] // self.rgb888p_size[1])
                    pl.osd_img.draw_circle(x, y, 1, color=COLOR_GREEN, thickness=-1)

                for idx in LEFT_EYE_INDICES:
                    if idx * 2 + 1 < len(pred):
                        x = int(pred[idx * 2] * self.display_size[0] // self.rgb888p_size[0])
                        y = int(pred[idx * 2 + 1] * self.display_size[1] // self.rgb888p_size[1])
                        pl.osd_img.draw_circle(x, y, 4, color=COLOR_CYAN, thickness=-1)

                for idx in RIGHT_EYE_INDICES:
                    if idx * 2 + 1 < len(pred):
                        x = int(pred[idx * 2] * self.display_size[0] // self.rgb888p_size[0])
                        y = int(pred[idx * 2 + 1] * self.display_size[1] // self.rgb888p_size[1])
                        pl.osd_img.draw_circle(x, y, 4, color=COLOR_CYAN, thickness=-1)

                for idx in MOUTH_INDICES:
                    if idx * 2 + 1 < len(pred):
                        x = int(pred[idx * 2] * self.display_size[0] // self.rgb888p_size[0])
                        y = int(pred[idx * 2 + 1] * self.display_size[1] // self.rgb888p_size[1])
                        pl.osd_img.draw_circle(x, y, 4, color=COLOR_ORANGE, thickness=-1)

                left_eye_points = []
                for idx in LEFT_EYE_INDICES:
                    if idx * 2 + 1 < len(pred):
                        x = int(pred[idx * 2] * self.display_size[0] // self.rgb888p_size[0])
                        y = int(pred[idx * 2 + 1] * self.display_size[1] // self.rgb888p_size[1])
                        left_eye_points.append((x, y))
                for i in range(len(left_eye_points)):
                    next_i = (i + 1) % len(left_eye_points)
                    pl.osd_img.draw_line(left_eye_points[i][0], left_eye_points[i][1],
                                        left_eye_points[next_i][0], left_eye_points[next_i][1],
                                        color=COLOR_CYAN, thickness=2)

                right_eye_points = []
                for idx in RIGHT_EYE_INDICES:
                    if idx * 2 + 1 < len(pred):
                        x = int(pred[idx * 2] * self.display_size[0] // self.rgb888p_size[0])
                        y = int(pred[idx * 2 + 1] * self.display_size[1] // self.rgb888p_size[1])
                        right_eye_points.append((x, y))
                for i in range(len(right_eye_points)):
                    next_i = (i + 1) % len(right_eye_points)
                    pl.osd_img.draw_line(right_eye_points[i][0], right_eye_points[i][1],
                                        right_eye_points[next_i][0], right_eye_points[next_i][1],
                                        color=COLOR_CYAN, thickness=2)

                mouth_points = []
                for idx in MOUTH_INDICES:
                    if idx * 2 + 1 < len(pred):
                        x = int(pred[idx * 2] * self.display_size[0] // self.rgb888p_size[0])
                        y = int(pred[idx * 2 + 1] * self.display_size[1] // self.rgb888p_size[1])
                        mouth_points.append((x, y))
                for i in range(len(mouth_points)):
                    next_i = (i + 1) % len(mouth_points)
                    pl.osd_img.draw_line(mouth_points[i][0], mouth_points[i][1],
                                        mouth_points[next_i][0], mouth_points[next_i][1],
                                        color=COLOR_ORANGE, thickness=2)

        y_pos = 30
        ear_color = COLOR_RED if ear < self.config.EYE_AR_THRESH else COLOR_GREEN
        mar_color = COLOR_RED if mar > self.config.MOUTH_AR_THRESH else COLOR_GREEN

        ear_str = "EAR:" + str(round(ear, 2))
        mar_str = "MAR:" + str(round(mar, 2))

        pl.osd_img.draw_string_advanced(10, y_pos, 24, ear_str, color=ear_color)
        y_pos += 30
        pl.osd_img.draw_string_advanced(10, y_pos, 24, mar_str, color=mar_color)
        y_pos += 30

        # Changed color logic for head position text
        if self.current_direction == "Calibrating":
            direction_color = COLOR_YELLOW
        elif self.current_direction == "Front":
            direction_color = COLOR_YELLOW  # Changed from COLOR_GREEN to COLOR_YELLOW
        else:  # Left or Right
            direction_color = COLOR_RED

        head_str = "Head:" + self.current_direction
        pl.osd_img.draw_string_advanced(10, y_pos, 24, head_str, color=direction_color)
        y_pos += 30

        # Convert yaw_angle to Python int before string conversion
        angle_str = "Ang:" + str(int(float(self.current_yaw_angle)))
        pl.osd_img.draw_string_advanced(10, y_pos, 20, angle_str, color=direction_color)
        y_pos += 28

        if self.baseline_calibrated:
            base_str = "Base:" + str(round(self.baseline_mar, 2))
            pl.osd_img.draw_string_advanced(10, y_pos, 18, base_str, color=COLOR_WHITE)
            y_pos += 24
            yawn_intensity = self.get_yawn_intensity(mar)
            yawn_str = "Yawn:" + str(int(yawn_intensity)) + "%"
            pl.osd_img.draw_string_advanced(10, y_pos, 18, yawn_str, color=COLOR_YELLOW)
        else:
            progress = len(self.baseline_samples)
            cal_str = "Cal:" + str(progress) + "/30"
            pl.osd_img.draw_string_advanced(10, y_pos, 18, cal_str, color=COLOR_YELLOW)

        alert_y = self.display_size[1] - 150

        if self.drowsy:
            if self.eyes_undetected:
                alert_text = "EYES NOT DETECTED!"
            else:
                alert_text = "DROWSINESS ALERT!"
            pl.osd_img.draw_rectangle(5, alert_y, 450, 60, color=COLOR_RED, thickness=-1)
            pl.osd_img.draw_string_advanced(15, alert_y + 30, 28, alert_text, color=COLOR_WHITE)
            alert_y += 70

        # Only show alert after configured frames of continuous head turn
        if self.head_turn_alert_active:
            head_alert = "KEEP YOUR EYES ON THE ROAD"
            pl.osd_img.draw_rectangle(5, alert_y, 450, 60, color=COLOR_PURPLE, thickness=-1)
            pl.osd_img.draw_string_advanced(15, alert_y + 30, 28, head_alert, color=COLOR_WHITE)
            alert_y += 70

        if self.yawning:
            pl.osd_img.draw_rectangle(5, alert_y, 450, 60, color=COLOR_ORANGE, thickness=-1)
            pl.osd_img.draw_string_advanced(15, alert_y + 30, 28, "YAWNING DETECTED!", color=COLOR_WHITE)

# ==================== Main ====================
if __name__ == "__main__":
    # Load anchors
    anchors = np.fromfile(anchors_path, dtype=np.float)
    anchors = anchors.reshape((anchor_len, det_dim))

    pl = PipeLine(rgb888p_size=rgb888p_size, display_size=display_size, display_mode=DISPLAY_MODE)

    if DISPLAY_MODE == "lcd2_4":
        pl.create(Sensor(width=1280, height=960))
    else:
        pl.create(Sensor(width=1920, height=1080))

    detector = DrowsinessDetector(face_det_kmodel_path, face_landmark_kmodel_path,
                                  det_input_size=face_det_input_size,
                                  landmark_input_size=face_landmark_input_size,
                                  anchors=anchors, config_obj=config,
                                  confidence_threshold=confidence_threshold,
                                  nms_threshold=nms_threshold, rgb888p_size=rgb888p_size,
                                  display_size=display_size)

    print("=" * 50)
    print("K230 Drowsiness Detection System")
    print("=" * 50)
    print("Features:")
    print("- Eyes closed detection")
    print("- Eyes not detected alert")
    print("- Head position tracking (configurable delay)")
    print("- Yawn detection")
    print("-90 degree orientation")
    print("=" * 50)

    clock = time.clock()
    frame_count = 0
    ear = 0.0
    mar = 0.0

    try:
        while True:
            clock.tick()

            # Get frame from pipeline
            img = pl.get_frame()

            # Convert to image.Image for rotation
            img_obj = image.Image(img, copy=False)

            # Rotate image by -90 degrees (clockwise 90)
            rotated_img_obj = img_obj.rotate(-90)

            # Convert back to numpy array for processing
            rotated_img = rotated_img_obj.to_numpy()

            # Run detection on rotated image
            det_boxes, landmark_res = detector.run(rotated_img)

            if landmark_res:
                ear, mar = detector.update_drowsiness(landmark_res[0])

            detector.draw_result(pl, det_boxes, landmark_res, ear, mar)
            pl.show_image()

            frame_count += 1
            if frame_count % 50 == 0:
                gc.collect()

            # Print status every frame
            if frame_count % 30 == 0:
                # Convert to Python types before string operations
                yaw_angle = int(float(detector.current_yaw_angle))
                head_info = detector.current_direction + "(" + str(yaw_angle) + ")"
                print("FPS:" + str(round(clock.fps(), 1)) + " EAR:" + str(round(ear, 2)) + " MAR:" + str(round(mar, 2)) + " Head:" + head_info)

    except Exception as e:
        sys.print_exception(e)
    finally:
        elapsed = (time.ticks_ms() - detector.start_time) / 1000.0
        drowsy_pct = (detector.drowsy_frames / detector.total_frames * 100) if detector.total_frames > 0 else 0
        yawn_pct = (detector.yawn_frames / detector.total_frames * 100) if detector.total_frames > 0 else 0

        print("\n" + "=" * 50)
        print("Final Statistics:")
        print("  Runtime: " + str(round(elapsed, 1)) + "s")
        print("  Frames: " + str(detector.total_frames))
        print("  Drowsiness: " + str(round(drowsy_pct, 1)) + "%")
        print("  Yawning: " + str(round(yawn_pct, 1)) + "%")
        print("=" * 50)

        detector.face_det.deinit()
        detector.face_landmark.deinit()
        pl.destroy()
