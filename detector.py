"""
Headless Driver Drowsiness Detection Engine
Designed for web/cloud deployment (Streamlit + WebRTC, Docker, APIs).
No GUI (cv2.imshow), no server-side audio (pygame/pyttsx3/winsound),
and no TensorFlow dependency (uses ONNX Runtime if available, else Heuristic Mode).
"""

import os
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np

from features import FeatureExtractor
from utils import (
    SequenceBuffer,
    draw_fps,
    enhance_low_light_frame,
    extract_face_roi,
    preprocess_face_crop,
)

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_TASK_MODEL_PATH = os.path.join("models", "face_landmarker.task")
DEFAULT_ONNX_MODEL_PATH = os.path.join("models", "drowsiness_detector.onnx")

_download_lock = threading.Lock()


def ensure_face_landmarker_model(model_path=DEFAULT_TASK_MODEL_PATH):
    """
    Ensure MediaPipe's face_landmarker.task file exists locally.
    Downloads atomically from Google Cloud Storage if missing.
    """
    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        return model_path

    with _download_lock:
        if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
            return model_path

        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        tmp_path = f"{model_path}.tmp"
        try:
            urllib.request.urlretrieve(FACE_LANDMARKER_URL, tmp_path)
            os.replace(tmp_path, model_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    return model_path


def load_onnx_predictor(onnx_path=DEFAULT_ONNX_MODEL_PATH):
    """
    Try loading the ONNX Runtime predictor without requiring TensorFlow.
    Returns (predictor, mode_label). Falls back cleanly to Heuristic Mode.
    """
    if not onnx_path or not os.path.exists(onnx_path):
        return None, "Heuristic Mode (MediaPipe EAR/MAR/Head Pose)"

    try:
        from model import OnnxDrowsinessPredictor

        predictor = OnnxDrowsinessPredictor(onnx_path)
        return predictor, f"ONNX Runtime ({os.path.basename(onnx_path)})"
    except Exception as exc:
        return None, f"Heuristic Mode (ONNX unavailable: {exc})"


class HeadlessDrowsinessDetector:
    """
    Thread-safe, headless drowsiness detector suitable for real-time WebRTC
    streaming and uploaded video analysis.
    """

    STATE_ALERT = 0
    STATE_WARNING = 1
    STATE_DROWSY = 2

    COLOR_ALERT = (0, 255, 0)      # Green (BGR)
    COLOR_WARNING = (0, 255, 255)  # Yellow (BGR)
    COLOR_DROWSY = (0, 0, 255)     # Red (BGR)

    def __init__(
        self,
        onnx_model_path=DEFAULT_ONNX_MODEL_PATH,
        task_model_path=DEFAULT_TASK_MODEL_PATH,
        enable_calibration=True,
        enable_low_light=True,
        show_landmarks=False,
        mirror=True,
    ):
        self.enable_calibration = enable_calibration
        self.enable_low_light = enable_low_light
        self.show_landmarks = show_landmarks
        self.mirror = mirror

        self._lock = threading.Lock()
        self._closed = False
        self._last_timestamp_ms = -1

        # Ensure and initialize MediaPipe Tasks FaceLandmarker
        resolved_task_path = ensure_face_landmarker_model(task_model_path)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        base_options = mp_python.BaseOptions(model_asset_path=resolved_task_path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self.detector = mp_vision.FaceLandmarker.create_from_options(options)

        # Feature extractor & temporal buffer
        self.feature_extractor = FeatureExtractor()
        self.feature_extractor.set_fps(30)
        self.face_buffer = SequenceBuffer(max_length=16)

        # ONNX model (optional) with Heuristic fallback
        self.predictor, self.mode_label = load_onnx_predictor(onnx_model_path)
        self.model_loaded = self.predictor is not None

        if self.enable_calibration:
            self.feature_extractor.start_calibration(duration=5.0)

        # Telemetry & event tracking
        self.fps_history = deque(maxlen=30)
        self.telemetry_history = deque(maxlen=80)
        self.event_log = deque(maxlen=200)
        self.counts = {"ALERT": 0, "WARNING": 0, "DROWSY": 0}
        self.current_state = self.STATE_ALERT
        self.frame_count = 0
        self.last_telemetry = self._empty_telemetry()

    def _empty_telemetry(self):
        return {
            "face_detected": False,
            "state": self.STATE_ALERT,
            "state_name": "WAITING",
            "confidence": 0.0,
            "ear": 0.0,
            "ear_left": 0.0,
            "ear_right": 0.0,
            "mar": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "eye_closure_duration": 0.0,
            "mouth_open_duration": 0.0,
            "drowsiness_score": 0.0,
            "perclos": 0.0,
            "fps": 0.0,
            "is_calibrating": self.feature_extractor.is_calibrating,
            "is_calibrated": self.feature_extractor.is_calibrated,
            "baseline_ear": self.feature_extractor.baseline_ear,
            "ear_threshold": self.feature_extractor.EAR_THRESHOLD,
            "mar_threshold": self.feature_extractor.MAR_THRESHOLD,
            "frame_count": self.frame_count,
            "mode_label": self.mode_label,
            "counts": dict(self.counts),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    def set_options(self, enable_low_light=None, show_landmarks=None, mirror=None):
        with self._lock:
            if enable_low_light is not None:
                self.enable_low_light = bool(enable_low_light)
            if show_landmarks is not None:
                self.show_landmarks = bool(show_landmarks)
            if mirror is not None:
                self.mirror = bool(mirror)

    def start_calibration(self, duration=5.0):
        with self._lock:
            self.enable_calibration = True
            self.feature_extractor.start_calibration(duration=duration)

    def get_latest_telemetry(self):
        with self._lock:
            return dict(self.last_telemetry)

    def get_event_log(self):
        with self._lock:
            return list(self.event_log)

    def _heuristic_prediction(self, features):
        drowsiness_score = float(features[15])
        if drowsiness_score < 0.35:
            state = self.STATE_ALERT
            state_name = "ALERT"
            probs = {
                "alert": max(0.0, 1.0 - drowsiness_score),
                "warning": drowsiness_score * 0.6,
                "drowsy": drowsiness_score * 0.4,
            }
        elif drowsiness_score < 0.65:
            state = self.STATE_WARNING
            state_name = "WARNING"
            probs = {
                "alert": max(0.0, 1.0 - drowsiness_score),
                "warning": drowsiness_score,
                "drowsy": max(0.0, drowsiness_score - 0.25),
            }
        else:
            state = self.STATE_DROWSY
            state_name = "DROWSY"
            probs = {
                "alert": max(0.0, 1.0 - drowsiness_score),
                "warning": 0.2,
                "drowsy": drowsiness_score,
            }

        return {
            "state": state,
            "state_name": state_name,
            "raw_state": state,
            "raw_state_name": state_name,
            "confidence": drowsiness_score,
            "probabilities": probs,
        }

    def _record_state_transition(self, prediction, features):
        new_state = prediction["state"]
        state_name = prediction["state_name"]
        if new_state != self.current_state:
            self.current_state = new_state
            self.counts[state_name] = self.counts.get(state_name, 0) + 1
            self.event_log.append(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                    "state": new_state,
                    "state_name": state_name,
                    "confidence": round(float(prediction["confidence"]), 3),
                    "ear_left": round(float(features[0]), 3),
                    "ear_right": round(float(features[1]), 3),
                    "mar": round(float(features[2]), 3),
                    "yaw": round(float(features[5]), 1),
                    "pitch": round(float(features[6]), 1),
                    "roll": round(float(features[7]), 1),
                    "eye_closure_duration": round(float(features[8]), 2),
                    "mouth_open_duration": round(float(features[9]), 2),
                    "perclos": round(float(self.feature_extractor.current_perclos) * 100.0, 1),
                    "drowsiness_score": round(float(features[15]), 3),
                }
            )

    def process_frame(self, frame_bgr, timestamp_s=None):
        """
        Process a single BGR frame and return (annotated_frame_bgr, telemetry_dict).
        Safe to call from WebRTC background threads.
        """
        with self._lock:
            if self._closed:
                return frame_bgr, dict(self.last_telemetry)

            t_start = time.perf_counter()
            frame = frame_bgr.copy()

            if self.mirror:
                frame = cv2.flip(frame, 1)

            if self.enable_low_light:
                frame = enhance_low_light_frame(frame)

            h, w = frame.shape[:2]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            # Guarantee strictly increasing timestamps for MediaPipe VIDEO mode
            if timestamp_s is None:
                raw_ts_ms = int(time.monotonic() * 1000)
            else:
                raw_ts_ms = int(timestamp_s * 1000)
            timestamp_ms = max(self._last_timestamp_ms + 1, raw_ts_ms)
            self._last_timestamp_ms = timestamp_ms
            ts_sec = timestamp_ms / 1000.0

            detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)

            if not detection_result.face_landmarks:
                self.face_buffer.clear()
                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (max(10, w // 2 - 150), h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    self.COLOR_DROWSY,
                    2,
                )
                loop_time = time.perf_counter() - t_start
                if loop_time > 0:
                    self.fps_history.append(1.0 / loop_time)
                avg_fps = float(np.mean(self.fps_history)) if self.fps_history else 0.0
                frame = draw_fps(frame, avg_fps, position=(10, 30))

                self.frame_count += 1
                telemetry = self._empty_telemetry()
                telemetry["fps"] = round(avg_fps, 1)
                telemetry["state_name"] = "NO FACE"
                self.last_telemetry = telemetry
                return frame, dict(telemetry)

            landmarks = detection_result.face_landmarks[0]
            features = self.feature_extractor.extract_features_task(landmarks, w, h, ts_sec)

            ear_left = float(features[0])
            ear_right = float(features[1])
            ear_avg = (ear_left + ear_right) / 2.0
            mar = float(features[2])
            yaw, pitch, roll = float(features[5]), float(features[6]), float(features[7])

            # Personal baseline calibration update
            if self.enable_calibration and self.feature_extractor.is_calibrating:
                self.feature_extractor.update_calibration(ear_avg, mar, ts_sec)

            # Determine prediction (ONNX if loaded & buffer full, else Heuristic)
            prediction = None
            if self.model_loaded:
                face_roi = extract_face_roi(frame, landmarks, w, h, padding=0.2)
                if face_roi is not None:
                    face_processed = preprocess_face_crop(face_roi, target_size=(48, 48))
                    self.face_buffer.add(face_processed)

                if self.face_buffer.is_full():
                    seq = self.face_buffer.get_sequence()
                    try:
                        prediction = self.predictor.predict(seq)
                        # Safeguard override matching main.py
                        is_alert = (ear_avg > 0.22) and (mar < 0.45) and (pitch < 20)
                        if is_alert and prediction["state"] != self.STATE_ALERT:
                            prediction["state"] = self.STATE_ALERT
                            prediction["state_name"] = "ALERT"
                            prediction["confidence"] = 1.0
                    except Exception:
                        prediction = self._heuristic_prediction(features)
                else:
                    prediction = self._heuristic_prediction(features)
            else:
                prediction = self._heuristic_prediction(features)

            self._record_state_transition(prediction, features)
            self.telemetry_history.append((ear_avg, mar, float(features[15])))

            # Draw HUD overlays
            frame = self._draw_overlay(frame, landmarks, features, prediction, w, h, ts_sec)

            loop_time = time.perf_counter() - t_start
            if loop_time > 0:
                self.fps_history.append(1.0 / loop_time)
            avg_fps = float(np.mean(self.fps_history)) if self.fps_history else 0.0
            frame = draw_fps(frame, avg_fps, position=(w - 115, h - 130 if len(self.telemetry_history) >= 2 else 30))

            self.frame_count += 1
            telemetry = {
                "face_detected": True,
                "state": int(prediction["state"]),
                "state_name": prediction["state_name"],
                "confidence": round(float(prediction["confidence"]), 3),
                "ear": round(ear_avg, 3),
                "ear_left": round(ear_left, 3),
                "ear_right": round(ear_right, 3),
                "mar": round(mar, 3),
                "yaw": round(yaw, 1),
                "pitch": round(pitch, 1),
                "roll": round(roll, 1),
                "eye_closure_duration": round(float(features[8]), 2),
                "mouth_open_duration": round(float(features[9]), 2),
                "drowsiness_score": round(float(features[15]), 3),
                "perclos": round(float(self.feature_extractor.current_perclos) * 100.0, 1),
                "fps": round(avg_fps, 1),
                "is_calibrating": self.feature_extractor.is_calibrating,
                "is_calibrated": self.feature_extractor.is_calibrated,
                "baseline_ear": self.feature_extractor.baseline_ear,
                "ear_threshold": self.feature_extractor.EAR_THRESHOLD,
                "mar_threshold": self.feature_extractor.MAR_THRESHOLD,
                "frame_count": self.frame_count,
                "mode_label": self.mode_label,
                "counts": dict(self.counts),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            self.last_telemetry = telemetry
            return frame, dict(telemetry)

    def _draw_overlay(self, frame, landmarks, features, prediction, w, h, ts_sec):
        state = prediction["state"]
        state_name = prediction["state_name"]
        confidence = float(prediction["confidence"])
        perclos = float(self.feature_extractor.current_perclos)

        if state == self.STATE_ALERT:
            color = self.COLOR_ALERT
        elif state == self.STATE_WARNING:
            color = self.COLOR_WARNING
        else:
            color = self.COLOR_DROWSY

        # Optional 468-point face mesh landmarks
        if self.show_landmarks:
            for lm in landmarks:
                x, y = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (x, y), 1, (0, 255, 140), -1)

        # Face bounding box
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]
        x_min, x_max = max(0, int(min(xs))), min(w - 1, int(max(xs)))
        y_min, y_max = max(0, int(min(ys))), min(h - 1, int(max(ys)))
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

        # Semi-transparent top status bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 76), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.62, frame, 0.38, 0)

        cv2.putText(frame, f"STATE: {state_name}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        cv2.putText(
            frame,
            f"Conf: {confidence:.2f} | PERCLOS: {perclos * 100:.1f}%",
            (12, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

        # Calibration badge
        if self.feature_extractor.is_calibrated and self.feature_extractor.baseline_ear is not None:
            badge = (
                f"CAL EAR:{self.feature_extractor.baseline_ear:.2f}"
                f"->Thr:{self.feature_extractor.EAR_THRESHOLD:.2f}"
            )
            cv2.putText(frame, badge, (max(12, w - 230), 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 180), 1)

        # Left-side compact metrics
        ear_val = (float(features[0]) + float(features[1])) / 2.0
        mar_val = float(features[2])
        metrics = [
            f"EAR: {ear_val:.3f}",
            f"MAR: {mar_val:.3f}",
            f"Head: Y={features[5]:.0f} P={features[6]:.0f} R={features[7]:.0f}",
            f"Eye Closed: {features[8]:.2f}s",
            f"Score: {features[15]:.2f}",
        ]
        for i, line in enumerate(metrics):
            cv2.putText(frame, line, (12, 102 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        # Live telemetry sparkline card (bottom-right)
        if len(self.telemetry_history) >= 2 and w >= 300 and h >= 220:
            card_w, card_h = 220, 100
            card_x, card_y = w - card_w - 10, h - card_h - 10

            hud = frame.copy()
            cv2.rectangle(hud, (card_x, card_y), (card_x + card_w, card_y + card_h), (20, 20, 20), -1)
            cv2.rectangle(hud, (card_x, card_y), (card_x + card_w, card_y + card_h), (90, 90, 90), 1)
            frame = cv2.addWeighted(hud, 0.72, frame, 0.28, 0)

            cv2.putText(
                frame,
                "EAR (Green) | MAR (Orange)",
                (card_x + 8, card_y + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (210, 210, 210),
                1,
            )

            px0, py0 = card_x + 8, card_y + 22
            pw, ph = card_w - 16, card_h - 30

            thr_y = int(py0 + ph - (min(0.45, self.feature_extractor.EAR_THRESHOLD) / 0.45) * ph)
            if py0 <= thr_y <= py0 + ph:
                cv2.line(frame, (px0, thr_y), (px0 + pw, thr_y), (0, 100, 255), 1)

            n_pts = len(self.telemetry_history)
            dx = pw / float(max(1, self.telemetry_history.maxlen - 1))
            ear_pts, mar_pts = [], []
            for idx, (e_v, m_v, _) in enumerate(self.telemetry_history):
                px = int(px0 + (pw - (n_pts - 1 - idx) * dx))
                ey = int(py0 + ph - (min(0.45, max(0.0, e_v)) / 0.45) * ph)
                my = int(py0 + ph - (min(0.90, max(0.0, m_v)) / 0.90) * ph)
                ear_pts.append((px, ey))
                mar_pts.append((px, my))

            for idx in range(len(ear_pts) - 1):
                cv2.line(frame, ear_pts[idx], ear_pts[idx + 1], (0, 255, 120), 2)
                cv2.line(frame, mar_pts[idx], mar_pts[idx + 1], (0, 160, 255), 1)

        # Calibration banner overlay
        if self.feature_extractor.is_calibrating:
            cal_start = self.feature_extractor.calibration_start_time or ts_sec
            elapsed = max(0.0, ts_sec - cal_start)
            dur = max(0.1, self.feature_extractor.calibration_duration)
            prog = min(1.0, elapsed / dur)
            rem = max(0.0, dur - elapsed)

            bw = min(w - 24, 420)
            bh = 82
            bx = (w - bw) // 2
            by = max(84, (h - bh) // 2 - 20)

            cal_ov = frame.copy()
            cv2.rectangle(cal_ov, (bx, by), (bx + bw, by + bh), (15, 15, 15), -1)
            cv2.rectangle(cal_ov, (bx, by), (bx + bw, by + bh), (0, 220, 255), 2)
            frame = cv2.addWeighted(cal_ov, 0.82, frame, 0.18, 0)

            cv2.putText(
                frame,
                f"CALIBRATING BASELINE ({rem:.1f}s)",
                (bx + 16, by + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 220, 255),
                2,
            )
            cv2.putText(
                frame,
                "Look naturally straight at the camera",
                (bx + 16, by + 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (220, 220, 220),
                1,
            )
            bar_x, bar_y = bx + 16, by + 60
            bar_w = bw - 32
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 10), (60, 60, 60), -1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * prog), bar_y + 10), (0, 220, 255), -1)

        # Flashing drowsy warning icon
        if state == self.STATE_DROWSY and int(time.time() * 2) % 2 == 0:
            radius = 24
            cx, cy = w - 42, 38
            cv2.circle(frame, (cx, cy), radius, self.COLOR_DROWSY, -1)
            cv2.putText(frame, "!", (cx - 7, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

        return frame

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    self.detector.close()
                except Exception:
                    pass
