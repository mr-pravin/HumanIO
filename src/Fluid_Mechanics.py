#!/usr/bin/env python3
"""
Enhanced Fluid Mechanics - Hand & Eye Gesture Control System
Improved accuracy, stability, and error handling
"""

import cv2
import mediapipe as mp
import numpy as np
import serial
import time
from collections import deque, Counter
from dataclasses import dataclass
from typing import List, Tuple, Optional
import logging

# -------------------------
# LOGGING SETUP
# -------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# -------------------------
# CONFIGURATION
# -------------------------
@dataclass
class Config:
    """Centralized configuration"""
    # Serial settings
    COM_PORT: str = "COM9"
    BAUDRATE: int = 115200
    SERIAL_TIMEOUT: float = 1.0
    SERIAL_RETRY_DELAY: float = 2.0

    # Camera settings
    CAM_INDEX: int = 0
    FRAME_WIDTH: int = 1280
    FRAME_HEIGHT: int = 720

    # Hand detection settings
    MAX_NUM_HANDS: int = 2
    MIN_DETECTION_CONFIDENCE: float = 0.7
    MIN_TRACKING_CONFIDENCE: float = 0.65

    # Stability & smoothing
    STABILITY_WINDOW: int = 10
    REQUIRED_STABLE_FRAMES: int = 6
    CONFIDENCE_THRESHOLD: float = 0.75

    # Timing
    NO_HAND_TIMEOUT: float = 2.0
    BLINK_MIN_FRAMES: int = 3
    BLINK_MAX_FRAMES: int = 15
    FPS_UPDATE_INTERVAL: float = 0.5

    # Eye detection
    EYE_THRESHOLD: float = 0.021
    EYE_THRESHOLD_CALIBRATION_FRAMES: int = 30

    # LED configuration
    LED_COUNT: int = 5

    # Visual settings
    DRAW_LANDMARKS: bool = True
    DRAW_CONNECTIONS: bool = True
    CIRCLE_RADIUS: int = 6

    # Colors (BGR format)
    COLOR_SKY: Tuple[int, int, int] = (255, 200, 0)
    COLOR_WHITE: Tuple[int, int, int] = (255, 255, 255)
    COLOR_RED: Tuple[int, int, int] = (0, 0, 255)
    COLOR_GREEN: Tuple[int, int, int] = (0, 255, 0)
    COLOR_YELLOW: Tuple[int, int, int] = (0, 255, 255)
    COLOR_BLUE: Tuple[int, int, int] = (255, 100, 0)


config = Config()

# -------------------------
# MEDIAPIPE SETUP
# -------------------------
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Hand landmark indices
FINGER_TIPS = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
FINGER_PIPS = [2, 6, 10, 14, 18]  # PIP joints for comparison
FINGER_MCPS = [1, 5, 9, 13, 17]  # MCP joints for additional context

# Finger to LED mapping
RIGHT_FINGER_TO_LED = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
LEFT_FINGER_TO_LED = {0: 4, 1: 3, 2: 2, 3: 1, 4: 0}


# -------------------------
# SERIAL MANAGER
# -------------------------
class SerialManager:
    """Robust serial communication manager with auto-reconnection"""

    def __init__(self, port: str, baudrate: int):
        self.port = port
        self.baudrate = baudrate
        self.serial_conn: Optional[serial.Serial] = None
        self.last_mask_sent = [0] * config.LED_COUNT
        self.reconnect()

    def reconnect(self) -> bool:
        """Attempt to establish serial connection"""
        while True:
            try:
                if self.serial_conn and self.serial_conn.is_open:
                    self.serial_conn.close()

                self.serial_conn = serial.Serial(
                    self.port,
                    self.baudrate,
                    timeout=config.SERIAL_TIMEOUT
                )
                time.sleep(2.0)  # Arduino reset delay
                logger.info(f"Serial connected: {self.port} @ {self.baudrate}")
                return True

            except serial.SerialException as e:
                logger.warning(f"Serial connection failed: {e}. Retrying in {config.SERIAL_RETRY_DELAY}s...")
                time.sleep(config.SERIAL_RETRY_DELAY)
            except Exception as e:
                logger.error(f"Unexpected error during serial connection: {e}")
                time.sleep(config.SERIAL_RETRY_DELAY)

    def send_mask(self, mask: List[int]) -> bool:
        """Send LED mask to Arduino with error handling"""
        if not self.is_connected():
            logger.warning("Serial not connected. Attempting reconnection...")
            self.reconnect()
            return False

        try:
            # Format: M:10101\n
            mask_str = "M:" + "".join("1" if v else "0" for v in mask) + "\n"
            self.serial_conn.write(mask_str.encode('ascii'))
            self.serial_conn.flush()
            self.last_mask_sent = mask.copy()
            return True

        except serial.SerialTimeoutException:
            logger.error("Serial write timeout")
            return False
        except serial.SerialException as e:
            logger.error(f"Serial write error: {e}")
            self.reconnect()
            return False
        except Exception as e:
            logger.error(f"Unexpected error during send: {e}")
            return False

    def is_connected(self) -> bool:
        """Check if serial connection is active"""
        return self.serial_conn is not None and self.serial_conn.is_open

    def close(self):
        """Safely close serial connection"""
        if self.serial_conn and self.serial_conn.is_open:
            try:
                # Turn off all LEDs before closing
                self.send_mask([0] * config.LED_COUNT)
                time.sleep(0.1)
                self.serial_conn.close()
                logger.info("Serial connection closed")
            except Exception as e:
                logger.error(f"Error closing serial: {e}")


# -------------------------
# FINGER DETECTION
# -------------------------
class FingerDetector:
    """Enhanced finger state detection with improved accuracy"""

    @staticmethod
    def is_thumb_up(landmarks, handedness: str) -> bool:
        """Improved thumb detection using multiple joints"""
        try:
            tip = landmarks.landmark[4]
            ip = landmarks.landmark[3]
            mcp = landmarks.landmark[2]
            wrist = landmarks.landmark[0]

            # Thumb must be extended from wrist
            thumb_extended = abs(tip.y - wrist.y) > 0.05

            # Horizontal comparison based on handedness
            if handedness == 'Right':
                horizontal_check = tip.x < ip.x and ip.x < mcp.x
            else:  # Left hand
                horizontal_check = tip.x > ip.x and ip.x > mcp.x

            return thumb_extended and horizontal_check

        except (AttributeError, IndexError):
            return False

    @staticmethod
    def is_finger_up(landmarks, finger_idx: int) -> bool:
        """Improved finger detection with angle consideration"""
        try:
            tip_idx = FINGER_TIPS[finger_idx]
            pip_idx = FINGER_PIPS[finger_idx]
            mcp_idx = FINGER_MCPS[finger_idx]

            tip = landmarks.landmark[tip_idx]
            pip = landmarks.landmark[pip_idx]
            mcp = landmarks.landmark[mcp_idx]

            # Primary check: tip above pip
            vertical_check = tip.y < pip.y

            # Secondary check: pip above or level with mcp (finger not bent back)
            extension_check = pip.y <= mcp.y + 0.02

            # Additional: tip significantly above mcp
            full_extension = tip.y < mcp.y - 0.03

            return vertical_check and extension_check and full_extension

        except (AttributeError, IndexError):
            return False

    @classmethod
    def get_finger_states(cls, landmarks, handedness: str) -> List[int]:
        """Get all five finger states with improved logic"""
        states = [0] * 5

        # Thumb (special case)
        states[0] = 1 if cls.is_thumb_up(landmarks, handedness) else 0

        # Other fingers
        for i in range(1, 5):
            states[i] = 1 if cls.is_finger_up(landmarks, i) else 0

        return states


# -------------------------
# EYE BLINK DETECTION
# -------------------------
class BlinkDetector:
    """Enhanced eye blink detection with calibration"""

    def __init__(self):
        self.threshold = config.EYE_THRESHOLD
        self.calibration_samples = deque(maxlen=config.EYE_THRESHOLD_CALIBRATION_FRAMES)
        self.is_calibrated = False
        self.closed_frames = 0
        self.last_blink_time = 0
        self.blink_cooldown = 0.3  # seconds

    def calculate_eye_aspect_ratio(self, face_landmarks) -> float:
        """Calculate Eye Aspect Ratio (EAR)"""
        try:
            # Left eye landmarks
            l_up = face_landmarks.landmark[159].y
            l_down = face_landmarks.landmark[145].y
            l_left = face_landmarks.landmark[33].x
            l_right = face_landmarks.landmark[133].x

            # Right eye landmarks
            r_up = face_landmarks.landmark[386].y
            r_down = face_landmarks.landmark[374].y
            r_left = face_landmarks.landmark[362].x
            r_right = face_landmarks.landmark[263].x

            # Calculate vertical distances
            l_vertical = abs(l_up - l_down)
            r_vertical = abs(r_up - r_down)

            # Calculate horizontal distances
            l_horizontal = abs(l_left - l_right)
            r_horizontal = abs(r_left - r_right)

            # EAR formula: (vertical / horizontal) averaged for both eyes
            l_ear = l_vertical / (l_horizontal + 1e-6)
            r_ear = r_vertical / (r_horizontal + 1e-6)

            return (l_ear + r_ear) / 2.0

        except (AttributeError, IndexError, ZeroDivisionError):
            return 1.0  # Return "open" value on error

    def calibrate(self, face_landmarks):
        """Auto-calibrate threshold based on user's normal eye openness"""
        ear = self.calculate_eye_aspect_ratio(face_landmarks)
        self.calibration_samples.append(ear)

        if len(self.calibration_samples) >= config.EYE_THRESHOLD_CALIBRATION_FRAMES:
            avg_ear = np.mean(self.calibration_samples)
            self.threshold = avg_ear * 0.6  # 60% of normal openness
            self.is_calibrated = True
            logger.info(f"Eye blink calibrated: threshold = {self.threshold:.4f}")

    def detect_blink(self, face_landmarks) -> bool:
        """Detect if a blink occurred"""
        if not self.is_calibrated:
            self.calibrate(face_landmarks)
            return False

        ear = self.calculate_eye_aspect_ratio(face_landmarks)
        current_time = time.time()

        # Check if eyes are closed
        if ear < self.threshold:
            self.closed_frames += 1
        else:
            # Eyes opened - check if this was a blink
            if (config.BLINK_MIN_FRAMES <= self.closed_frames <= config.BLINK_MAX_FRAMES and
                    current_time - self.last_blink_time > self.blink_cooldown):
                self.closed_frames = 0
                self.last_blink_time = current_time
                return True
            self.closed_frames = 0

        return False


# -------------------------
# STABILITY FILTER
# -------------------------
class StabilityFilter:
    """Advanced stability filtering with confidence weighting"""

    def __init__(self, window_size: int = config.STABILITY_WINDOW):
        self.buffer = deque(maxlen=window_size)
        self.confidence_buffer = deque(maxlen=window_size)

    def add_sample(self, mask: List[int], confidence: float = 1.0):
        """Add a new mask sample with confidence weight"""
        self.buffer.append(tuple(mask))
        self.confidence_buffer.append(confidence)

    def get_stable_mask(self) -> Tuple[List[int], bool]:
        """Get stabilized mask using weighted majority voting"""
        if len(self.buffer) < config.REQUIRED_STABLE_FRAMES:
            return [0] * config.LED_COUNT, False

        # Weighted majority voting for each LED
        stable_mask = []
        for led_idx in range(config.LED_COUNT):
            votes = []
            weights = []

            for mask, conf in zip(self.buffer, self.confidence_buffer):
                votes.append(mask[led_idx])
                weights.append(conf)

            # Weighted average
            weighted_sum = sum(v * w for v, w in zip(votes, weights))
            weight_total = sum(weights)

            avg = weighted_sum / weight_total if weight_total > 0 else 0
            stable_mask.append(1 if avg > 0.5 else 0)

        # Check stability - last N frames should agree
        is_stable = self._check_stability()

        return stable_mask, is_stable

    def _check_stability(self) -> bool:
        """Check if recent frames are stable"""
        if len(self.buffer) < config.REQUIRED_STABLE_FRAMES:
            return False

        recent = list(self.buffer)[-config.REQUIRED_STABLE_FRAMES:]
        return all(mask == recent[0] for mask in recent)

    def clear(self):
        """Clear the buffer"""
        self.buffer.clear()
        self.confidence_buffer.clear()


# -------------------------
# MAIN APPLICATION
# -------------------------
class FluidMechanicsApp:
    """Main application orchestrator"""

    def __init__(self):
        self.serial_mgr = SerialManager(config.COM_PORT, config.BAUDRATE)
        self.finger_detector = FingerDetector()
        self.blink_detector = BlinkDetector()
        self.stability_filter = StabilityFilter()

        # Initialize MediaPipe
        self.hands = mp_hands.Hands(
            max_num_hands=config.MAX_NUM_HANDS,
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE
        )
        self.face_mesh = mp_face.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # State tracking
        self.last_hand_time = time.time()
        self.last_sent_mask = [0] * config.LED_COUNT
        self.blink_sequence_index = 0

        # FPS tracking
        self.fps = 0
        self.fps_counter = 0
        self.fps_start_time = time.time()

        # Initialize camera
        self.cap = self._init_camera()

    def _init_camera(self) -> cv2.VideoCapture:
        """Initialize camera with optimal settings"""
        cap = cv2.VideoCapture(config.CAM_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency

        if not cap.isOpened():
            logger.error("Failed to open camera")
            raise RuntimeError("Camera not available")

        logger.info(f"Camera initialized: {config.CAM_INDEX}")
        return cap

    def process_hands(self, frame, rgb_frame) -> Tuple[List[int], bool, float]:
        """Process hand detection and return mask"""
        mask = [0] * config.LED_COUNT
        hand_detected = False
        avg_confidence = 0.0

        results = self.hands.process(rgb_frame)

        if results.multi_hand_landmarks and results.multi_handedness:
            hand_detected = True
            self.last_hand_time = time.time()

            confidences = []

            for hand_landmarks, handedness_info in zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness
            ):
                # Get handedness and confidence
                handedness = handedness_info.classification[0].label
                confidence = handedness_info.classification[0].score
                confidences.append(confidence)

                # Detect finger states
                finger_states = self.finger_detector.get_finger_states(
                    hand_landmarks, handedness
                )

                # Map to LEDs
                mapping = (LEFT_FINGER_TO_LED if handedness == 'Left'
                           else RIGHT_FINGER_TO_LED)

                for finger_idx, is_up in enumerate(finger_states):
                    if is_up:
                        led_idx = mapping[finger_idx]
                        mask[led_idx] = 1

                # Draw landmarks
                if config.DRAW_LANDMARKS:
                    if config.DRAW_CONNECTIONS:
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style()
                        )

                    # Draw fingertips
                    h, w = frame.shape[:2]
                    for tip_idx in FINGER_TIPS:
                        landmark = hand_landmarks.landmark[tip_idx]
                        cx, cy = int(landmark.x * w), int(landmark.y * h)
                        cv2.circle(frame, (cx, cy), config.CIRCLE_RADIUS,
                                   config.COLOR_SKY, -1)
                        cv2.circle(frame, (cx, cy), config.CIRCLE_RADIUS + 2,
                                   config.COLOR_WHITE, 1)

            avg_confidence = np.mean(confidences) if confidences else 0.0

        return mask, hand_detected, avg_confidence

    def process_eyes(self, frame) -> Optional[int]:
        """Process eye blink detection, returns LED index to toggle or None"""
        results = self.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]

            if self.blink_detector.detect_blink(face_landmarks):
                led_idx = self.blink_sequence_index % config.LED_COUNT
                self.blink_sequence_index += 1
                logger.info(f"Blink detected - toggling LED {led_idx + 1}")
                return led_idx

        return None

    def update_fps(self):
        """Update FPS calculation"""
        self.fps_counter += 1
        elapsed = time.time() - self.fps_start_time

        if elapsed >= config.FPS_UPDATE_INTERVAL:
            self.fps = int(self.fps_counter / elapsed)
            self.fps_counter = 0
            self.fps_start_time = time.time()

    def draw_ui(self, frame):
        """Draw UI overlay"""
        h, w = frame.shape[:2]

        # Semi-transparent overlay for stats
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 5), (250, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # FPS
        cv2.putText(frame, f"FPS: {self.fps}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_GREEN, 2)

        # Mode indicator
        time_since_hand = time.time() - self.last_hand_time
        mode = "HAND" if time_since_hand < config.NO_HAND_TIMEOUT else "EYE"
        mode_color = config.COLOR_GREEN if mode == "HAND" else config.COLOR_YELLOW
        cv2.putText(frame, f"Mode: {mode}", (15, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 2)

        # LED status
        led_str = "".join("1" if x else "0" for x in self.last_sent_mask)
        cv2.putText(frame, f"LEDs: {led_str}", (15, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_WHITE, 2)

        # Eye calibration status
        if not self.blink_detector.is_calibrated:
            cv2.putText(frame, "Calibrating eyes...", (15, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.COLOR_YELLOW, 1)

        # Status indicator circle
        any_led_on = any(self.last_sent_mask)
        indicator_color = config.COLOR_GREEN if any_led_on else config.COLOR_RED
        cv2.circle(frame, (w - 40, 40), 20, indicator_color, -1)
        cv2.circle(frame, (w - 40, 40), 22, config.COLOR_WHITE, 2)

        # LED visualization
        led_colors = [
            config.COLOR_RED, config.COLOR_GREEN, config.COLOR_YELLOW,
            config.COLOR_GREEN, config.COLOR_BLUE
        ]
        for i, (state, color) in enumerate(zip(self.last_sent_mask, led_colors)):
            x = w - 200 + i * 40
            y = h - 40
            if state:
                cv2.circle(frame, (x, y), 15, color, -1)
                cv2.circle(frame, (x, y), 17, config.COLOR_WHITE, 2)
            else:
                cv2.circle(frame, (x, y), 15, (50, 50, 50), -1)
                cv2.circle(frame, (x, y), 17, (100, 100, 100), 1)

        # Instructions
        cv2.putText(frame, "Press 'X' to exit | 'R' to reset | 'C' to recalibrate eyes",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.COLOR_WHITE, 1)

    def run(self):
        """Main application loop"""
        logger.info("Starting Fluid Mechanics application")
        logger.info("Show your hands to control LEDs, blink to toggle in eye mode")

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    logger.error("Failed to read frame")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Process hands
                mask, hand_detected, confidence = self.process_hands(frame, rgb_frame)

                # Add to stability filter
                self.stability_filter.add_sample(mask, confidence)

                # Check if we should use eye mode
                time_since_hand = time.time() - self.last_hand_time
                if not hand_detected and time_since_hand >= config.NO_HAND_TIMEOUT:
                    # Eye blink mode
                    toggle_led = self.process_eyes(frame)
                    if toggle_led is not None:
                        # Toggle the LED
                        mask = self.last_sent_mask.copy()
                        mask[toggle_led] = 1 - mask[toggle_led]
                        self.stability_filter.add_sample(mask, 1.0)

                # Get stable mask
                stable_mask, is_stable = self.stability_filter.get_stable_mask()

                # Send if stable and changed
                if is_stable and stable_mask != self.last_sent_mask:
                    if self.serial_mgr.send_mask(stable_mask):
                        self.last_sent_mask = stable_mask
                        logger.info(f"Mask updated: {''.join(str(x) for x in stable_mask)}")

                # Update UI
                self.update_fps()
                self.draw_ui(frame)

                # Display
                cv2.imshow("Fluid Mechanics - Enhanced Edition", frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('x') or key == ord('X') or key == 27:  # X or ESC
                    logger.info("Exit requested")
                    break
                elif key == ord('r') or key == ord('R'):
                    logger.info("Reset requested")
                    self.stability_filter.clear()
                    self.serial_mgr.send_mask([0] * config.LED_COUNT)
                    self.last_sent_mask = [0] * config.LED_COUNT
                elif key == ord('c') or key == ord('C'):
                    logger.info("Recalibrating eyes...")
                    self.blink_detector.is_calibrated = False
                    self.blink_detector.calibration_samples.clear()

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Unexpected error: {e}", exc_info=True)
        finally:
            self.cleanup()

    def cleanup(self):
        """Cleanup resources"""
        logger.info("Cleaning up...")

        if self.cap:
            self.cap.release()

        cv2.destroyAllWindows()

        self.serial_mgr.close()

        logger.info("Shutdown complete")


# -------------------------
# ENTRY POINT
# -------------------------
def main():
    """Application entry point"""
    try:
        app = FluidMechanicsApp()
        app.run()
    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    exit(main())