from collections import deque
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
]

SUPPORTED_EXERCISES = [
    "squat",
    "pushup",
    "lunge",
    "bicep_curl",
    "shoulder_press",
    "yoga",
]

SUPPORTED_YOGA_POSES = [
    "plank",
    "warrior_2",
    "tree",
]


def calculate_angle(a, b, c) -> float:
    """Return interior angle in degrees at vertex b given points a, b, c as (x, y)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)

    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0

    cos_theta = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def to_xy(lm, w: int, h: int):
    return (float(lm.x * w), float(lm.y * h))


def vis(lm) -> float:
    val = getattr(lm, "visibility", None)
    return float(val) if val is not None else 1.0


def create_pose_landmarker(model_path: str = "models/pose_landmarker_lite.task"):
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


class FitnessRuleTrainer:
    def __init__(
        self,
        exercise: str = "squat",
        yoga_pose: str = "plank",
        debounce_frames: int = 3,
    ):
        if exercise not in SUPPORTED_EXERCISES:
            raise ValueError(f"Unsupported exercise '{exercise}'. Choose from {SUPPORTED_EXERCISES}")
        if yoga_pose not in SUPPORTED_YOGA_POSES:
            raise ValueError(f"Unsupported yoga pose '{yoga_pose}'. Choose from {SUPPORTED_YOGA_POSES}")

        self.exercise = exercise
        self.yoga_pose = yoga_pose
        self.debounce_frames = max(1, int(debounce_frames))

        self.angle_window = deque(maxlen=5)
        self.candidate_stage = None
        self.candidate_count = 0

        self.stage = "up"
        self.reps = 0
        self.good_reps = 0
        self.rep_faults = []

        self.hold_seconds = 0.0
        self._last_timestamp_sec = None
        self._last_timestamp_ms = -1

        self.feedback = "Position full body in frame"
        self.records = []

    def next_timestamp_ms(self, raw_ms: int) -> int:
        ts = max(int(raw_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ts
        return ts

    def _add_fault(self, msg: str):
        if msg not in self.rep_faults:
            self.rep_faults.append(msg)

    def _smooth(self, angle: float) -> float:
        self.angle_window.append(angle)
        return float(np.mean(self.angle_window))

    def _step_rep_state(self, target_stage: str, on_rep_done):
        if target_stage == self.candidate_stage:
            self.candidate_count += 1
        else:
            self.candidate_stage = target_stage
            self.candidate_count = 1

        if self.candidate_count < self.debounce_frames:
            return

        if target_stage == "down" and self.stage == "up":
            self.stage = "down"
        elif target_stage == "up" and self.stage == "down":
            self.stage = "up"
            self.reps += 1
            on_rep_done()
            self.rep_faults.clear()
        elif target_stage == "up" and self.stage == "up":
            self.rep_faults.clear()

    def _eval_squat(self, lm, w: int, h: int):
        use_left = vis(lm[25]) >= vis(lm[26])
        hip, knee, ankle = (lm[23], lm[25], lm[27]) if use_left else (lm[24], lm[26], lm[28])
        sh = lm[11] if use_left else lm[12]

        if min(vis(hip), vis(knee), vis(ankle)) < 0.5:
            return None, "Keep hip, knee, and ankle clearly visible"

        angle = self._smooth(calculate_angle(to_xy(hip, w, h), to_xy(knee, w, h), to_xy(ankle, w, h)))
        active_fault = None
        if vis(sh) >= 0.5:
            lean = calculate_angle(to_xy(sh, w, h), to_xy(hip, w, h), (hip.x * w, 0.0))
            if lean > 45:
                active_fault = "Chest leaning too far forward"
                self._add_fault(active_fault)

        def done():
            if not self.rep_faults:
                self.good_reps += 1
                self.feedback = f"Squat #{self.reps}: Clean rep!"
            else:
                self.feedback = f"Squat #{self.reps}: {self.rep_faults[0]}"

        if angle <= 95:
            self._step_rep_state("down", done)
            if self.stage == "down":
                self.feedback = active_fault or "Good depth - drive up"
        elif angle > 160:
            self._step_rep_state("up", done)
            if self.stage == "up" and not self.feedback.startswith("Squat #"):
                self.feedback = active_fault or "Standing - lower hips back & down"
        else:
            if self.stage == "up" and angle < 125:
                active_fault = "Shallow squat depth"
                self._add_fault(active_fault)
                self.feedback = active_fault
            elif active_fault:
                self.feedback = active_fault
            else:
                self.feedback = "In motion - keep posture steady"

        return angle, self.feedback

    def _eval_pushup(self, lm, w: int, h: int):
        use_left = vis(lm[13]) >= vis(lm[14])
        sh, el, wr = (lm[11], lm[13], lm[15]) if use_left else (lm[12], lm[14], lm[16])
        hip, ank = (lm[23], lm[27]) if use_left else (lm[24], lm[28])

        if min(vis(sh), vis(el), vis(wr)) < 0.5:
            return None, "Keep shoulder, elbow, and wrist clearly visible"

        angle = self._smooth(calculate_angle(to_xy(sh, w, h), to_xy(el, w, h), to_xy(wr, w, h)))
        active_fault = None
        if min(vis(hip), vis(ank)) >= 0.5:
            line_angle = calculate_angle(to_xy(sh, w, h), to_xy(hip, w, h), to_xy(ank, w, h))
            if line_angle < 155:
                active_fault = "Hips sagging - brace core"
                self._add_fault(active_fault)

        def done():
            if not self.rep_faults:
                self.good_reps += 1
                self.feedback = f"Push-up #{self.reps}: Strong rep!"
            else:
                self.feedback = f"Push-up #{self.reps}: {self.rep_faults[0]}"

        if angle <= 90:
            self._step_rep_state("down", done)
            if self.stage == "down":
                self.feedback = active_fault or "Bottom position - press up"
        elif angle > 160:
            self._step_rep_state("up", done)
            if self.stage == "up" and not self.feedback.startswith("Push-up #"):
                self.feedback = active_fault or "Plank ready - lower chest"
        else:
            self.feedback = active_fault or "Lower & press under control"

        return angle, self.feedback

    def _eval_lunge(self, lm, w: int, h: int):
        front_left = lm[25].y >= lm[26].y
        hip, knee, ankle = (lm[23], lm[25], lm[27]) if front_left else (lm[24], lm[26], lm[28])

        if min(vis(hip), vis(knee), vis(ankle)) < 0.5:
            return None, "Step back so front & back legs are visible"

        angle = self._smooth(calculate_angle(to_xy(hip, w, h), to_xy(knee, w, h), to_xy(ankle, w, h)))

        def done():
            if not self.rep_faults:
                self.good_reps += 1
                self.feedback = f"Lunge #{self.reps}: Balanced rep!"
            else:
                self.feedback = f"Lunge #{self.reps}: {self.rep_faults[0]}"

        if angle <= 100:
            self._step_rep_state("down", done)
            if self.stage == "down":
                self.feedback = "Good lunge depth - push back to start"
        elif angle > 160:
            self._step_rep_state("up", done)
            if self.stage == "up" and not self.feedback.startswith("Lunge #"):
                self.feedback = "Step into a lunge"
        else:
            self.feedback = "Keep front knee tracking steadily"

        return angle, self.feedback

    def _eval_bicep_curl(self, lm, w: int, h: int):
        use_left = vis(lm[13]) >= vis(lm[14])
        sh, el, wr = (lm[11], lm[13], lm[15]) if use_left else (lm[12], lm[14], lm[16])
        hip = lm[23] if use_left else lm[24]

        if min(vis(sh), vis(el), vis(wr)) < 0.5:
            return None, "Keep shoulder, elbow, and wrist visible"

        angle = self._smooth(calculate_angle(to_xy(sh, w, h), to_xy(el, w, h), to_xy(wr, w, h)))
        active_fault = None
        if vis(hip) >= 0.5:
            elbow_swing = calculate_angle(to_xy(hip, w, h), to_xy(sh, w, h), to_xy(el, w, h))
            if elbow_swing > 35:
                active_fault = "Keep elbow pinned to your side"
                self._add_fault(active_fault)

        def done():
            if not self.rep_faults:
                self.good_reps += 1
                self.feedback = f"Curl #{self.reps}: Controlled rep!"
            else:
                self.feedback = f"Curl #{self.reps}: {self.rep_faults[0]}"

        if angle <= 45:
            self._step_rep_state("down", done)
            if self.stage == "down":
                self.feedback = active_fault or "Peak curl - lower slowly"
        elif angle > 155:
            self._step_rep_state("up", done)
            if self.stage == "up" and not self.feedback.startswith("Curl #"):
                self.feedback = active_fault or "Arm extended - curl upward"
        else:
            self.feedback = active_fault or "Curl smoothly without swinging"

        return angle, self.feedback

    def _eval_shoulder_press(self, lm, w: int, h: int):
        use_left = vis(lm[13]) >= vis(lm[14])
        sh, el, wr = (lm[11], lm[13], lm[15]) if use_left else (lm[12], lm[14], lm[16])
        hip, ank = (lm[23], lm[27]) if use_left else (lm[24], lm[28])

        if min(vis(sh), vis(el), vis(wr)) < 0.5:
            return None, "Keep shoulder, elbow, and wrist visible"

        angle = self._smooth(calculate_angle(to_xy(sh, w, h), to_xy(el, w, h), to_xy(wr, w, h)))
        active_fault = None
        if min(vis(hip), vis(ank)) >= 0.5:
            trunk_angle = calculate_angle(to_xy(sh, w, h), to_xy(hip, w, h), to_xy(ank, w, h))
            if trunk_angle < 160:
                active_fault = "Avoid leaning back - brace core"
                self._add_fault(active_fault)

        def done():
            if not self.rep_faults:
                self.good_reps += 1
                self.feedback = f"Press #{self.reps}: Clean lockout!"
            else:
                self.feedback = f"Press #{self.reps}: {self.rep_faults[0]}"

        if angle <= 95:
            self._step_rep_state("down", done)
            if self.stage == "down":
                self.feedback = active_fault or "Rack set - press overhead"
        elif angle > 160:
            self._step_rep_state("up", done)
            if self.stage == "up" and not self.feedback.startswith("Press #"):
                self.feedback = active_fault or "Overhead - lower to shoulders"
        else:
            self.feedback = active_fault or "Press overhead with core braced"

        return angle, self.feedback

    def _eval_yoga(self, lm, w: int, h: int, dt: float):
        self.stage = "hold"
        if self.yoga_pose == "plank":
            sh, hip, ank = (lm[11], lm[23], lm[27]) if vis(lm[11]) >= vis(lm[12]) else (lm[12], lm[24], lm[28])
            if min(vis(sh), vis(hip), vis(ank)) < 0.5:
                return None, "Show full body from shoulders to ankles for Plank"
            angle = self._smooth(calculate_angle(to_xy(sh, w, h), to_xy(hip, w, h), to_xy(ank, w, h)))
            if angle >= 160:
                self.hold_seconds += dt
                self.feedback = f"Plank aligned ({self.hold_seconds:.1f}s)"
            else:
                self.feedback = "Align shoulders, hips, and heels in a straight line"
            return angle, self.feedback

        if self.yoga_pose == "warrior_2":
            front_left = lm[25].y >= lm[26].y
            hip, knee, ank = (lm[23], lm[25], lm[27]) if front_left else (lm[24], lm[26], lm[28])
            if min(vis(hip), vis(knee), vis(ank)) < 0.5:
                return None, "Show front hip, knee, and ankle for Warrior II"
            angle = self._smooth(calculate_angle(to_xy(hip, w, h), to_xy(knee, w, h), to_xy(ank, w, h)))
            if 85 <= angle <= 115:
                self.hold_seconds += dt
                self.feedback = f"Warrior II steady ({self.hold_seconds:.1f}s)"
            else:
                self.feedback = "Bend front knee near 90-100 deg over ankle"
            return angle, self.feedback

        use_left_standing = vis(lm[25]) >= vis(lm[26])
        hip, knee, ank = (lm[23], lm[25], lm[27]) if use_left_standing else (lm[24], lm[26], lm[28])
        if min(vis(hip), vis(knee), vis(ank)) < 0.5:
            return None, "Show standing leg hip, knee, and ankle for Tree Pose"
        angle = self._smooth(calculate_angle(to_xy(hip, w, h), to_xy(knee, w, h), to_xy(ank, w, h)))
        if angle >= 165:
            self.hold_seconds += dt
            self.feedback = f"Tree Pose balanced ({self.hold_seconds:.1f}s)"
        else:
            self.feedback = "Stand tall on supporting leg and keep balance steady"
        return angle, self.feedback

    def process_frame(self, lm, w: int, h: int, timestamp_sec: float):
        dt = (
            0.0
            if self._last_timestamp_sec is None
            else max(0.0, min(1.0, float(timestamp_sec) - float(self._last_timestamp_sec)))
        )
        self._last_timestamp_sec = float(timestamp_sec)

        if self.exercise == "squat":
            angle, cue = self._eval_squat(lm, w, h)
        elif self.exercise == "pushup":
            angle, cue = self._eval_pushup(lm, w, h)
        elif self.exercise == "lunge":
            angle, cue = self._eval_lunge(lm, w, h)
        elif self.exercise == "bicep_curl":
            angle, cue = self._eval_bicep_curl(lm, w, h)
        elif self.exercise == "shoulder_press":
            angle, cue = self._eval_shoulder_press(lm, w, h)
        else:
            angle, cue = self._eval_yoga(lm, w, h, dt)

        self.records.append(
            {
                "time_sec": round(float(timestamp_sec), 2),
                "exercise": self.exercise,
                "yoga_pose": self.yoga_pose if self.exercise == "yoga" else None,
                "stage": self.stage,
                "angle_deg": round(float(angle), 1) if angle is not None else np.nan,
                "reps": self.reps,
                "good_reps": self.good_reps,
                "hold_seconds": round(float(self.hold_seconds), 2),
                "feedback": cue,
            }
        )
        return angle, cue

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)


def draw_pose_overlay(frame, landmarks, angle, trainer: FitnessRuleTrainer):
    h, w, _ = frame.shape
    if landmarks:
        for i, j in POSE_CONNECTIONS:
            if vis(landmarks[i]) > 0.5 and vis(landmarks[j]) > 0.5:
                p1 = (int(landmarks[i].x * w), int(landmarks[i].y * h))
                p2 = (int(landmarks[j].x * w), int(landmarks[j].y * h))
                cv2.line(frame, p1, p2, (0, 220, 0), 2)
        for lm in landmarks:
            if vis(lm) > 0.5:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 0, 255), -1)

    cv2.rectangle(frame, (10, 10), (480, 115), (20, 20, 20), -1)
    metric_line = (
        f"Hold: {trainer.hold_seconds:.1f}s ({trainer.yoga_pose})"
        if trainer.exercise == "yoga"
        else f"Reps: {trainer.reps} | Clean: {trainer.good_reps} | Stage: {trainer.stage}"
    )
    angle_str = f"{angle:.0f} deg" if angle is not None else "--"
    cv2.putText(
        frame,
        f"{trainer.exercise.upper()} | Angle: {angle_str}",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        metric_line,
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        trainer.feedback[:50],
        (20, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 220, 100),
        2,
    )
    return frame
