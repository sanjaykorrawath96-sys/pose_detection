"""Pose fitness trainer - Streamlit app built from pose_detection.ipynb.

Run:  streamlit run app.py
"""
import os
import tempfile
import time
import urllib.request

import cv2
import mediapipe as mp
import streamlit as st

from trainer_engine import (
    SUPPORTED_EXERCISES,
    SUPPORTED_YOGA_POSES,
    FitnessRuleTrainer,
    create_pose_landmarker,
    draw_pose_overlay,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker_lite.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MAX_WIDTH = 960


def pretty(name):
    return name.replace("_", " ").capitalize()


@st.cache_resource(show_spinner="Downloading pose model...")
def ensure_model():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 1_000_000:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def run_session(cap, trainer, live, stride, seconds, screen, progress):
    """Read frames, detect the pose, apply the exercise rules and show the result."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not live else 0
    start = time.time()
    frame_idx = 0

    with create_pose_landmarker(ensure_model()) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            if live:
                t_sec = time.time() - start
                if t_sec > seconds:
                    break
                frame = cv2.flip(frame, 1)  # mirror view
                progress.progress(min(t_sec / seconds, 1.0))
            else:
                if total > 0:
                    progress.progress(min(frame_idx / total, 1.0))
                if frame_idx % stride != 0:
                    continue
                t_sec = frame_idx / fps

            h, w = frame.shape[:2]
            if w > MAX_WIDTH:
                frame = cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)))
                h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(
                image, trainer.next_timestamp_ms(int(t_sec * 1000)))

            landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
            angle = None
            if landmarks is not None:
                angle, _ = trainer.process_frame(landmarks, w, h, t_sec)

            screen.image(draw_pose_overlay(frame, landmarks, angle, trainer), channels="BGR")


st.set_page_config(page_title="Pose Fitness Trainer", page_icon="🏋️", layout="wide")
st.title("Pose Fitness Trainer")
st.write("Counts reps, times yoga holds and gives form feedback from a video or webcam.")

with st.sidebar:
    exercise = st.selectbox("Exercise", SUPPORTED_EXERCISES, format_func=pretty)
    yoga_pose = "plank"
    if exercise == "yoga":
        yoga_pose = st.selectbox("Yoga pose", SUPPORTED_YOGA_POSES, format_func=pretty)
    source = st.radio("Source", ["Upload video", "Webcam"])
    if source == "Upload video":
        stride = st.slider("Process every Nth frame (higher is faster)", 1, 6, 2)
        seconds = 0
    else:
        stride = 1
        seconds = st.slider("Session length (seconds)", 10, 180, 30, 10)
        st.caption("Webcam mode works only when the app runs on your own computer.")

live = source == "Webcam"
video = None
if not live:
    video = st.file_uploader("Upload a workout video", type=["mp4", "mov", "avi", "mkv"])

start_col, stop_col = st.columns([1, 5])
start_clicked = start_col.button("Start", type="primary", disabled=not live and video is None)
stop_col.button("Stop")  # any click reruns the script, which ends the current session

if start_clicked:
    trainer = FitnessRuleTrainer(exercise=exercise, yoga_pose=yoga_pose, debounce_frames=3)
    st.session_state["trainer"] = trainer  # keeps results if the session is stopped
    temp_path = None
    if live:
        cap = cv2.VideoCapture(0)
    else:
        suffix = os.path.splitext(video.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video.getvalue())
            temp_path = tmp.name
        cap = cv2.VideoCapture(temp_path)

    try:
        if not cap.isOpened():
            st.error("Could not open the webcam. Close other apps that use it and try again."
                     if live else "Could not open this video. Try an MP4 file.")
        else:
            run_session(cap, trainer, live, stride, seconds, st.empty(), st.progress(0.0))
    finally:
        cap.release()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

trainer = st.session_state.get("trainer")
if trainer is not None:
    df = trainer.to_dataframe()
    st.subheader(f"{pretty(trainer.exercise)} results")
    if df.empty:
        st.info("No pose was recorded. Keep your whole body in the frame.")
    else:
        if trainer.exercise == "yoga":
            st.metric(f"{pretty(trainer.yoga_pose)} hold", f"{trainer.hold_seconds:.1f} s")
        else:
            a, b = st.columns(2)
            a.metric("Reps", trainer.reps)
            b.metric("Clean reps", trainer.good_reps)
        st.line_chart(df, x="time_sec", y="angle_deg")
        st.dataframe(df, hide_index=True)
        st.download_button("Download workout log", df.to_csv(index=False),
                           "workout_log.csv", "text/csv")
