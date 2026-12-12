

# Pose Fitness Trainer

A Streamlit app that uses MediaPipe Pose Landmarker to count exercise reps, time yoga holds and give form feedback from a video or webcam.

## Features
- Exercises: squat, push-up, lunge, bicep curl, shoulder press
- Yoga holds: plank, Warrior II, tree
- Skeleton overlay with joint angle and live feedback
- Clean rep counting
- Angle chart and downloadable CSV workout log

## How it works
MediaPipe finds body landmarks in each frame. Rule-based logic calculates joint angles, smooths them and uses thresholds to detect rep stages, holds and form faults.

## Project structure
```
app.py              Streamlit interface
trainer_engine.py   Exercise rules and drawing
requirements.txt    Python packages
packages.txt        System packages for Streamlit Community Cloud
```

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
The pose model downloads automatically on first use.

## Tips
- Keep your whole body in the frame, with good lighting.
- A side view suits squats and push-ups best.
- One person at a time is tracked.

## Limitations
- Webcam mode works only when the app runs on your own computer.
- Feedback comes from simple angle rules and is not medical or professional coaching advice.

## Tools
Python, Streamlit, MediaPipe, OpenCV, NumPy, pandas
