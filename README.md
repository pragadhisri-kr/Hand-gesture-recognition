# Hand Gesture Recognition

Real-time hand gesture recognition with MediaPipe and a custom-trained
Random Forest classifier. Gestures control system volume, media playback
and presentation slides.

![demo](demo/demo.gif)

## Features
- Hand landmark detection (21 points) with MediaPipe
- Rule-based finger counter
- Record your own gestures and train a classifier on them
- Gesture-to-action control with smoothing and cooldowns

## Gestures
| Gesture | Action |
|---|---|
| Thumbs up | Volume up |
| Fist | Volume down |
| Open palm | Play / pause |
| Peace | Next slide |
| Point | Previous slide |

## How it works
1. MediaPipe extracts 21 hand landmarks per frame.
2. Landmarks are normalized (relative to the wrist, scaled by hand size).
3. A Random Forest predicts the gesture from the 42 numbers.
4. The last 8 predictions are voted on to avoid flicker, then the action fires.

## Results
- Samples per gesture: ___
- Test accuracy: ___
- (paste the confusion matrix here)

## Setup
pip install -r requirements.txt

## Usage
python collect_data.py      # record gestures (keys 0-4, q to quit)
python train_model.py       # train and save the model
python gesture_control.py   # run live (c toggles control, q quits)

## Limitations
- Works best with good lighting and one hand
- Trained on one person's data, so accuracy may drop for others

## Future work
- Two-hand gestures, dynamic gestures (swipes), more users in the dataset

## Acknowledgements
- [MediaPipe](https://github.com/google-ai-edge/mediapipe)
- Inspired by [kinivi/hand-gesture-recognition-mediapipe](https://github.com/kinivi/hand-gesture-recognition-mediapipe)
