import time
from collections import Counter, deque

import cv2
import joblib
import mediapipe as mp
import pyautogui
from utils import GESTURES, preprocess_landmarks

model = joblib.load("model/gesture_model.pkl")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

# gesture -> (action name, key to press, cooldown in seconds)
ACTIONS = {
    "thumbs_up": ("Volume Up", "volumeup", 0.3),
    "fist": ("Volume Down", "volumedown", 0.3),
    "open_palm": ("Play / Pause", "playpause", 1.5),
    "peace": ("Next Slide", "right", 1.0),
    "point": ("Previous Slide", "left", 1.0),
}

history = deque(maxlen=8)   # smooths flickering predictions
last_action_time = {}
control_on = True           # press 'c' to toggle
prev_time = time.time()

cap = cv2.VideoCapture(0)
print("Keys: c = toggle control ON/OFF, q = quit")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    gesture, action_text = "No hand", ""

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        features = preprocess_landmarks(hand).reshape(1, -1)
        proba = model.predict_proba(features)[0]
        best = proba.argmax()

        # accept only confident predictions
        history.append(GESTURES[best] if proba[best] > 0.8 else "unknown")
        gesture = Counter(history).most_common(1)[0][0]

        if control_on and gesture in ACTIONS:
            name, press, cooldown = ACTIONS[gesture]
            now = time.time()
            if now - last_action_time.get(gesture, 0) > cooldown:
                pyautogui.press(press)
                last_action_time[gesture] = now
            action_text = name
    else:
        history.clear()

    now = time.time()
    fps = 1 / max(now - prev_time, 1e-6)
    prev_time = now

    cv2.putText(frame, f"Gesture: {gesture}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Action: {action_text}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    cv2.putText(frame, f"Control: {'ON' if control_on else 'OFF'}   FPS: {int(fps)}",
                (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Gesture Control", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        control_on = not control_on

cap.release()
cv2.destroyAllWindows()
