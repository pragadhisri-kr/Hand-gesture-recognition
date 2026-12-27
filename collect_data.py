import csv
import os

import cv2
import mediapipe as mp
from utils import GESTURES, preprocess_landmarks

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

os.makedirs("data", exist_ok=True)
CSV_PATH = "data/gestures.csv"

counts = [0] * len(GESTURES)
if os.path.exists(CSV_PATH):
    with open(CSV_PATH) as f:
        for row in csv.reader(f):
            counts[int(row[0])] += 1

cap = cv2.VideoCapture(0)
print("Keys: 0-4 = save a sample for that gesture, q = quit")
for i, g in enumerate(GESTURES):
    print(f"  {i} = {g}")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    key = cv2.waitKey(1) & 0xFF

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        if 48 <= key < 48 + len(GESTURES):      # keys '0'..'4'
            label = key - 48
            row = [label] + preprocess_landmarks(hand).tolist()
            with open(CSV_PATH, "a", newline="") as f:
                csv.writer(f).writerow(row)
            counts[label] += 1

    for i, g in enumerate(GESTURES):
        cv2.putText(frame, f"{i}-{g}: {counts[i]}", (10, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Collect Data", frame)
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
