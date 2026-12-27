import numpy as np

GESTURES = ["fist", "open_palm", "thumbs_up", "peace", "point"]


def preprocess_landmarks(hand_landmarks):
    """21 landmarks -> 42 normalized numbers.

    1. Subtract the wrist position (works anywhere in the frame).
    2. Divide by the largest value (works at any distance from the camera).
    """
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark])
    pts = pts - pts[0]
    max_val = np.max(np.abs(pts))
    if max_val > 0:
        pts = pts / max_val
    return pts.flatten()
