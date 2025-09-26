import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from collections import deque
from threading import Thread
import time

# Load pre-trained I3D model
print("Loading model...")
model = hub.load("https://tfhub.dev/deepmind/i3d-kinetics-400/1")
print("Model loaded successfully!")

# Load Kinetics-400 Labels
try:
    with open("kinetics_labels.txt", "r") as f:
        kinetics_labels = [line.strip() for line in f.readlines()]
    print("Kinetics-400 labels loaded successfully!")
except FileNotFoundError:
    print("Error: kinetics_labels.txt not found!")
    exit(1)

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 30)  # Target FPS
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Could not access the webcam.")
    exit(1)

# Dynamically adjust frame buffer size based on FPS
FPS = cap.get(cv2.CAP_PROP_FPS) or 30  # Default to 30 if FPS can't be read
FRAME_COUNT = int(FPS * 1.5)  # Buffer covers ~1.5 seconds

frame_buffer = deque(maxlen=FRAME_COUNT)
predictions_buffer = deque(maxlen=5)  # Moving average for predictions

# Threaded frame capture
frame = None
def read_frame():
    global frame
    while True:
        ret, frame = cap.read()
        if not ret:
            break

Thread(target=read_frame, daemon=True).start()

def preprocess_frame(frame):
    """Resize and normalize the frame for I3D model."""
    frame = cv2.resize(frame, (224, 224))  # Resize
    frame = (frame / 127.5) - 1  # Normalize to [-1, 1]
    return frame

# Main loop
cv2.namedWindow("Live Action Recognition", cv2.WINDOW_NORMAL)
last_prediction_time = time.time()

while True:
    if frame is None:
        continue

    # Skip frames to avoid redundant processing
    if time.time() - last_prediction_time < 1 / FPS:
        continue

    last_prediction_time = time.time()

    processed_frame = preprocess_frame(frame)
    frame_buffer.append(processed_frame)

    if len(frame_buffer) == FRAME_COUNT:
        print("Making prediction...")
        input_clip = np.expand_dims(np.array(frame_buffer), axis=0)
        input_tensor = tf.convert_to_tensor(input_clip, dtype=tf.float32)

        prediction = model.signatures["default"](input_tensor)
        prediction_index = np.argmax(prediction["default"])

        if prediction_index < len(kinetics_labels):
            action = kinetics_labels[prediction_index]
        else:
            action = "Unknown"

        predictions_buffer.append(action)  # Store prediction history
        most_common_action = max(set(predictions_buffer), key=predictions_buffer.count)

        print(f"Predicted action: {most_common_action}")

        # Draw text with transparency
        overlay = frame.copy()
        text = f"Action: {most_common_action}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 1
        text_color = (0, 255, 0)
        bg_color = (0, 0, 0)
        alpha = 0.5

        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
        text_x, text_y = 20, 50
        rect_x1, rect_y1 = text_x - 5, text_y - text_height - 5
        rect_x2, rect_y2 = text_x + text_width + 5, text_y + 5

        cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color, -1)
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, text_color, font_thickness)

    resized_frame = cv2.resize(frame, (1280, 720))
    cv2.imshow("Live Action Recognition", resized_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("User exited.")
        break

cap.release()
cv2.destroyAllWindows()
print("Live analysis stopped.")
