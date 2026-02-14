import cv2
import numpy as np
import mediapipe as mp
import pyttsx3
import time
import os
from tensorflow.keras.models import load_model
from collections import Counter
 
# Text-to-speech setup
def speak(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.say(text)
        engine.runAndWait()
    except RuntimeError as e:
        print(f"[ERROR] TTS error: {e}")

# Paths
base_path = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_path, '..', 'models', 'asl_model.h5')
class_names_path = os.path.join(base_path, '..', 'models', 'class_names.npy')

# Load model and class names
model = load_model(model_path)
class_names = np.load(class_names_path, allow_pickle=True)

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
buffer_time = 3
prediction_buffer = []
buffer_start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            prediction = model.predict(np.array([landmarks]), verbose=0)
            predicted_idx = np.argmax(prediction)
            confidence = float(np.max(prediction))

            if confidence > 0.8:
                sign_name = class_names[predicted_idx]
                prediction_buffer.append(sign_name)

                cv2.putText(frame, f"{sign_name} ({confidence:.2f})",
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 0), 2)

    # Process every buffer_time seconds
    if time.time() - buffer_start_time >= buffer_time:
        if prediction_buffer:
            count = Counter(prediction_buffer)
            most_common, freq = count.most_common(1)[0]
            print(f"[INFO] Buffer: {prediction_buffer}")
            print(f"[INFO] Most common: {most_common} ({freq}x)")

            speak(most_common)

        prediction_buffer.clear()
        buffer_start_time = time.time()

    cv2.imshow('ASL Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
