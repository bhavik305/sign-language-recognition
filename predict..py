import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

# -------------------------------
# Load Trained Model
# -------------------------------

model = tf.keras.models.load_model("sign_language_model.h5")

# -------------------------------
# Class Labels
# -------------------------------

labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# -------------------------------
# MediaPipe Hands
# -------------------------------

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# -------------------------------
# Webcam
# -------------------------------

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            h, w, c = frame.shape

            x_list = []
            y_list = []

            for lm in hand_landmarks.landmark:

                x_list.append(int(lm.x * w))
                y_list.append(int(lm.y * h))

            xmin = max(min(x_list) - 20, 0)
            xmax = min(max(x_list) + 20, w)

            ymin = max(min(y_list) - 20, 0)
            ymax = min(max(y_list) + 20, h)

            roi = frame[ymin:ymax, xmin:xmax]

            if roi.size != 0:

                roi = cv2.resize(roi, (128, 128))

                roi = roi.astype("float32") / 255.0

                roi = np.expand_dims(roi, axis=0)

                prediction = model.predict(roi, verbose=0)

                class_id = np.argmax(prediction)

                confidence = np.max(prediction)

                letter = labels[class_id]

                cv2.rectangle(
                    frame,
                    (xmin, ymin),
                    (xmax, ymax),
                    (0,255,0),
                    2
                )

                cv2.putText(
                    frame,
                    f"{letter} {confidence*100:.1f}%",
                    (xmin, ymin-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255,0,0),
                    2
                )

    cv2.imshow("Sign Language Recognition", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()

cv2.destroyAllWindows()