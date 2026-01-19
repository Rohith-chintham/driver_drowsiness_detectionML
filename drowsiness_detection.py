import cv2
import winsound
import os

face_path = cv2.data.haarcascades + "haarcascade_frontalface_alt.xml"
eye_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"

face_cascade = cv2.CascadeClassifier(face_path)
eye_cascade = cv2.CascadeClassifier(eye_path)

cap = cv2.VideoCapture(0)

score = 0
THRESHOLD = 15

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray = gray[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray)

        if len(eyes) == 0:
            score += 1
        else:
            score = 0

        cv2.putText(frame, f"Score: {score}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if score > THRESHOLD:
            winsound.Beep(2500, 500)
            cv2.putText(frame, "DROWSINESS ALERT!", (60, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
