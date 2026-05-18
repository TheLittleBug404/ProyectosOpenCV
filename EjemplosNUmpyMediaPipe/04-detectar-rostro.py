import cv2
import mediapipe as mp 

#primero nosotros necesitamos crearnos nuestro modelo a usar
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection()

cap = cv2.VideoCapture(0)

while True:
    ret,frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)

    if results.detections: 
        for detection in results.detections:
            print("Rostro detectado")

    cv2.imshow("Camara",frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
cap.release()
cv2.destroyAllWindows()

