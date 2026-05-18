import cv2
import numpy as np

cap = cv2.VideoCapture(0)

#rango de color
color_bajo = np.array([100,100,20], np.uint8)
color_alto = np.array([125,255,255], np.uint8)

while True:
    ret,frame = cap.read()
    frame_hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)#para detectar objetos convertir si o si a HSV
    mascara = cv2.inRange(frame_hsv,color_bajo,color_alto)

    #encontrar contornos del objeto colores u objetos que apareceran en mi camara 
    contornos,_ = cv2.findContours(mascara,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for c in contornos:
        #por que esto simplemente es un frame
        area = cv2.contourArea(c)
        if area > 500: #filtro de ruido
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(125,255,255),1)
    cv2.imshow("Detector",frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break
cap.release()
cv2.destroyAllWindows()

