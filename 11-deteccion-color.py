import cv2
import numpy as np

cap = cv2.VideoCapture(0)

color_bajo = np.array([100,100,10],np.uint8) #deteccion del color amarillo
color_alto = np.array([125,255,255],np.uint8)


while True:
    ret,frame = cap.read()
    #como queremos hacer deteccion tenemos que convertirlo a HSV
    frame_hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    #mascara 
    mascara = cv2.inRange(frame_hsv,color_bajo,color_alto)
    #opcional limpiar el ruido de la mascara 
    mascara = cv2.medianBlur(mascara,7)
    contornos, _ = cv2.findContours(mascara,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for c in contornos:
        #por que esto simplemente es un frame
        area = cv2.contourArea(c)
        if area > 1000: #filtro de ruido
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),3)
            #COLOCAMOS TEXTO A NUESTRO RECONOCIMIENTO 
            cv2.putText(frame,"Color detectado",(x,y-20),cv2.FONT_ITALIC,0.7,(255,0,0),2)
    cv2.imshow("Mascara lo que ve el algoritmo",mascara)
    cv2.imshow("Deteccion de color",frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break
cap.release()
cv2.destroyAllWindows()
