import cv2
import mediapipe as mp

#Inicializamos MEDIA PIPE para detectar las manos 
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

#dibujar en media pipe
mp_draw = mp.solutions.drawing_utils

#abrir la camara
cap = cv2.VideoCapture(0)

#color inicial BLANCO
color = (255,255,255)

while True:
    #Leemos un frame de la camara 
    ret,frame = cap.read()
    #volterar la imagen cuando necesitamos detectar algo
    frame = cv2.flip(frame,1)
    #canales de colores 
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    #procesar la imagen
    result = hands.process(rgb)

    #la pregunta es Cuando detectamos una mano ???
    if result.multi_hand_landmarks:
        #recorremos la mano detectada
        for hand_landmarks in result.multi_hand_landmarks:
            #dibujar los puntos de la mano
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            #guardar los puntos de la mano 
            puntos  = hand_landmarks.landmark

            #deteccion de dedos 
            #pulgar
            if puntos[4].x < puntos[3].x:
                color = (0,0,255)
            #indice
            elif puntos[8].x < puntos[5].x:
                color = (255,0,0)
            #medio 
            elif puntos[12].x < puntos[9].x:
                color = (0,0,255)
            #anular
            elif puntos[16].x < puntos[13].x:
                color = (255,255,191)
            #pequeño
            elif puntos[20].x < puntos[17].x:
                color = (128,0,128)
    #dibujamos un circulo con el color seleccionado
    cv2.circle(frame,(300,200),80,color,-1)
    #mostrar la ventana
    cv2.imshow("Detector de dedos",frame)
    #salir con la tecla esc
    key = cv2.waitKey(1)
    if key ==27:
        break
#liberar la camara
cap.release()
#cerrar las ventanas
cv2.destroyAllWindows()
    

