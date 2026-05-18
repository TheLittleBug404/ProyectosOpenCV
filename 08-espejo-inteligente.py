import cv2

camara = cv2.VideoCapture(0)

while True:
    #capturar de mi camara  frame por frame
    ret,frame = camara.read()
    if not ret : break
    #procesamiento
    #convertir a escala de grises apra simplificar los datos
    gris = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    desenfoque = cv2.GaussianBlur(frame,(25,35),0)
    bordes = cv2.Canny(frame,300,400)
    #mostrar resultados
    cv2.imshow("Original",frame)
    cv2.imshow("Bordes Canny",bordes)
    cv2.imshow("Desenfoque",desenfoque)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
#liberar recursos
camara.release()
cv2.destroyAllWindows()