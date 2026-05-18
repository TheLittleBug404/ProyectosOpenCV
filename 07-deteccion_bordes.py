import cv2
#inicializar la camara 
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("Error al abrir camara")
    exit()
print("Presione q para salir")

while True:
    #capturar de mi camara  frame por frame
    ret,frame = camara.read()
    if not ret :
        print("Error al recibir frame")
        break
    #procesamiento de imagenes
    #convertir a escala de grises apra simplificar los datos
    gris = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    #aplicamos el algoritmo Canny para detectar bordes
    edges = cv2.Canny(gris,100,200)
    #mostrar resultados
    cv2.imshow("Camara original",frame)
    cv2.imshow("Bordes Canny",edges)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
#liberar recursos
camara.release()
cv2.destroyAllWindows()