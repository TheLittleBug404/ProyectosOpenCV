import cv2
img = cv2.imread("guardado.png")
img2 = cv2.imread("guardado.png",0)
#esta es mi ventana principal
#cv2.imshow("Ventana_1",img)
cv2.namedWindow("Ventana_1",cv2.WINDOW_NORMAL)
while True:
    key = cv2.waitKey()
    if key == ord("1"):
        #se me va generar la imagen a colores
        cv2.imshow("Ventana_1",img)
    elif key == ord("2"):
        #se me va generar la imagen a escala de grises
        cv2.imshow("Ventana_1",img2)
    else:
        break
cv2.destroyAllWindows()
