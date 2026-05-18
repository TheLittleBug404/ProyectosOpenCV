import cv2
img = cv2.imread("perritos.png")
img2 = cv2.imread("perritos.png",0)

#colocamos un ciclo infinito para que se muestren mis 2 imagenes
while True:
    cv2.imshow("Color",img)
    cv2.imshow("Grises",img2)
    #colocamos un wait key para saber cuando se presionara el teclado
    key = cv2.waitKey()
    if key == ord("g"):
        cv2.imwrite("guardado.png",img2)
    elif key == ord("c"):
        cv2.imwrite("guardado.png",img)
    else:
        break
cv2.destroyAllWindows()
    