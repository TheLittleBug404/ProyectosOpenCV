import cv2 #con esta linea llamanos al OPENCV
image = cv2.imread("perritos.png")
#print(image)
#utlizando la funcion imshow podremos ver nuestra imagen
cv2.imshow("Ventana_1",image)
cv2.waitKey()
#detruir la ventana o cerrar la ventana
cv2.destroyAllWindows()
#guardamos la imagen que esta en la variable image con otro nombre y una extension jpeg
cv2.imwrite("Imagen_copiada.jpeg",image)