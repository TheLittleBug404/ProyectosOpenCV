import cv2
#leer mi imagen o mandar a llamar mi imagen
img = cv2.imread("perritos.png",cv2.IMREAD_GRAYSCALE)
#otra forma de convertirlo a escala de grises
img2 = cv2.imread("perritos.png",0)
#mostramos imagen
cv2.imshow("Escala grises",img)
cv2.imshow("Escala de grises 1",img2)

cv2.waitKey()
cv2.destroyAllWindows()