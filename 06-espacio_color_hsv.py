import cv2
img = cv2.imread("perritos.png")
#hacemos el cambio de color de BGR a HSV
hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
#dividimos los canales
h,s,v = cv2.split(hsv)
cv2.imshow("HSV",hsv)
cv2.imshow("H",h)
cv2.imshow("S",s)
cv2.imshow("V",v)
cv2.waitKey()
cv2.destroyAllWindows()