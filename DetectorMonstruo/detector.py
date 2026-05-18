import cv2
import mediapipe as mp
import numpy as np
#inicializar soluciones de media pipe
mp_face_mesh = mp.solutions.face_mesh
#este es el que me dibuja en media pipe
mp_drawing = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
#facemesh necesitamos parametros de confianza
with mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence = 0.5) as face_mesh:
    
    while cap.isOpened():
        ret,frame = cap.read()
        if not ret:
            break
        #Procesando media pipe trabaja en RGB,HSV BGR.
        frame_rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        #Extraccion de coordenadas
        if results.multi_face_landmarks:
            #tomar la primera cara detectada
            landmarks = results.multi_face_landmarks[0].landmark
            h,w,_ = frame.shape
            #poniendo bigotes 
            nariz_x = int(landmarks[4].x *w)
            nariz_y = int(landmarks[4].y *h)
            #dibujando un rectangulo como bigote
            puntos_bigote = np.array([
                [nariz_x - 50, nariz_y + 20],
                [nariz_x - 25, nariz_y + 10],
                [nariz_x, nariz_y + 18],
                [nariz_x + 25, nariz_y + 10],
                [nariz_x + 50, nariz_y + 20],
                [nariz_x + 25, nariz_y + 30],
                [nariz_x, nariz_y + 25],
                [nariz_x - 25, nariz_y + 30]
            ], np.int32)

            cv2.fillPoly(frame, [puntos_bigote], (0, 0, 0))

            # Curvas del bigote
            cv2.ellipse(
                frame,
                (nariz_x - 35, nariz_y + 22),
                (20, 10),
                20,
                0,
                180,
                (30, 30, 30),
                3
            )

            cv2.ellipse(
                frame,
                (nariz_x + 35, nariz_y + 22),
                (20, 10),
                -20,
                0,
                180,
                (30, 30, 30),
                3
            )
            #Poner gafas de sol
            ojo_izq_x = int(landmarks[33].x *w)
            ojo_izq_y = int(landmarks[33].y *h)

            ojo_der_x = int(landmarks[263].x *w)
            ojo_der_y= int(landmarks[263].y *h)

            #calcular ancho y alto de las gafas
            ancho_gafas = int(abs(ojo_der_x-ojo_izq_x)*1.5)
            alto_gafas = int(ancho_gafas*0.5)
            centro_x = int((ojo_izq_x+ojo_der_x)/2)
            centro_y = int((ojo_izq_y+ojo_der_y)/2)-10
            #dibujar rectangulo
            distancia_ojos = abs(ojo_der_x - ojo_izq_x)

            # Tamaño automático
            ancho_lente = int(distancia_ojos * 0.35)
            alto_lente = int(ancho_lente * 0.45)

            # Color negro brillante
            negro = (10, 10, 10)

            # ----- LENTE IZQUIERDO -----
            puntos_izq = np.array([
                [ojo_izq_x - ancho_lente, ojo_izq_y - alto_lente],
                [ojo_izq_x + ancho_lente, ojo_izq_y - alto_lente + 5],
                [ojo_izq_x + ancho_lente - 10, ojo_izq_y + alto_lente],
                [ojo_izq_x - ancho_lente + 10, ojo_izq_y + alto_lente]
            ], np.int32)

            cv2.fillPoly(frame, [puntos_izq], negro)

            # ----- LENTE DERECHO -----
            puntos_der = np.array([
                [ojo_der_x - ancho_lente, ojo_der_y - alto_lente + 5],
                [ojo_der_x + ancho_lente, ojo_der_y - alto_lente],
                [ojo_der_x + ancho_lente - 10, ojo_der_y + alto_lente],
                [ojo_der_x - ancho_lente + 10, ojo_der_y + alto_lente]
            ], np.int32)

            cv2.fillPoly(frame, [puntos_der], negro)

            # ----- MARCO METÁLICO -----
            cv2.polylines(frame, [puntos_izq], True, (80, 80, 80), 3)
            cv2.polylines(frame, [puntos_der], True, (80, 80, 80), 3)

            # ----- PUENTE CENTRAL -----
            cv2.line(
                frame,
                (ojo_izq_x + ancho_lente, ojo_izq_y),
                (ojo_der_x - ancho_lente, ojo_der_y),
                (120, 120, 120),
                3
            )

            # ----- PATILLAS -----
            cv2.line(
                frame,
                (ojo_izq_x - ancho_lente, ojo_izq_y),
                (ojo_izq_x - ancho_lente - 50, ojo_izq_y - 10),
                (40, 40, 40),
                4
            )

            cv2.line(
                frame,
                (ojo_der_x + ancho_lente, ojo_der_y),
                (ojo_der_x + ancho_lente + 50, ojo_der_y - 10),
                (40, 40, 40),
                4
            )

            # ----- BRILLO TIPO TERMINATOR -----
            cv2.line(
                frame,
                (ojo_izq_x - 10, ojo_izq_y - 8),
                (ojo_izq_x + 15, ojo_izq_y - 12),
                (180, 180, 180),
                2
            )

            cv2.line(
                frame,
                (ojo_der_x - 10, ojo_der_y - 8),
                (ojo_der_x + 15, ojo_der_y - 12),
                (180, 180, 180),
                2
            )
        #mostramos resultados
        cv2.imshow("Maquillaje virtual",frame)
        #salir con la tecla esc
        if cv2.waitKey(1) & 0xFF == 27:
            break
cap.release()
cv2.destroyAllWindows()
