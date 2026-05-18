import cv2
import mediapipe as mp
import numpy as np

# Variables de dibujo
xp, yp = 0, 0          # Posiciones anteriores del dedo
drawing = False        # ¿Estamos dibujando?
canvas = None          # Aquí guardamos el dibujo

# Inicializamos MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Abrir cámara
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Efecto espejo
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Crear lienzo una sola vez
    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # Convertir a RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            # CORRECCIÓN: es landmark, no landmarks
            index_finger_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]

            # Convertir a píxeles
            cx, cy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)

            # Distancia entre índice y pulgar
            distance = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5

            # Dedos juntos = dejar de dibujar
            if distance < 30:
                drawing = False
                xp, yp = 0, 0  # Reiniciar punto anterior
                cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)

            # Dedos separados = dibujar
            else:
                cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)

                # Evita líneas largas al reiniciar
                if xp == 0 and yp == 0:
                    xp, yp = cx, cy

                if drawing:
                    cv2.line(canvas, (xp, yp), (cx, cy), (255, 0, 0), 5)
                    cv2.line(frame, (xp, yp), (cx, cy), (255, 0, 0), 5)

                drawing = True

            # Actualizar posición anterior
            xp, yp = cx, cy

            # Dibujar landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    else:
        drawing = False
        xp, yp = 0, 0

    # Combinar dibujo con cámara
    mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)

    background = cv2.bitwise_and(frame, frame, mask=mask_inv)
    foreground = cv2.bitwise_and(canvas, canvas, mask=mask)

    final_output = cv2.add(background, foreground)

    # Mostrar resultado
    cv2.imshow("Dibujo en el Aire", final_output)

    key = cv2.waitKey(1) & 0xFF

    # Limpiar lienzo con 'c'
    if key == ord('c'):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # Salir con ESC
    elif key == 27:
        break

# Liberar recursos
cap.release()
cv2.destroyAllWindows()