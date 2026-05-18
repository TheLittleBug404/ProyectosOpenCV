"""
Contador de Autos - Versión CORREGIDA con LÍNEA HORIZONTAL
Para autos que se mueven VERTICALMENTE (arriba → abajo)
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import warnings

warnings.filterwarnings('ignore')

# ===== CONFIGURACIÓN =====
CONFIDENCE_THRESHOLD = 0.5

COLOR_AUTO = (0, 255, 0)
COLOR_LINEA = (0, 0, 255)  # ROJO para línea HORIZONTAL
COLOR_TEXTO = (255, 255, 255)
COLOR_RESALTADO = (0, 255, 255)

VEHICLE_CLASSES = ['car', 'motorcycle', 'bus', 'truck']
MODEL_PATH = 'efficientdet_lite0.tflite'

# TAMAÑO DE VISUALIZACIÓN
WINDOW_WIDTH = 1024
WINDOW_HEIGHT = 768

def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Descargando modelo...")
        url = 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite'
        urllib.request.urlretrieve(url, MODEL_PATH)
        print("✓ Modelo descargado")

def download_test_video():
    video_path = 'test_traffic.mp4'
    if not os.path.exists(video_path):
        print("Descargando video de prueba...")
        url = 'https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/cv/video/768x576.avi'
        try:
            urllib.request.urlretrieve(url, video_path)
            print("✓ Video descargado")
        except:
            print("No se pudo descargar, se usará la cámara")
            return None
    return video_path

def resize_frame(frame, max_width=1024, max_height=768):
    height, width = frame.shape[:2]
    scale_w = max_width / width
    scale_h = max_height / height
    scale = min(scale_w, scale_h)
    
    if scale >= 1:
        return frame, width, height, 1
    
    new_width = int(width * scale)
    new_height = int(height * scale)
    resized = cv2.resize(frame, (new_width, new_height))
    return resized, new_width, new_height, scale

class SimpleTracker:
    def __init__(self):
        self.next_id = 1
        self.active_tracks = {}
    
    def update(self, detections):
        tracks = []
        if len(detections) == 0:
            to_delete = []
            for tid, (cx, cy, life) in self.active_tracks.items():
                if life - 1 <= 0:
                    to_delete.append(tid)
                else:
                    self.active_tracks[tid] = (cx, cy, life - 1)
            for tid in to_delete:
                del self.active_tracks[tid]
            return np.empty((0, 5))
        
        for det in detections:
            x1, y1, x2, y2 = map(int, det[:4])
            centroide = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            found = False
            for track_id, (cx, cy, _) in self.active_tracks.items():
                if abs(cx - centroide[0]) < 50 and abs(cy - centroide[1]) < 50:
                    tracks.append([x1, y1, x2, y2, track_id])
                    self.active_tracks[track_id] = (centroide[0], centroide[1], 5)
                    found = True
                    break
            
            if not found:
                self.active_tracks[self.next_id] = (centroide[0], centroide[1], 5)
                tracks.append([x1, y1, x2, y2, self.next_id])
                self.next_id += 1
        
        current_ids = set([t[4] for t in tracks])
        to_delete = []
        for tid, (cx, cy, life) in self.active_tracks.items():
            if tid not in current_ids:
                if life - 1 <= 0:
                    to_delete.append(tid)
                else:
                    self.active_tracks[tid] = (cx, cy, life - 1)
        
        for tid in to_delete:
            del self.active_tracks[tid]
        
        return np.array(tracks) if tracks else np.empty((0, 5))

def main():
    download_model()
    
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.ObjectDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        max_results=15,
        score_threshold=CONFIDENCE_THRESHOLD
    )
    detector = vision.ObjectDetector.create_from_options(options)
    
    print("\n=== CONTADOR DE AUTOS ===")
    print("1. Usar video de prueba")
    print("2. Usar cámara web")
    print("3. Usar video local propio")
    
    option = input("Elige (1-3): ")
    
    if option == '1':
        video_path = download_test_video()
        if video_path and os.path.exists(video_path):
            cap = cv2.VideoCapture(video_path)
        else:
            cap = cv2.VideoCapture(0)
    elif option == '2':
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        path = input("Ruta completa del video: ")
        cap = cv2.VideoCapture(path)
    
    if not cap or not cap.isOpened():
        print("❌ No se pudo abrir la fuente de video")
        return
    
    tracker = SimpleTracker()
    crossed_vehicles = set()
    total_count = 0
    frame_count = 0
    
    # Leer primer frame
    ret, frame_original = cap.read()
    if not ret:
        print("❌ No se pudo leer el video")
        return
    
    altura_original, ancho_original = frame_original.shape[:2]
    
    # ===== LÍNEA HORIZONTAL (CORRECTA para autos que bajan) =====
    # La línea empieza en el 60% del video (más abajo)
    line_y_original = int(altura_original * 0.60)
    
    print(f"\n📹 VIDEO: {ancho_original}x{altura_original}")
    print(f"🎯 DIRECCIÓN DE AUTOS: VERTICAL (arriba → abajo)")
    print(f"📏 LÍNEA DE CONTEO: HORIZONTAL (ROJA) en Y={line_y_original}")
    print(f"\n💡 EXPLICACIÓN:")
    print(f"   - Los autos se mueven de ARRIBA hacia ABAJO")
    print(f"   - La línea ROJA HORIZONTAL los cuenta cuando la CRUZAN")
    print(f"   - Usa FLECHA ARRIBA/ABAJO para mover la línea")
    
    pausa = False
    
    print("\n=== CONTROLES ===")
    print("⬆️ ⬇️ FLECHAS ARRIBA/ABAJO: Mover línea HORIZONTAL")
    print("🔴 R: Reiniciar contador")
    print("⏸️ P: Pausa")
    print("❌ Q: Salir")
    print("=" * 50)
    
    while True:
        if not pausa:
            ret, frame_original = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            
            frame_count += 1
            
            # Procesar cada 2 frames para mejor rendimiento
            if frame_count % 2 == 0:
                frame_rgb = cv2.cvtColor(frame_original, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                detection_result = detector.detect_for_video(mp_image, frame_count)
                
                detections = []
                for detection in detection_result.detections:
                    bbox = detection.bounding_box
                    x1 = max(0, bbox.origin_x)
                    y1 = max(0, bbox.origin_y)
                    x2 = min(ancho_original, x1 + bbox.width)
                    y2 = min(altura_original, y1 + bbox.height)
                    
                    category = detection.categories[0]
                    class_name = category.category_name
                    confidence = category.score
                    
                    if class_name in VEHICLE_CLASSES and confidence > CONFIDENCE_THRESHOLD:
                        detections.append([x1, y1, x2, y2, confidence, 0])
                
                if detections:
                    tracks = tracker.update(np.array(detections))
                    for track in tracks:
                        if len(track) >= 5:
                            x1, y1, x2, y2 = map(int, track[:4])
                            track_id = int(track[4])
                            
                            # Calcular centroide
                            centroid_x = (x1 + x2) // 2
                            centroid_y = (y1 + y2) // 2
                            
                            # Dibujar bounding box verde
                            cv2.rectangle(frame_original, (x1, y1), (x2, y2), COLOR_AUTO, 2)
                            cv2.putText(frame_original, f"ID:{track_id}", (x1, y1-10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_AUTO, 2)
                            
                            # Dibujar centroide (punto rojo)
                            cv2.circle(frame_original, (centroid_x, centroid_y), 5, (0, 0, 255), -1)
                            
                            # ===== CONTAR CRUCE DE LÍNEA HORIZONTAL =====
                            # El auto se cuenta cuando su centroide CRUZA la línea HORIZONTAL (eje Y)
                            if track_id not in crossed_vehicles:
                                # Verificar si el centroide está cerca de la línea horizontal
                                if abs(centroid_y - line_y_original) < 15:
                                    crossed_vehicles.add(track_id)
                                    total_count += 1
                                    
                                    # Mostrar dirección del cruce
                                    direccion = "↓" if centroid_y > line_y_original else "↑"
                                    print(f"🚗 Auto {track_id} CRUZÓ línea horizontal! {direccion} Total: {total_count}")
        
        # Redimensionar para visualización
        frame_mostrar, new_w, new_h, scale = resize_frame(frame_original, WINDOW_WIDTH, WINDOW_HEIGHT)
        
        # Ajustar línea horizontal para visualización
        line_y_mostrar = int(line_y_original * scale)
        
        # Dibujar elementos
        if frame_mostrar is not None:
            # ===== LÍNEA HORIZONTAL ROJA (para autos que bajan) =====
            cv2.line(frame_mostrar, (0, line_y_mostrar), (new_w, line_y_mostrar), COLOR_LINEA, 4)
            
            # Marcadores en los extremos de la línea
            cv2.circle(frame_mostrar, (0, line_y_mostrar), 8, COLOR_LINEA, -1)
            cv2.circle(frame_mostrar, (new_w, line_y_mostrar), 8, COLOR_LINEA, -1)
            
            # Etiqueta de la línea
            cv2.putText(frame_mostrar, f"LINEA DE CONTEO", (10, line_y_mostrar - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_LINEA, 2)
            
            # Contador principal
            cv2.putText(frame_mostrar, f"TOTAL: {total_count}", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, COLOR_RESALTADO, 3)
            
            # Información de autos activos
            cv2.putText(frame_mostrar, f"Autos detectados: {len(tracker.active_tracks)}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXTO, 1)
            
            # Posición de la línea
            cv2.putText(frame_mostrar, f"Linea Y: {line_y_original}", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_LINEA, 2)
            
            # Porcentaje de la línea
            porcentaje = int((line_y_original / altura_original) * 100)
            cv2.putText(frame_mostrar, f"Posicion: {porcentaje}%", (10, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXTO, 1)
            
            # Instrucciones en pantalla
            instrucciones = [
                "⬆️ ⬇️ FLECHAS: Mover linea HORIZONTAL",
                "R: Reiniciar | P: Pausa | Q: Salir"
            ]
            
            for i, texto in enumerate(instrucciones):
                cv2.putText(frame_mostrar, texto, (10, new_h - 40 + i * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXTO, 1)
            
            # Mostrar frame
            cv2.imshow('CONTADOR DE AUTOS - LINEA ROJA HORIZONTAL (autos bajan de arriba a abajo)', frame_mostrar)
        
        # Controles de teclado
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('p'):
            pausa = not pausa
            print("⏸️ PAUSA" if pausa else "▶️ CONTINUAR")
        elif key == ord('r'):
            total_count = 0
            crossed_vehicles.clear()
            print("🔄 CONTADOR REINICIADO")
        elif key == 82:  # Flecha ARRIBA
            line_y_original = max(0, line_y_original - 10)
            print(f"⬆️ Línea SUBE a Y={line_y_original} ({int((line_y_original/altura_original)*100)}%)")
        elif key == 84:  # Flecha ABAJO
            line_y_original = min(altura_original, line_y_original + 10)
            print(f"⬇️ Línea BAJA a Y={line_y_original} ({int((line_y_original/altura_original)*100)}%)")
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    
    print(f"\n{'='*40}")
    print(f"📊 TOTAL FINAL: {total_count} vehículos")
    print(f"📹 Frames procesados: {frame_count}")
    print(f"{'='*40}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n✓ Programa detenido")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()