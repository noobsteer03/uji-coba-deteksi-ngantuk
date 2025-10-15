import cv2
import mediapipe as mp
import math
import time
import pygame
import numpy as np

# --- Ambang batas dan durasi ---
EYE_CLOSED_THRESH = 0.21
YAWN_THRESH = 28
HEAD_TILT_THRESH = 20       # derajat menunduk dianggap tertunduk
CLOSED_DURATION = 10.0       # 10 detik mata tertutup
HEAD_DOWN_DURATION = 10.0    # 10 detik kepala tertunduk

# --- Inisialisasi modul ---
mp_face_mesh = mp.solutions.face_mesh
pygame.mixer.init()

def play_sound(path):
    """Putar suara hanya jika belum ada yang berjalan"""
    if not pygame.mixer.music.get_busy():
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
        except Exception as e:
            print("Gagal memutar suara:", e)

def eye_aspect_ratio(landmarks, eye_idx):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_idx]
    vertical1 = math.dist(p2, p4)
    vertical2 = math.dist(p3, p5)
    horizontal = math.dist(p1, p6)
    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear

def head_tilt_angle(landmarks):
    """Mengukur kemiringan kepala dari posisi telinga kiri-kanan"""
    left_ear = np.array(landmarks[234])
    right_ear = np.array(landmarks[454])
    dx = right_ear[0] - left_ear[0]
    dy = right_ear[1] - left_ear[1]
    angle = abs(math.degrees(math.atan2(dy, dx)))
    return angle

def main():
    cap = cv2.VideoCapture(1)
    with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:
        closed_start_time = None
        head_down_start_time = None
        asleep_triggered = False
        state = "NORMAL"

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            h, w, _ = frame.shape
            if result.multi_face_landmarks:
                for face_landmarks in result.multi_face_landmarks:
                    points = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

                    # Hitung EAR (mata)
                    left_eye_idx = [33, 160, 158, 133, 153, 144]
                    right_eye_idx = [263, 387, 385, 362, 380, 373]
                    left_ear = eye_aspect_ratio(points, left_eye_idx)
                    right_ear = eye_aspect_ratio(points, right_eye_idx)
                    ear = (left_ear + right_ear) / 2.0

                    # Hitung jarak mulut (indikasi menguap)
                    top_lip, bottom_lip = points[13], points[14]
                    mouth_dist = math.dist(top_lip, bottom_lip)

                    # Hitung kemiringan kepala
                    tilt = head_tilt_angle(points)
                    now = time.time()

                    # --- Deteksi mata tertutup lama ---
                    if ear < EYE_CLOSED_THRESH:
                        if closed_start_time is None:
                            closed_start_time = now
                        elif now - closed_start_time >= CLOSED_DURATION:
                            state = "TERTIDUR"
                            cv2.putText(frame, "ANDA TERTIDUR!", (50, 80),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                            cv2.putText(frame, "AYO BANGUN!", (50, 130),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                            if not asleep_triggered:
                                play_sound("D:/Documents/latihan1/contoh4/ngantuk.mp3")
                                asleep_triggered = True
                    else:
                        closed_start_time = None
                        asleep_triggered = False

                    # --- Deteksi kepala tertunduk lama ---
                    if tilt > HEAD_TILT_THRESH:
                        if head_down_start_time is None:
                            head_down_start_time = now
                        elif now - head_down_start_time >= HEAD_DOWN_DURATION:
                            state = "TERTIDUR (MENUNDUK)"
                            cv2.putText(frame, "KEPALA ANDA MENUNDUK!", (50, 80),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                            cv2.putText(frame, "ANDA TERTIDUR, AYO BANGUN!", (50, 130),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                            if not asleep_triggered:
                                play_sound("D:/Documents/latihan1/contoh4/ngantuk.mp3")
                                asleep_triggered = True
                    else:
                        head_down_start_time = None

                    # --- Deteksi menguap ---
                    if mouth_dist > YAWN_THRESH and state != "TERTIDUR":
                        state = "MENGANTUK"
                        cv2.putText(frame, "ANDA MENGUAP!", (50, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
                        cv2.putText(frame, "SEGERA BERISTIRAHAT!", (50, 130),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
                        play_sound("D:/Documents/latihan1/contoh4/ngantuk.mp3")

                    # --- Tampilan realtime ---
                    cv2.putText(frame, f"STATUS: {state}", (30, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(frame, f"EAR: {ear:.2f} | MOUTH: {mouth_dist:.1f} | HEAD: {tilt:.1f}",
                                (30, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

            cv2.imshow("Deteksi Kantuk & Tidur", frame)
            if cv2.waitKey(5) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
