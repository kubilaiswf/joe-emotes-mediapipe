import time
import cv2 
import mediapipe as mp
import numpy as np
import math
import pygame


pygame.mixer.init()
sound_bye = pygame.mixer.Sound("joe-emojis/sounds/rizz-sound-effect.mp3")
sound_lobotomy = pygame.mixer.Sound("joe-emojis/sounds/lobotomy-sound-effect.mp3")
sound_lobotomy.set_volume(0.5)
sound_boom = pygame.mixer.Sound("joe-emojis/sounds/vine-boom.mp3")

face_mesh = mp.solutions.face_mesh.FaceMesh()
hands = mp.solutions.hands.Hands()
drawing = mp.solutions.drawing_utils
cap = cv2.VideoCapture(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

emoji_thumbsup = cv2.imread("joe-emojis/joe-thumbsup.png")
emoji_thumbsup = cv2.resize(emoji_thumbsup, (600, 600))

emoji_sad = cv2.imread("joe-emojis/joe-sad.png")
emoji_sad = cv2.resize(emoji_sad, (600, 600))

emoji_idk = cv2.imread("joe-emojis/joe-idk.png")
emoji_idk = cv2.resize(emoji_idk, (600, 600))

emoji_hmmm = cv2.imread("joe-emojis/joe-hmmm.png")
emoji_hmmm = cv2.resize(emoji_hmmm, (600, 600))

emoji_cool = cv2.imread("joe-emojis/joe-cool.png")
emoji_cool = cv2.resize(emoji_cool, (600, 600))

emoji_angry = cv2.imread("joe-emojis/joe-angry.png")
emoji_angry = cv2.resize(emoji_angry, (600, 600))

emoji_thinking = cv2.imread("joe-emojis/joe-thinking.png")
emoji_thinking = cv2.resize(emoji_thinking, (600, 600))

emojis = {
    "thumbsup": emoji_thumbsup,
    "sad": emoji_sad,
    "idk": emoji_idk,
    "hmmm": emoji_hmmm,
    "cool": emoji_cool,
    "angry": emoji_angry,
    "thinking": emoji_thinking
}

current_emoji = None
last_sound_time = 0
SOUND_COOLDOWN = 1.0

def mesafe_hesapla(nokta1, nokta2):
 return math.sqrt((nokta1.x - nokta2.x)**2 + (nokta1.y - nokta2.y)**2)

while True:
    start_time = time.time()
    ret, frame = cap.read()

    if not ret:
        print("kamera yokki")
        break
    
    result_hand_process = hands.process(frame)
    result_face_mesh = face_mesh.process(frame)

    gesture_detected = False

    if result_face_mesh.multi_face_landmarks:
        face_landmarks = result_face_mesh.multi_face_landmarks[0]

        left_eyebrow = face_landmarks.landmark[70]
        left_eye_top = face_landmarks.landmark[159]
        left_distance = abs(left_eyebrow.y - left_eye_top.y)

        right_eyebrow = face_landmarks.landmark[300]
        right_eye_top = face_landmarks.landmark[386]
        right_distance = abs(right_eyebrow.y - right_eye_top.y)

        eyebrow_diff = abs(left_distance - right_distance)

        if eyebrow_diff > 0.015:
            if current_emoji != "hmmm":
                current_emoji = "hmmm"
                sound_boom.play()
            gesture_detected = True

    if result_hand_process.multi_hand_landmarks and result_face_mesh.multi_face_landmarks and not gesture_detected:
        hand_landmarks = result_hand_process.multi_hand_landmarks[0]
        face_landmarks = result_face_mesh.multi_face_landmarks[0]

        index_tip = hand_landmarks.landmark[8]
        thumb_tip = hand_landmarks.landmark[4]
        el_orta_x = (index_tip.x + thumb_tip.x) / 2
        el_orta_y = (index_tip.y + thumb_tip.y) / 2

        left_eye = face_landmarks.landmark[33]
        right_eye = face_landmarks.landmark[263]
        eye_center_x = (left_eye.x + right_eye.x) / 2
        eye_center_y = (left_eye.y + right_eye.y) / 2

        mesafe_x = el_orta_x - eye_center_x
        mesafe_y = el_orta_y - eye_center_y
        mesafe = math.sqrt(mesafe_x**2 + mesafe_y**2)

        if mesafe < 0.1:
            if current_emoji != "cool":
                current_emoji = "cool"
                current_time = time.time()
                if current_time - last_sound_time > SOUND_COOLDOWN:
                    sound_lobotomy.play()
                    last_sound_time = current_time
            gesture_detected = True

    if result_hand_process.multi_hand_landmarks and not gesture_detected:
        for hand_landmarks in result_hand_process.multi_hand_landmarks:
            
            thumb_tip = hand_landmarks.landmark[4]
            wrist = hand_landmarks.landmark[0]
            middle_tip = hand_landmarks.landmark[12]

            thumb_mesafe = mesafe_hesapla(thumb_tip, wrist)
            middle_mesafe = mesafe_hesapla(middle_tip, wrist)

            if thumb_mesafe > middle_mesafe * 1.2:
                if current_emoji != "thumbsup":
                    current_emoji = "thumbsup"
                    sound_bye.play()
                gesture_detected = True

    if not gesture_detected:
        current_emoji = None

    # if result_face_mesh.multi_face_landmarks:
    #     for face_landmarks in result_face_mesh.multi_face_landmarks:
    #         drawing.draw_landmarks(frame, face_landmarks, mp.solutions.face_mesh.FACEMESH_CONTOURS)

    mirrored_frame = cv2.flip(frame, 1)

    frame_height, frame_width = mirrored_frame.shape[:2]

    panel_width = int(frame_height * 0.7)
    total_width = panel_width * 2

    crop_start_x = (frame_width - panel_width) // 2
    webcam_cropped = mirrored_frame[0:frame_height, crop_start_x:crop_start_x+panel_width]

    combined_frame = np.zeros((frame_height, total_width, 3), dtype=np.uint8)
    combined_frame[0:frame_height, 0:panel_width] = webcam_cropped

    if current_emoji:
        emoji_size = int(panel_width * 0.85)
        emoji_resized = cv2.resize(emojis[current_emoji], (emoji_size, emoji_size))

        if current_emoji in ["cool", "hmmm"]:
            emoji_resized = cv2.flip(emoji_resized, 1)

        y_start = (frame_height - emoji_size) // 2
        x_start = panel_width + (panel_width - emoji_size) // 2

        combined_frame[y_start:y_start+emoji_size, x_start:x_start+emoji_size] = emoji_resized



    fps = 1 / (time.time() -  start_time)
    cv2.putText(combined_frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
    cv2.imshow("joe emojis with webcam", combined_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
