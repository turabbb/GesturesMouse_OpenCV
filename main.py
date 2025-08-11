import cv2
import mediapipe as mp
from pynput.mouse import Button, Controller
import screeninfo

from modules.AR_effects import load_ar_images, overlay_image_alpha
from modules.gestures import calculate_distance, is_open_palm, LEFT_CLICK_THRESHOLD, RIGHT_CLICK_THRESHOLD, SCROLL_THRESHOLD

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

mouse = Controller()

screen = screeninfo.get_monitors()[0]
screen_width = screen.width
screen_height = screen.height

smooth_factor = 3
prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0

left_clicking = False
right_clicking = False

scroll_speed = 40
prev_wrist_y = 0
scrolling_mode = False

buffer_x_min, buffer_x_max = 0.2, 0.8
buffer_y_min, buffer_y_max = 0.2, 0.8

pinky_face, ring_face = load_ar_images(image_size=50)


cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb) 

    # Reset states if no hands are detected
    if not results.multi_hand_landmarks:
        scrolling_mode = False
        left_clicking = False
        right_clicking = False

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS) # Draw landmarks

            
            index_finger_tip = hand_landmarks.landmark[8]
            x_norm = index_finger_tip.x
            y_norm = index_finger_tip.y

            x_mapped = (x_norm - buffer_x_min) / (buffer_x_max - buffer_x_min)
            y_mapped = (y_norm - buffer_y_min) / (buffer_y_max - buffer_y_min)

            x_mapped = max(0, min(1, x_mapped))
            y_mapped = max(0, min(1, y_mapped))

            x_screen = int(x_mapped * screen_width)
            y_screen = int(y_mapped * screen_height)

            curr_x = prev_x + (x_screen - prev_x) / smooth_factor
            curr_y = prev_y + (y_screen - prev_y) / smooth_factor
            
            mouse.position = (curr_x, curr_y) 
            prev_x, prev_y = curr_x, curr_y 
            
            cv2.circle(image, (x_screen, y_screen), 10, (255, 0, 0), -1) 

            thumb_tip = hand_landmarks.landmark[4]
            middle_tip = hand_landmarks.landmark[12]

            dist_index_middle = calculate_distance(index_finger_tip, middle_tip)
            if dist_index_middle < LEFT_CLICK_THRESHOLD:
                if not left_clicking:
                    mouse.click(Button.left)
                    left_clicking = True
                    print("Left Click!")
            else:
                left_clicking = False

            dist_index_thumb = calculate_distance(index_finger_tip, thumb_tip)
            if dist_index_thumb < RIGHT_CLICK_THRESHOLD:
                if not right_clicking:
                    mouse.click(Button.right)
                    right_clicking = True
                    print("Right Click!")
            else:
                right_clicking = False
            
            if is_open_palm(hand_landmarks):
                if not scrolling_mode:
                    scrolling_mode = True
                    prev_wrist_y = hand_landmarks.landmark[0].y 
                    print("Entering Scrolling Mode")
                else:
                    current_wrist_y = hand_landmarks.landmark[0].y
                    
                    if current_wrist_y < prev_wrist_y - SCROLL_THRESHOLD:
                        mouse.scroll(0, scroll_speed)
                        prev_wrist_y = current_wrist_y
                        print("Scrolling Up!")
                   
                    elif current_wrist_y > prev_wrist_y + SCROLL_THRESHOLD:
                        mouse.scroll(0, -scroll_speed)
                        prev_wrist_y = current_wrist_y
                        print("Scrolling Down!")
            else:
                if scrolling_mode:
                    print("Exiting Scrolling Mode")
                scrolling_mode = False

            if pinky_face is not None and ring_face is not None:
                cam_width, cam_height = image.shape[1], image.shape[0]

                ring_tip = hand_landmarks.landmark[16]
                ring_pos = (int(ring_tip.x * cam_width - pinky_face.shape[1]/2), int(ring_tip.y * cam_height - pinky_face.shape[0]/2))
                ring_face_rgb = ring_face[:, :, :3]
                ring_alpha = ring_face[:, :, 3] / 255.0
                overlay_image_alpha(image, ring_face_rgb, ring_pos, ring_alpha)

                pinky_tip = hand_landmarks.landmark[20]
                pinky_pos = (int(pinky_tip.x * cam_width - ring_face.shape[1]/2), int(pinky_tip.y * cam_height - ring_face.shape[0]/2))
                pinky_face_rgb = pinky_face[:, :, :3]
                pinky_alpha = pinky_face[:, :, 3] / 255.0
                overlay_image_alpha(image, pinky_face_rgb, pinky_pos, pinky_alpha)

    cv2.imshow('Hand Tracking Mouse', image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()