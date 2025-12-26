import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from math import hypot
import screen_brightness_control as sbc
from pycaw.pycaw import AudioUtilities

# ================= SCREEN =================
screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = False

# ================= VOLUME =================
volume = AudioUtilities.GetSpeakers().EndpointVolume
minVol, maxVol = volume.GetVolumeRange()[:2]

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# ================= STATE =================
prev_x, prev_y = 0, 0
smooth = 6

mode = 0
mode_names = ["MOUSE", "MEDIA", "WINDOW"]

last_click = 0
double_gap = 0.35
pinch_start = None
dragging = False

print("""
AURA-OS (GESTURE ONLY)
☝️ Index finger → Move mouse
🤏 Pinch → Click / Drag
✋ Open palm → Scroll
👉 Move right/left → Volume & Brightness (Media Mode)
✋ Swipe → Window control
Press Q to quit
""")

# ================= MAIN LOOP =================
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        lm = hand.landmark

        index = lm[8]
        thumb = lm[4]
        middle = lm[12]
        wrist = lm[0]

        ix, iy = int(index.x * w), int(index.y * h)
        tx, ty = int(thumb.x * w), int(thumb.y * h)
        mx, my = int(middle.x * w), int(middle.y * h)
        wx, wy = int(wrist.x * w), int(wrist.y * h)

        pinch = hypot(ix - tx, iy - ty)
        palm_open = hypot(ix - mx, iy - my) > 70
        fist = hypot(ix - wx, iy - wy) < 60

        # ===== MODE SWITCH (FIST) =====
        if fist:
            mode = (mode + 1) % 3
            time.sleep(0.6)

        # ===== CURSOR MOVEMENT =====
        mouse_x = np.interp(index.x, [0.15, 0.85], [0, screen_w])
        mouse_y = np.interp(index.y, [0.15, 0.85], [0, screen_h])

        curr_x = prev_x + (mouse_x - prev_x) / smooth
        curr_y = prev_y + (mouse_y - prev_y) / smooth
        pyautogui.moveTo(curr_x, curr_y)
        prev_x, prev_y = curr_x, curr_y

        # ================= MOUSE MODE =================
        if mode == 0:
            if pinch < 35:
                if pinch_start is None:
                    pinch_start = time.time()
                elif time.time() - pinch_start > 0.4 and not dragging:
                    pyautogui.mouseDown()
                    dragging = True
            else:
                if pinch_start:
                    if dragging:
                        pyautogui.mouseUp()
                        dragging = False
                    else:
                        now = time.time()
                        if now - last_click < double_gap:
                            pyautogui.doubleClick()
                        else:
                            pyautogui.click()
                        last_click = now
                    pinch_start = None

            if palm_open:
                pyautogui.scroll(int(np.interp(iy, [0, h], [6, -6])))

        # ================= MEDIA MODE =================
        elif mode == 1:
            percent = int(np.interp(ix, [0, w], [0, 100]))
            volume.SetMasterVolumeLevel(
                np.interp(percent, [0, 100], [minVol, maxVol]), None
            )
            sbc.set_brightness(percent)

        # ================= WINDOW MODE =================
        elif mode == 2:
            if palm_open and iy < h // 3:
                pyautogui.hotkey("win", "up")
            elif palm_open and iy > h * 2 // 3:
                pyautogui.hotkey("win", "down")
            elif palm_open and ix < w // 3:
                pyautogui.hotkey("alt", "tab")

    # ===== HUD =====
    cv2.putText(frame, f"MODE: {mode_names[mode]}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("AURA-OS | Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
