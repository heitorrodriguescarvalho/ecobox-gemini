import cv2
import time

CAM_INDEX = 0
WIDTH, HEIGHT = 320, 240
BG_LEARN_ALPHA = 0.02
THRESH = 25
MIN_AREA = 1500
DEBOUNCE_FRAMES = 10

cap = cv2.VideoCapture("/dev/video2")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
time.sleep(0.5)

bg = None
consecutive = 0

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    if bg is None:
        bg = gray.astype("float")
        continue

    cv2.accumulateWeighted(gray, bg, BG_LEARN_ALPHA)
    bg_frame = cv2.convertScaleAbs(bg)

    diff = cv2.absdiff(gray, bg_frame)
    _, th = cv2.threshold(diff, THRESH, 255, cv2.THRESH_BINARY)
    th = cv2.dilate(th, None, iterations=2)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    max_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area > max_area:
            max_area = area

    if max_area >= MIN_AREA:
        consecutive += 1
    else:
        consecutive = 0

    if consecutive >= DEBOUNCE_FRAMES:
        print("Tem um objeto")
