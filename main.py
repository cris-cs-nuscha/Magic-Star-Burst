
import cv2
import mediapipe as mp
import numpy as np
import random
import math

# =====================================
# 1. INITIALIZE HAND TRACKING
# =====================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =====================================
# 2. OPEN CAMERA
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    hands.close()
    exit()

window_name = "MAGIC STAR BURST"
cv2.namedWindow(window_name)

# =====================================
# 3. STAR PARTICLES
# =====================================

star_particles = []
burst_cooldown = 0

# =====================================
# 4. FINGER DETECTION
# =====================================

def fingers_up(hand_landmarks):

    lm = hand_landmarks.landmark
    fingers = []

    # Thumb detection
    if abs(lm[4].x - lm[3].x) > 0.04:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other four fingers
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):

        if lm[tip].y < lm[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers

# =====================================
# 5. DRAW STAR
# =====================================

def draw_star(image, x, y, size, color):

    points = []

    for i in range(10):

        angle = math.pi * i / 5 - math.pi / 2

        radius = size if i % 2 == 0 else size * 0.45

        px = int(x + radius * math.cos(angle))
        py = int(y + radius * math.sin(angle))

        points.append([px, py])

    points = np.array(points, np.int32)

    cv2.fillPoly(image, [points], color)

# =====================================
# 6. CREATE STAR BURST
# =====================================

def create_star_burst(x, y):

    for i in range(8):

        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(3, 8)

        star_particles.append({
            "x": float(x),
            "y": float(y),
            "vx": math.cos(angle) * speed,
            "vy": math.sin(angle) * speed,
            "size": random.randint(8, 18),
            "life": 40
        })

# =====================================
# 7. UPDATE STAR PARTICLES
# =====================================

def update_star_particles(frame):

    for star in star_particles[:]:

        star["x"] += star["vx"]
        star["y"] += star["vy"]
        star["life"] -= 1

        draw_star(
            frame,
            int(star["x"]),
            int(star["y"]),
            star["size"],
            (0, 215, 255)
        )

        if star["life"] <= 0:
            star_particles.remove(star)

# =====================================
# 8. MAIN LOOP
# =====================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        if burst_cooldown > 0:
            burst_cooldown -= 1

        # HAND DETECTION
        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                lm = hand_landmarks.landmark

                palm_x = int(lm[9].x * width)
                palm_y = int(lm[9].y * height)

                finger_status = fingers_up(hand_landmarks)

                # SHOW FINGER STATUS
                cv2.putText(
                    frame,
                    "Fingers: " + str(finger_status),
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2
                )

                # DRAW HAND LANDMARKS
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # OPEN HAND = CREATE STARS
                if finger_status == [1, 1, 1, 1, 1]:

                    if burst_cooldown <= 0:

                        create_star_burst(palm_x, palm_y)
                        burst_cooldown = 5

                    cv2.putText(
                        frame,
                        "OPEN HAND DETECTED!",
                        (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

        # UPDATE STARS
        update_star_particles(frame)

        # SHOW CAMERA
        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()
