import cv2
import numpy as np

cap = cv2.VideoCapture(0)
canvas = None

lower_color = np.array([100, 150, 0])
upper_color = np.array([140, 255, 255])

prev_x, prev_y = 0, 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  
    if canvas is None:
        canvas = np.zeros_like(frame)      

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_color, upper_color)

    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours and len(contours) > 0:
        
        c = max(contours, key=cv2.contourArea)
        ((x, y), radius) = cv2.minEnclosingCircle(c)
        M = cv2.moments(c)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            cv2.circle(frame, (cx, cy), int(radius), (0, 255, 0), 2)

            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = cx, cy
            else:
                cv2.line(canvas, (prev_x, prev_y), (cx, cy), (255, 0, 0), 5)
                prev_x, prev_y = cx, cy
        else:
            prev_x, prev_y = 0, 0
    else:
        prev_x, prev_y = 0, 0

    combined = cv2.add(frame, canvas)

    cv2.imshow("Mask", mask)
    cv2.imshow("Canvas", canvas)
    cv2.imshow("Virtual Whiteboard", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):  
        break
    elif key == ord("c"):  
        canvas = None

cap.release()
cv2.destroyAllWindows()