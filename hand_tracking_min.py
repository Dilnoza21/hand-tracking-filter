import cv2
import mediapipe as mp
import time

cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

previousTime = 0
currentTime = 0


while True:
  success, img = cap.read()
  if not success or img is None:
    print("Failed to grab frame from camera.")
    break

  imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
  results = hands.process(imgRGB)
  # print(results.multi_hand_landmarks)

  if results.multi_hand_landmarks:
    for handLms in results.multi_hand_landmarks:
      for id, lm in enumerate(handLms.landmark):
        # print(id, lm)
        height, weight, channel = img.shape
        cx, cy = int(lm.x*weight), int(lm.y*height)
        print(id, cx, cy)
        # if id == 0:
        #   cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)


      mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

  currentTime = time.time()
  fbs = 1 / (currentTime - previousTime)
  previousTime = currentTime

  cv2.putText(img, str(int(fbs)), (10, 70), cv2.FONT_HERSHEY_DUPLEX, 3, (255, 0, 255), 2)

  cv2.imshow("Image", img)
  key = cv2.waitKey(1) & 0xFF
  # stop on q / Esc, or when the window's X button is clicked
  if key in (ord("q"), 27) or cv2.getWindowProperty("Image", cv2.WND_PROP_VISIBLE) < 1:
    break

cap.release()
cv2.destroyAllWindows()