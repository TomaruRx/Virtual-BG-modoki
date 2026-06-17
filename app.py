import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11n-seg.pt")

bg_list = "test-image01.jpg,test-image02.jpg".split(",")
bg = cv2.imread("bgimage/" + bg_list[0])

cap = cv2.VideoCapture(0)

ret, frame = cap.read()
if ret:
    h, w, _ = frame.shape
    bg = cv2.resize(bg, (w, h))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, verbose=False)
    result = results[0]

    mask = np.zeros((h, w), np.uint8)

    if result.masks is not None:
        max_area = 0
        best_mask = None

        for i, m in enumerate(result.masks.data):
            class_id = int(result.boxes.cls[i])
            
            if class_id == 0: # id 0 = person
                area = m.sum().item() 
                
                if area > max_area:
                    max_area = area
                    best_mask = m

        if best_mask is not None:
            m_np = best_mask.cpu().numpy()
            mask = cv2.resize(m_np, (w, h)).astype(np.uint8) * 255

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask = cv2.erode(mask, kernel, iterations=1)

    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    output = np.where(mask_3ch > 0, frame, bg)

    cv2.imshow("BG-Replace", output)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()