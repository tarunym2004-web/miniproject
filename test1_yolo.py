from ultralytics import YOLO
import cv2

model = YOLO('yolov8n.pt')
results = model('D:/project/ambulance_detection_project/data/ambulance_images/test/images/A3_jpg.rf.74a6dbee48f15190dd97217f77740454.jpg')  # your path

r = results[0]

# Print class indices, confidences, and convert to names
if r.boxes is not None and len(r.boxes) > 0:
    for i, box in enumerate(r.boxes):
        cls_id = int(box.cls[0])            # class index
        conf   = float(box.conf[0])         # confidence
        name   = model.names[cls_id]        # human name
        print(f"Box {i}: class_id={cls_id}, name={name}, conf={conf:.3f}, xyxy={box.xyxy[0].tolist()}")
else:
    print("No boxes detected.")
