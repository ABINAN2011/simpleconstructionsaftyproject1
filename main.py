import cv2
import cvzone
import math
from ultralytics import YOLO


model = YOLO("best.pt")


CLASS_NAMES = ['boots', 'glasses', 'gloves', 'helmet', 'vest']


def process_frame(frame):
    """
    Process a single video frame and perform PPE detection.
    Draws bounding boxes and labels.
    Throws alert if helmet or vest is missing.
    """
    results = model(frame, stream=True)

    detected_items = set()  

    for r in results:
        for box in r.boxes:
  
            x1, y1, x2, y2 = map(int, box.xyxy[0])


            conf = math.ceil(box.conf[0] * 100) / 100
            cls = int(box.cls[0])
            current_class = CLASS_NAMES[cls]

    
            if conf > 0.5:
                detected_items.add(current_class)

                if current_class in ['boots', 'gloves', 'helmet']:
                    color = (255, 0, 0)  # Blue
                elif current_class in ['vest', 'glasses']:
                    color = (0, 255, 0)  # Green
                else:
                    color = (0, 0, 255)  # Red

             
                cvzone.putTextRect(
                    frame,
                    f'{current_class} {conf}',
                    (max(0, x1), max(35, y1)),
                    scale=1,
                    thickness=1,
                    colorB=color,
                    colorT=(255, 255, 255),
                    colorR=color,
                    offset=5
                )


                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)


    if "helmet" not in detected_items or "vest" not in detected_items:
        cvzone.putTextRect(
            frame,
            "ALERT...",
            (50, 50),
            scale=2,
            thickness=2,
            colorB=(0, 0, 255),
            colorT=(255, 255, 255),
            colorR=(0, 0, 255),
            offset=10
        )

    return frame
