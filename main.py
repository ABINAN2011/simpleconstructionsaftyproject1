from ultralytics import YOLO
import cv2
import cvzone
import math 

cap =cv2.VideoCapture("video\\ppe1.mp4")
cap.set(3, 1280)
cap.set(4, 720)
model =YOLO("best.pt")

classnames = ['boots', 'glasses', 'gloves', 'helmet', 'vest']
mycolor =(0,0,255)

while True:
    success,vid=cap.read()

    result =model(vid,stream=True)

    for r in result:
        boxes =r.boxes
        for box in boxes:
            x1,y1,x2,y2 = box.xyxy[0]
            x1,y1,x2,y2 =int(x1),int(y1),int(x2),int(y2)
            #cv2.rectangle(vid,(x1,y1),(x2,y2),(255,0,255),3)
            w,h=x2-x1,y2-y1
            #cvzone.cornerRect(vid,(x1,y1,w,h))
            conf =math.ceil((box.conf[0]*100))/100
            cls =int(box.cls[0])
            currentclass =classnames[cls]
            print(currentclass)
            if conf > 0.5:
                if currentclass=='boots'or currentclass=='gloves'or currentclass=='helmet':
                    mycolor =(255,0,0)
                elif currentclass =='vest' or currentclass=='glasses':
                    mycolor =(0,255,0)
                else:
                    mycolor =(0,0,255)
                cvzone.putTextRect(vid, f'{classnames[cls]} {conf}',(max(0, x1), max(35, y1)), scale=1, thickness=1,colorB=mycolor,colorT=(255,255,255),colorR=mycolor, offset=5)
                cv2.rectangle(vid, (x1, y1), (x2, y2), mycolor, 3)
             
    if not success:
        print("failed capture...")
        break
    cv2.imshow("video",vid)
    if cv2.waitKey(100) & 0xFF == ord('q'):
        print("exiting the video capture...")
        break

cap.release()
cap.destroy



