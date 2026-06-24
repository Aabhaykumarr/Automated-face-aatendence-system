#main function
import cv2
from ultralytics import YOLO
import config

from utils.face_recognition import load_dataset, recognize_face
from utils.liveness import check_liveness
from utils.attendance_manager import mark_attendance, export_csv, close_database


# Load YOLO face detection model
model = YOLO(config.YOLO_MODEL_PATH)

# Start webcam / CCTV
cap = cv2.VideoCapture(config.CAMERA_SOURCE)

print("Loading student dataset...")
load_dataset()
print("System started...")


while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame not received")
        break


    # Detect faces
    results = model(frame, conf=0.5, verbose=False)


    for result in results:

        boxes = result.boxes.xyxy.cpu().numpy()

        for box in boxes:

            x1, y1, x2, y2 = map(int, box)

            # Safe cropping
            h, w, _ = frame.shape
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue


            # Face recognition
            person = recognize_face(face)

            # Draw face box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)


            if person is not None:

                # Liveness check
                alive = check_liveness(person, (x1,y1,x2,y2))

                if alive:

                    # Mark attendance
                    marked = mark_attendance(person)

                    label = person

                    if marked:
                        label = person + " (Present)"

                else:
                    label = person + " (Move)"

                cv2.putText(
                    frame,
                    label,
                    (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "Unknown",
                    (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,0,255),
                    2
                )


    # Show camera window
    cv2.imshow("Face Attendance System", frame)

    key = cv2.waitKey(1) & 0xFF

    # Press ESC to exit
    if key == 27:
        break


# Export CSV when closing system
export_csv()

cap.release()
cv2.destroyAllWindows()
close_database()

print("System closed successfully")