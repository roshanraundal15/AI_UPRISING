import os
import cv2
from pyzbar.pyzbar import decode
import time
import pytesseract
from ultralytics import YOLO
import numpy as np

# -------------------- CONFIG --------------------
os.environ["PYZBAR_DONT_PRINT_WARNINGS"] = "1"
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Sample dataset
dataset = {
    '22102043': {'name': 'Rahul Sharma', 'vehicle_id': 'MH12AB1234', 'photo': 'img1.jpg'}
}

url = "http://192.168.0.115:8080/video"
model = YOLO("yolov8n.pt")  # YOLOv8 Nano for vehicle detection

COOLDOWN_ID = 30
VEHICLE_WAIT = 10  # seconds before checking for vehicle
FACE_WAIT = 5      # seconds after vehicle detection before starting face recognition

last_scanned_time = {}
verified_moodle_id = None
vehicle_verified = False
vehicle_wait_start = None
face_wait_start = None
moodle_verified_text = ""
vehicle_status_text = ""
face_status_text = ""
plate_checked = False
face_checked = False

cap = cv2.VideoCapture(url)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# -------------------- FACE RECOGNIZER SETUP --------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Prepare training data
face_samples = []
face_labels = []

for moodle_id, data in dataset.items():
    img = cv2.imread(data['photo'], cv2.IMREAD_GRAYSCALE)
    faces = face_cascade.detectMultiScale(img, 1.1, 4)
    for (x, y, w, h) in faces:
        face_samples.append(img[y:y+h, x:x+w])
        face_labels.append(int(moodle_id[-4:]))  # Use last 4 digits as label

if face_samples:
    recognizer.train(face_samples, np.array(face_labels))
else:
    print("No faces found in dataset images!")

# -------------------- FUNCTIONS --------------------
def extract_plate(vehicle_crop):
    gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(gray, 30, 200)
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    plate = None
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.018 * peri, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            if w > h:
                plate = vehicle_crop[y:y+h, x:x+w]
                break
    return plate

def verify_face(frame, moodle_id):
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, 1.1, 4)
    if len(faces) == 0:
        return False

    for (x, y, w, h) in faces:
        face_roi = gray_frame[y:y+h, x:x+w]
        label, confidence = recognizer.predict(face_roi)
        target_label = int(moodle_id[-4:])
        if label == target_label and confidence < 70:  # lower confidence = better match
            return True
    return False

# -------------------- MAIN LOOP --------------------
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    barcodes = decode(gray)

    # --- Moodle ID scanning ---
    for barcode in barcodes:
        (x, y, w, h) = barcode.rect
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        moodle_id = barcode.data.decode('utf-8')
        cv2.putText(frame, moodle_id, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        current_time = time.time()
        if moodle_id not in last_scanned_time or current_time - last_scanned_time[moodle_id] > COOLDOWN_ID:
            if moodle_id in dataset:
                verified_moodle_id = moodle_id
                vehicle_verified = False
                face_checked = False
                vehicle_wait_start = current_time
                face_wait_start = None
                moodle_verified_text = f"✅ ID VERIFIED: {moodle_id}"
                vehicle_status_text = "⏳ Checking for vehicle/plate..."
                plate_checked = False
                print(moodle_verified_text)
            else:
                verified_moodle_id = None
                vehicle_verified = False
                face_checked = False
                vehicle_wait_start = None
                moodle_verified_text = "❌ ID VERIFICATION FAILED"
                vehicle_status_text = ""
                plate_checked = False
                print(moodle_verified_text)
            last_scanned_time[moodle_id] = current_time

    # Display ID status
    if moodle_verified_text:
        cv2.putText(frame, moodle_verified_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # --- Vehicle detection after wait ---
    if verified_moodle_id and not vehicle_verified and not plate_checked:
        if vehicle_wait_start and (time.time() - vehicle_wait_start >= VEHICLE_WAIT):
            results = model.predict(frame, imgsz=640, conf=0.3)
            vehicle_found = False

            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    label = model.names[cls]
                    if label in ["car", "motorbike", "truck", "bus"]:
                        vehicle_found = True
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        vehicle_crop = frame[y1:y2, x1:x2]
                        plate_crop = extract_plate(vehicle_crop)

                        if plate_crop is not None:
                            plate_gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                            plate_text = pytesseract.image_to_string(
                                plate_gray, config='--psm 8').strip().replace(" ", "")
                            registered_plate = dataset[verified_moodle_id]['vehicle_id']

                            if plate_text.upper() == registered_plate.upper():
                                vehicle_status_text = f"✅ VEHICLE VERIFIED for Moodle ID {verified_moodle_id}"
                            else:
                                vehicle_status_text = f"❌ VEHICLE NOT VERIFIED. TRY AGAIN."
                        else:
                            vehicle_status_text = f"❌ Could not detect plate. TRY AGAIN."

                        plate_checked = True
                        vehicle_verified = True
                        face_wait_start = time.time()  # start face wait timer
                        print(vehicle_status_text)
                        break
                if plate_checked:
                    break

            if not vehicle_found and not plate_checked:
                vehicle_status_text = "🚶 No vehicle detected. Proceed to Face Recognition step."
                plate_checked = True
                vehicle_verified = True
                face_wait_start = time.time()
                print(vehicle_status_text)

    # Display vehicle status
    if vehicle_status_text:
        cv2.putText(frame, vehicle_status_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # --- Face Recognition after VEHICLE_WAIT + FACE_WAIT ---
    if verified_moodle_id and vehicle_verified and not face_checked and face_wait_start:
        if time.time() - face_wait_start >= FACE_WAIT:
            face_verified = verify_face(frame, verified_moodle_id)
            if face_verified:
                face_status_text = f"✅ FACE VERIFIED for Moodle ID {verified_moodle_id}"
            else:
                face_status_text = f"❌ FACE NOT VERIFIED. TRY AGAIN"

            face_checked = True
            print(face_status_text)

    # Display face status
    if face_status_text:
        cv2.putText(frame, face_status_text, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Show video
    cv2.imshow("Campus Access System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()