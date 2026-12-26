# HackNova

A campus gate check that runs on live video. It reads a student's QR code, checks the vehicle's number plate, then matches the face.

## How it works

1. **ID:** reads the student's ID from a QR code and looks it up.
2. **Vehicle:** finds a car, motorbike, bus or truck with YOLOv8, reads the plate with Tesseract OCR, and compares it with the registered vehicle. If there is no vehicle, the person is treated as a pedestrian.
3. **Face:** matches the face against the registered photo with OpenCV's LBPH recogniser.

The result of each step is shown on the video.

## Built with

Python, OpenCV, YOLOv8 (Ultralytics), Tesseract OCR, pyzbar

## Run it locally

You need Python, a camera and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract).

```bash
git clone https://github.com/roshanraundal15/HackNova_ML.git
cd HackNova_ML
pip install opencv-contrib-python pyzbar pytesseract ultralytics numpy
```

Then change these lines in `main.py`:

| Setting | What to set |
| --- | --- |
| `tesseract_cmd` | Where Tesseract is installed |
| `url` | `0` for a webcam, or your IP camera's address |
| `dataset` | Each person's ID, name, vehicle number and photo |

```bash
python main.py
```

Press `q` to quit.

Timing is also set in `main.py`: `COOLDOWN_ID` (30 seconds before the same QR code is read again), `VEHICLE_WAIT` (10 seconds) and `FACE_WAIT` (5 seconds).

## Known gaps

- This is a proof of concept with one sample person stored in the code.
- LBPH matching from a single photo is not strong enough for real security.
- `facenet_keras.h5` is in the repository but the code does not use it.
