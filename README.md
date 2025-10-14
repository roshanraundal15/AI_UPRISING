🚀 HackNova – Multi-Factor Campus Access Control System

A real-time, multi-factor authentication system for campus entry, combining QR code scanning 📱, vehicle detection 🚗, license plate recognition 🔢, and face verification 🧑‍💻 to ensure secure and efficient access control.

📑 Table of Contents

Overview

✨ Features

🔄 System Flow

💻 Installation

⚙️ Configuration

▶️ Usage

📦 Dependencies

📜 License

🧐 Overview

HackNova is a proof-of-concept automated security checkpoint system. It sequentially verifies:

🆔 ID Verification: Scans Moodle ID via QR code.

🚘 Vehicle Verification: Detects the user’s vehicle, extracts license plate, and checks against the database.

🧑‍🤝‍🧑 Face Verification: Confirms the user’s identity with pre-trained face images.

✅ All steps display real-time feedback on the video feed, ensuring smooth access control.

✨ Features

📱 QR Code Scanning: Instantly reads Moodle IDs using pyzbar.

🚗 Vehicle Detection: YOLOv8n detects cars, motorbikes, trucks, and buses.

🔢 License Plate Recognition: Extracts plates and uses OCR (pytesseract) to read numbers.

🧑‍💻 Face Recognition: OpenCV’s LBPH Face Recognizer for efficient verification.

⏱️ Cooldown Mechanism: Prevents repeated scans of the same QR code.

⚡ Real-time Processing: All steps run on live video feed with on-screen status updates.

🔄 System Flow

Scan QR Code: User presents Moodle ID.

ID Verified ✅: System confirms user exists → proceed.

ID Invalid ❌: Error message → process resets.

Wait for Vehicle 🚘: Delay to allow user to position vehicle.

Vehicle Detection:

Vehicle Found: Extract and read plate → compare with registered vehicle.

No Vehicle: Assume pedestrian → skip to face verification.

Wait for Face 🧑‍💻: Short delay after vehicle check.

Face Verification: Match user’s face against dataset.

Final Status: Display success ✅ or failure ❌ for each step.

💻 Installation
1️⃣ Clone the Repository
git clone https://your-repository-url.git
cd HackNova

2️⃣ Install Tesseract OCR

Windows: Download
 and note the installation path (e.g., C:\Program Files\Tesseract-OCR)

Linux:

sudo apt update
sudo apt install tesseract-ocr


macOS:

brew install tesseract


⚠️ Update path in main.py:

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

3️⃣ Setup Python Environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

4️⃣ Install Dependencies
pip install -r requirements.txt

5️⃣ Download YOLOv8 Model

ultralytics automatically downloads yolov8n.pt on first run.

Manual download: YOLOv8 repository
.

6️⃣ Prepare Dataset

Add user photos in project directory (img1.jpg, img2.png, etc.)

Update dataset in main.py:

dataset = {
    '22102043': {'name': 'Rahul Sharma', 'vehicle_id': 'MH12AB1234', 'photo': 'img1.jpg'},
    '22102055': {'name': 'Priya Singh', 'vehicle_id': 'MH04CD5678', 'photo': 'priya.png'},
    # More users...
}

⚙️ Configuration

url: Video source (0 for local webcam, IP camera URL otherwise)

COOLDOWN_ID: Seconds before same QR code can be scanned again (default: 30)

VEHICLE_WAIT: Delay before vehicle detection (default: 10s)

FACE_WAIT: Delay before face recognition (default: 5s)

▶️ Usage
python main.py


Window titled "Campus Access System" opens.

Displays live feed and verification status.

Press q to quit.

📦 Dependencies

opencv-python

opencv-contrib-python

pyzbar

pytesseract

ultralytics

numpy
