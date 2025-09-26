
# Object Detection

This project implements real-time and offline object detection using deep learning models like **YOLOv8** and **MobileNet SSD**.

## 🚀 Features
- Live video object detection (`live_analysis.py`)
- Video file object detection (`video_analysis.py`)
- Image-based object detection (`main.py`)
- Pre-trained models included (`yolov8n.pt`, `MobileNetSSD`)

## 📂 Project Structure
```
Object Detection/
├── models/
│   ├── MobileNetSSD_deploy.caffemodel
│   └── MobileNetSSD_deploy.prototxt.txt
├── *.jpg                # Sample images
├── main.py              # Image object detection
├── main1.py             # Additional script
├── live_analysis.py     # Live camera detection
├── video_analysis.py    # Video file detection
├── kinetics_labels.txt  # Class labels
├── yolov8n.pt           # YOLOv8 pre-trained model
├── package.json
└── package-lock.json
```

## ⚙️ Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/object-detection.git
   cd object-detection
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Install Node.js dependencies (if needed):
   ```bash
   npm install
   ```

## ▶️ Usage

- **Run image detection**
  ```bash
  python main.py
  ```

- **Run live camera detection**
  ```bash
  python live_analysis.py
  ```

- **Run video file detection**
  ```bash
  python video_analysis.py
  ```

## 📌 Future Improvements
- Support for custom datasets
- Integration with cloud-based inference
- Improved visualization

## 📜 License
This project is licensed under the MIT License.
