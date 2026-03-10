# Traffic Sign Detection

A robust computer vision and deep learning project designed to automatically detect, localize, and classify traffic signs from images and video streams. 

---

## Overall (Project Overview)

**Traffic Sign Detection** is an advanced AI-driven solution built to tackle a critical component of modern intelligent transportation systems and autonomous driving architectures. By leveraging state-of-the-art deep learning object detection models, this system can process visual data to instantly recognize road signs and understand their specific semantic meanings.

**Core Objectives and System Capabilities:**
1. **Accurate Localization & Classification:** The system performs a dual-task operation. First, it scans the visual input to locate where a traffic sign is (bounding box regression), and second, it classifies the sign into predefined categories (e.g., Speed Limit, Stop, Yield, No Entry, Warning).
2. **Real-Time Inference:** Optimized for high-speed processing, the model is structured to minimize latency. This makes it suitable for real-world applications where milliseconds matter, such as Advanced Driver Assistance Systems (ADAS) or dashboard camera integration.
3. **Environmental Robustness:** Traffic signs are often subject to motion blur, poor lighting, bad weather (rain/fog), or partial occlusions. The model is trained and augmented to maintain high confidence and accuracy across these challenging real-world conditions.
4. **Scalable AI Architecture:** Built entirely in Python, the project is structured to allow easy swapping of underlying neural network architectures (such as YOLO, Faster R-CNN, or custom CNNs) and straightforward integration of new custom datasets for retraining.

---

## Repository Structure

A typical layout of the project directories to keep the code, data, and models organized:

```text
sign-traffic-detect/
├── data/              # Contains training/testing images and annotation files (e.g., YOLO format or XML)
├── models/            # Saved model weights (e.g., .pt, .h5, or .onnx files)
├── src/               # Core Python scripts (data preprocessing, model definition, utilities)
├── runs/              # Output directory for training logs, metrics, and inference results
├── main.py            # Main entry point for running inference on new images/videos
├── train.py           # Script to initiate the model training process
├── requirements.txt   # List of Python dependencies
└── README.md          # Project documentation (this file)

```

---

## Tech Stack

* **Programming Language:** Python 3.x
* **Computer Vision:** OpenCV (`cv2`)
* **Deep Learning Framework:** PyTorch / TensorFlow (Adjust based on your specific implementation, e.g., Ultralytics YOLO)
* **Data Manipulation:** NumPy, Pandas, Matplotlib
* **Development Environment:** Fully compatible and optimized for Linux environments, specifically Ubuntu 24.04 LTS.

---

## Installation & Setup

Follow these instructions to set up the development environment and run the project locally.

### Step 1: Clone the Repository

Open your terminal and clone the source code:

```bash
git clone [https://github.com/vinhhbui/sign-traffic-detect.git](https://github.com/vinhhbui/sign-traffic-detect.git)
cd sign-traffic-detect

```

### Step 2: Set Up a Virtual Environment (Recommended)

It is best practice to use a virtual environment to manage dependencies:

```bash
python3 -m venv venv
source venv/bin/activate

```

### Step 3: Install Dependencies

Install all required Python packages using `pip`:

```bash
pip install --upgrade pip
pip install -r requirements.txt

```

### Step 4: Download Pre-trained Weights (Optional)

If you have pre-trained model weights (e.g., `best.pt`), place them inside the `models/` directory.

### Step 5: Run Inference

Test the model on a sample image or video by executing the main script:

```bash
# Example for running detection on a specific image
python main.py --source data/sample_image.jpg --weights models/best.pt

# Example for running detection on a video stream or webcam
python main.py --source 0 --weights models/best.pt

```

---

## Training the Model

If you wish to retrain the model on a new dataset, ensure your data is properly formatted and configured in the `data/` directory. Then, initiate training:

```bash
python train.py --data data/dataset.yaml --epochs 50 --batch-size 16

```

*(Check the terminal output or the `runs/` folder to monitor training metrics like mAP, Loss, and Precision/Recall).*

---
*If you encounter any issues with missing dependencies or model configurations, please open an **Issue** on this repository.*
