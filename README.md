# 🛡️ NextGen Sentinels

An advanced AI-powered surveillance system designed for real-time object detection, face mask compliance, and social distancing monitoring using computer vision and deep learning.

---

## 📌 Description

**NextGen Sentinels** is an intelligent security and public safety system that leverages AI to monitor environments in real-time through cameras.

- 🎯 **Object Detection**: Detects 80+ objects using YOLOv3 trained on COCO dataset.
- 😷 **Mask Detection**: Identifies whether a person is wearing a mask or not using a custom CNN model.
- 📏 **Social Distancing Monitoring**: Calculates distance between individuals and flags violations.
- 📡 **Live Camera Integration**: Supports IP Webcam / CCTV stream input.
- ⚡ **Real-Time Processing**: Fast and efficient detection using OpenCV DNN module.
- 🔴🟢 **Visual Alerts**: Color-coded bounding boxes for quick understanding.

---

## 🧠 Tech Stack

- **Programming Language**: Python
- **Computer Vision**: OpenCV (cv2)
- **Deep Learning**: TensorFlow / Keras
- **Object Detection Model**: YOLOv3 (COCO Dataset)
- **Mask Detection Model**: Custom trained CNN (`mask_detector_model.h5`)
- **Streaming**: IP Webcam / Local Camera

---

## ▶️ How to Run

### 1. Install Dependencies

```bash
pip install opencv-python numpy tensorflow
```

### 2. Update Camera Source

In `integratedobjectdetection.py`, update the camera source. You can use an IP camera URL:

```python
ip_camera_url = 'http://YOUR_IP:8080/video'
```

OR use your local webcam:

```python
cap = cv2.VideoCapture(0)
```

### 3. Run the Project

```bash
python integratedobjectdetection.py
```

---

## ⚙️ Features Explained

### 🧍 Person Detection
Uses YOLOv3 to detect humans in real-time within the video stream.

### 😷 Mask Detection
1. Crops the detected person's face/region.
2. Passes it to the custom CNN model (`mask_detector_model.h5`).
3. Outputs visual feedback:
   - ✅ **Mask** (Green)
   - ❌ **No Mask** (Red)

### 📏 Social Distancing
Calculates the Euclidean distance between detected individuals and displays a warning if the threshold is violated.

---

## 📊 Future Enhancements

- 🚀 **Cloud Deployment**: Host the system on AWS / Azure for remote monitoring.
- 📱 **Mobile App Integration**: Real-time notifications on mobile devices.
- 🧠 **Face Recognition**: Identify specific individuals for enhanced security.
- 📈 **Analytics Dashboard**: Visualize data using React and interactive charts.
- 🔔 **Real-Time Alerts**: Automated SMS or email notifications for violations.

---

## 👨‍💻 Developed By

### **Mann Prajapati**
*MERN Stack Developer & AI Engineer*

**NextGen Sentinels** is designed and developed by **Mann Prajapati**, who is focused on building intelligent AI-powered systems that enhance public safety and automation.

#### **Connect with Me:**

- **Instagram**: [mannprajapati.ai](https://www.instagram.com/mannprajapati.ai/)
- **LinkedIn**: [prajapatimann2502](https://www.linkedin.com/in/prajapatimann2502)
- **GitHub**: [MannPrajapati-Git](https://github.com/MannPrajapati-Git)

---

© 2026 **NextGen Sentinels** • Designed & Developed by **Mann Prajapati**
