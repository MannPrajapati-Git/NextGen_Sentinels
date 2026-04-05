import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load YOLO model
coco_names = 'coco.names'  # Path to coco.names
yolo_cfg = 'yolov3.cfg'     # Path to yolov3.cfg
yolo_weights = 'yolov3.weights'  # Path to yolov3.weights

# Load YOLO network
net = cv2.dnn.readNet(yolo_weights, yolo_cfg)
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# Load class labels
with open(coco_names, 'r') as f:
    classes = [line.strip() for line in f.readlines()]

# Load pre-trained mask detection model
mask_model_path = 'mask_detector_model.h5'
mask_model = load_model(mask_model_path)

# Label mapping for mask detection
LABELS = {0: 'Mask', 1: 'No Mask'}

# Connect to the IP webcam stream or local camera
ip_camera_url = 'http://192.0.0.4:8080/video'
cap = cv2.VideoCapture(ip_camera_url)

# Parameters
mask_threshold = 0.5  # Confidence threshold for mask detection
social_distance_threshold = 100  # Minimum distance in pixels for social distancing

# Function to calculate distance between two points
def calculate_distance(x1, y1, x2, y2):
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Get the height, width, and channels of the frame
    height, width, channels = frame.shape

    # Convert the frame to a blob and pass it through the YOLO network
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    # Initialize lists for detected objects
    class_ids = []
    confidences = []
    boxes = []
    person_boxes = []

    # Process each detection
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:  # Confidence threshold for YOLO
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Apply non-maxima suppression to reduce overlapping boxes
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    # Mask detection and object labeling
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = confidences[i]

            # Highlight humans for mask detection and social distancing
            if label == "person":
                person_boxes.append((x, y, w, h))

                # Extract ROI for mask detection
                person_roi = frame[y:y+h, x:x+w]
                if person_roi.size > 0:
                    person_roi = cv2.resize(person_roi, (224, 224))  # Resize for mask model
                    person_roi = person_roi / 255.0  # Normalize
                    person_roi = np.expand_dims(person_roi, axis=0)

                    # Predict mask status
                    mask_prediction = mask_model.predict(person_roi)
                    mask_label = np.argmax(mask_prediction)
                    mask_confidence = mask_prediction[0][mask_label]

                    # Determine color based on mask status
                    color = (0, 255, 0) if mask_label == 0 else (0, 0, 255)  # Green for Mask, Red for No Mask
                    mask_text = f"{LABELS[mask_label]} ({mask_confidence:.2f})"

                    # Draw mask label
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, mask_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            else:
                # Draw other object labels
                color = (255, 255, 0)  # Cyan for other objects
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{label} ({confidence:.2f})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Social distancing violations
    for i in range(len(person_boxes)):
        for j in range(i + 1, len(person_boxes)):
            x1, y1, w1, h1 = person_boxes[i]
            x2, y2, w2, h2 = person_boxes[j]
            distance = calculate_distance(x1 + w1 // 2, y1 + h1 // 2, x2 + w2 // 2, y2 + h2 // 2)
            if distance < social_distance_threshold:
                cv2.putText(frame, "Social Distancing Violation", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Display the frame
    cv2.imshow("Object, Mask, and Social Distancing Detection", frame)

    # Exit loop on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release video capture and close all windows
cap.release()
cv2.destroyAllWindows()
