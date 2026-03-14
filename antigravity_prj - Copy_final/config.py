import os

# Paths
VIDEO_PATH = r"C:\Users\Sri Charan Teja\OneDrive\Desktop\minor_video.mp4"
REF_IMAGE_PATH = "minor_photo.jpeg"
OUTPUT_DIR = "output_results"

# Processing
TARGET_FPS = 10  # Increased to improve tracking continuity
CONFIDENCE_THRESHOLD = 0.6 # YOLO confidence
FACE_MATCH_THRESHOLD = 0.45 # Drastically lowered for 17px reference face

# Models
YOLO_MODEL_NAME = "yolov8n-face.pt" # Ensure you have a face-specific YOLO model or use generic yolov8n.pt and filter for class 0 (person) if face model unavailable
# Note: Standard YOLOv8 detects 'persons', for faces specifically we might need a custom weight or just crop head region. 
# For this project, we will use standard YOLOv8n and assume class 0 is person, 
# then use a face detector on the person crop OR use a dedicated face detector like MTCNN/RetinaFace if YOLO accuracy is insufficient. 
# Better strategy for "College Project": Use `facenet-pytorch`'s MTCNN for accurate face detection if YOLO is too generic, 
# OR Assume we use a YOLO model trained on faces. Let's stick to a generic YOLOv8n first for person detection, then refine.

# Actually, the user asked for "YOLO-based face detection". 
# We can use simple face-detection libraries or just standard YOLOv8n and look for people, then detect faces within them.
# To strictly follow "Step 4: Face Detection (YOLO)", we should ideally look for a YOLO weights file for faces.
# If unavailable, we can use `ultralytics` with standard weights and filter for person, but that detects bodies.
# We will assume availability of 'yolov8n-face.pt' or fallback to a standard face, but for simplicity in code generation, 
# we'll use `yolov8n.pt` (standard) and treat 'person' detections as candidates, 
# or use `facenet_pytorch.MTCNN` for strict face detection as it's more reliable for exact face crops in this context.
# Let's configure for standard YOLOv8 first.

USE_YOLO_FOR_FACE = True
