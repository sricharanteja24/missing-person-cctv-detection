from ultralytics import YOLO
import config
import numpy as np

class FaceDetector:
    def __init__(self, model_path=None):
        self.model_path = model_path if model_path else config.YOLO_MODEL_NAME
        print(f"Loading YOLO model from: {self.model_path}")
        try:
            self.model = YOLO(self.model_path)
        except Exception as e:
            print(f"Error loading model {self.model_path}: {e}")
            print("Fallback: extracting faces from 'person' class in standard YOLOv8n if needed.")
            self.model = YOLO("yolov8n.pt") # Fallback

    def detect(self, frame):
        """
        Detects faces in the frame.
        Returns a list of dicts: {'bbox': [x1, y1, x2, y2], 'conf': score}
        """
        results = self.model(frame, verbose=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # coordinate format
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                
                # If specific face model is used, cls 0 is usually face.
                # If yolo8n person detector is used, cls 0 is person.
                # We will filter by confidence.
                if conf >= config.CONFIDENCE_THRESHOLD:
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'conf': conf,
                        'class': cls
                    })
        return detections

if __name__ == "__main__":
    import cv2
    detector = FaceDetector()
    # Dummy frame
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    dets = detector.detect(img)
    print("Detections:", dets)
