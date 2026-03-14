import torch
import torchreid
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
import cv2

class PersonTracker:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Initializing OSNet on {self.device}...")
        
        # Initialize OSNet for Re-ID
        # We use a feature extractor wrapper if available or build model manually
        # torchreid.utils.FeatureExtractor is the easiest way
        try:
            self.extractor = torchreid.utils.FeatureExtractor(
                model_name='osnet_x1_0',
                device=self.device,
                verbose=False
            )
        except Exception as e:
            print(f"Error loading OSNet: {e}. Ensure torchreid is installed correctly.")
            self.extractor = None

        # Initialize DeepSORT
        # max_age: max frames to keep track alive without detection
        self.tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=1.0, embedder=None) 
        # We pass embedder=None because we will compute embeddings ourselves using OSNet

    def get_body_embedding(self, body_crop):
        """
        Extract feature vector from full body crop using OSNet.
        """
        if self.extractor is None:
            return np.zeros(512) # Fallback

        if body_crop.size == 0:
            return np.zeros(512)

        # OSNet expects list of images or single image path usually, 
        # but FeatureExtractor can handle numpy arrays if list passed
        # Preprocessing is handled by extractor usually (resize, norm)
        
        # Pass as list of 1 image
        embeddings = self.extractor([body_crop])
        return embeddings[0].cpu().numpy()

    def update_tracks(self, detections, frame):
        """
        detections: list of [x1, x2, y1, y2, confidence, embedding(optional)]
        But deep_sort_realtime expects specific format.
        
        We will pass: raw_detections = [[left, top, w, h], confidence, class_id]
        AND separate embeddings if we want to force our OSNet embeddings.
        
        However, deep_sort_realtime's update_tracks accepts 'embeds' argument.
        """
        
        formatted_detections = []
        embeddings = []
        
        for det in detections:
            # det is {'bbox': [x1, y1, x2, y2], 'conf': c, 'class': cls, 'body_crop': img}
            x1, y1, x2, y2 = det['bbox']
            w = x2 - x1
            h = y2 - y1
            conf = det['conf']
            
            formatted_detections.append(([x1, y1, w, h], conf, 'person'))
            
            # Compute OSNet embedding for this detection
            if 'body_crop' in det:
                emb = self.get_body_embedding(det['body_crop'])
                embeddings.append(emb)
            else:
                embeddings.append(None)

        # Update tracker
        # If we pass specific embeddings, deep_sort_realtime uses them.
        tracks = self.tracker.update_tracks(formatted_detections, frame=frame, embeds=embeddings)
        
        results = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            ltrb = track.to_ltrb() # left, top, right, bottom
            
            results.append({
                'track_id': track_id,
                'bbox': list(map(int, ltrb)),
                'original_det_idx': track.det_conf # Just a proxy if needed, usually we match by IOU
            })
            
        return results

if __name__ == "__main__":
    tracker = PersonTracker()
    print("Tracker Initialized")
