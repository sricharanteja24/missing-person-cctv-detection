import torch
from facenet_pytorch import InceptionResnetV1
import numpy as np
import cv2
import config

class QualityAssessor:
    @staticmethod
    def is_clear_face(face_crop):
        """
        Assess if face is clear enough for recognition.
        Criteria: Size > 40x40, optionally variance (blur check).
        """
        h, w = face_crop.shape[:2]
        if h < 15 or w < 15: # Lowered from 40 for small reference support
            return False
        
        # Blur check using Laplacian Variance
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        if variance < 50: # Threshold for blur
            return False
            
        return True

class FaceRecognizer:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Loading FaceNet on {self.device}...")
        self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

    def get_embedding(self, face_image):
        """
        Generate embedding for a cropped face image.
        Input: BGR image (numpy array).
        Output: 512-d numpy vector.
        """
        # Preprocess
        img = cv2.resize(face_image, (160, 160))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1] and matching InceptionResnetV1 expectation if needed (facenet_pytorch handles some internally but explicit is safer)
        # facenet_pytorch expects inputs to be float tensors
        img = np.transpose(img, (2, 0, 1)) # HWC -> CHW
        img_tensor = torch.tensor(img).float().unsqueeze(0).to(self.device)
        img_tensor = (img_tensor - 127.5) / 128.0 # Standard normalization for FaceNet
        
        with torch.no_grad():
            embedding = self.model(img_tensor)
            
        return embedding.cpu().detach().numpy().flatten()

    def compute_similarity(self, emb1, emb2):
        """
        Compute Cosine Similarity.
        """
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

if __name__ == "__main__":
    rec = FaceRecognizer()
    dummy_face = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    if QualityAssessor.is_clear_face(dummy_face):
        emb = rec.get_embedding(dummy_face)
        print("Embedding shape:", emb.shape)
    else:
        print("Face too poor quality")
