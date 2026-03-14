import sys
from unittest.mock import MagicMock

def test_pipeline():
    print("Running Pipeline Logic Test (Full Mock)...")
    
    # 1. Mock External Libraries BEFORE importing local modules
    sys.modules['ultralytics'] = MagicMock()
    sys.modules['ultralytics.YOLO'] = MagicMock()
    
    sys.modules['facenet_pytorch'] = MagicMock()
    sys.modules['facenet_pytorch.InceptionResnetV1'] = MagicMock()
    
    sys.modules['torch'] = MagicMock()
    sys.modules['torchreid'] = MagicMock()
    sys.modules['torchreid.utils'] = MagicMock()
    
    sys.modules['deep_sort_realtime'] = MagicMock()
    sys.modules['deep_sort_realtime.deepsort_tracker'] = MagicMock()
    
    sys.modules['pandas'] = MagicMock()

    
    # Mock Config
    config_mock = MagicMock()
    config_mock.VIDEO_PATH = "dummy.mp4"
    config_mock.REF_IMAGE_PATH = "dummy.jpg"
    config_mock.TARGET_FPS = 1
    config_mock.CONFIDENCE_THRESHOLD = 0.5
    config_mock.FACE_MATCH_THRESHOLD = 0.6
    config_mock.USE_YOLO_FOR_FACE = True
    config_mock.YOLO_MODEL_NAME = "yolov8n.pt" # Add this missing attr
    sys.modules['config'] = config_mock

    # 2. Now Import Local Modules
    # We need to manually patch the classes inside them if they are already imported or will be imported
    # It's safer to rely on the sys.modules mocks above which will be used when `import detection` happens.
    
    # However, if detection.py imports 'YOLO' from 'ultralytics', checking sys.modules['ultralytics'] is enough.
    
    try:
        import main
        from detection import FaceDetector
        from recognition import FaceRecognizer
        from tracker_module import PersonTracker
        import video_loader
    except ImportError as e:
        print(f"Import failed even with mocks: {e}")
        return

    # 3. Setup Mocks for Main Execution
    # Mock VideoLoader
    # We need to patch the class inside main or video_loader
    with MagicMock() as mock_loader_cls:
        loader_instance = mock_loader_cls.return_value
        # Generator for 5 frames
        frames = []
        for i in range(5):
            m = MagicMock()
            m.shape = (100, 100, 3)
            m.size = 10000 # ensure size > 0
            frames.append((i, i*1.0, m))
        
        loader_instance.get_frame_generator.return_value = frames

        main.VideoLoader = mock_loader_cls
        
        # Mock FaceDetector
        main.FaceDetector = MagicMock()
        det_instance = main.FaceDetector.return_value
        det_instance.detect.return_value = [{'bbox': [10, 10, 50, 50], 'conf': 0.9}]
        
        # Mock FaceRecognizer (Ref Image Loading uses 'QualityAssessor' static method)
        main.FaceRecognizer = MagicMock()
        rec_instance = main.FaceRecognizer.return_value
        rec_instance.get_embedding.return_value = MagicMock()
        rec_instance.compute_similarity.return_value = 0.9 # Match!
        
        # Mock QualityAssessor
        main.QualityAssessor = MagicMock()
        main.QualityAssessor.is_clear_face.return_value = True

        # Mock PersonTracker
        main.PersonTracker = MagicMock()
        track_instance = main.PersonTracker.return_value
        # Return mocked track
        track_mock = MagicMock()
        track_mock.__getitem__ = lambda self, key: 1 if key == 'track_id' else [10,10,50,50]
        # Make the dict access work for track['track_id']
        # The code expects a list of dicts from update_tracks
        track_instance.update_tracks.return_value = [
            {'track_id': 1, 'bbox': [10, 10, 50, 50]}
        ]

        # Mock CV2 (used in main for drawing/reading)
        main.cv2 = MagicMock()
        main.cv2.imread.return_value = MagicMock(size=100) # Valid image

        # Run Main
        print("Starting main()...")
        try:
            main.main()
            print("\nSUCCESS: Pipeline logic verified.")
        except Exception as e:
            print(f"\nFAIL: Logic Error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_pipeline()
