import cv2
import config

class VideoLoader:
    def __init__(self, video_path, target_fps=1):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        self.original_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.target_fps = target_fps
        self.frame_interval = int(self.original_fps / self.target_fps) if self.target_fps < self.original_fps else 1
        
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
            
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / self.original_fps if self.original_fps > 0 else 0
        
        print(f"\n[Video Stats] Loading: {video_path}")
        print(f"  > Original FPS: {self.original_fps:.2f}")
        print(f"  > Total Frames: {total_frames}")
        print(f"  > Duration: {duration:.2f} seconds")
        print(f"  > Processing Strategy: Every {self.frame_interval}th frame (Target {self.target_fps} FPS)\n")

    def get_frame_generator(self):
        frame_count = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Extract frame at target FPS
            if frame_count % self.frame_interval == 0:
                timestamp = frame_count / self.original_fps
                yield frame_count, timestamp, frame
            
            frame_count += 1
            
    def release(self):
        self.cap.release()

if __name__ == "__main__":
    # Test
    loader = VideoLoader(config.VIDEO_PATH, config.TARGET_FPS)
    for fid, ts, frame in loader.get_frame_generator():
        print(f"Frame: {fid}, Time: {ts:.2f}s")
        if fid > 100: break
    loader.release()
