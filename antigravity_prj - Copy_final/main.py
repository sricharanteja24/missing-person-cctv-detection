import cv2
import os
import config
import pandas as pd
from video_loader import VideoLoader
from detection import FaceDetector
from recognition import FaceRecognizer, QualityAssessor
from tracker_module import PersonTracker
import torch
import numpy as np

from facenet_pytorch import MTCNN

def load_reference_embedding(recognizer, image_path):
    print(f"Loading reference image: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Reference image not found: {image_path}")
    
    # Use MTCNN for accurate face extraction on the Reference Image
    # This ensures we don't accidentally embed the background or body
    print("Using MTCNN to extract precise face from reference...")
    mtcnn = MTCNN(keep_all=True, select_largest=True, device=recognizer.device)
    
    # MTCNN expects RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    boxes, probs = mtcnn.detect(img_rgb)
    
    if boxes is not None and len(boxes) > 0:
        # Take largest face (select_largest=True usually handles this but let's be safe)
        box = boxes[0]
        x1, y1, x2, y2 = map(int, box)
        # Check bounds
        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        face_crop = img[y1:y2, x1:x2]
        print(f"Reference Face detected: {x2-x1}x{y2-y1} pixels.")
    else:
        print("WARNING: MTCNN failed to detect face. Trying simple center corp and Resize.")
        # Fallback: Center crop
        h, w = img.shape[:2]
        c_h, c_w = h//2, w//2
        s = min(h, w) // 2
        face_crop = img[c_h-s:c_h+s, c_w-s:c_w+s]

    if not QualityAssessor.is_clear_face(face_crop):
        print("Warning: Reference face quality is low.")
        
    return recognizer.get_embedding(face_crop)

def main():
    print("=== CCTV Video Analytics System ===")
    
    # Interactive Input
    # Ask for Video Path
    # .strip('\x16') removes the "Synchronous Idle" character inserted by some Ctrl+V actions in PowerShell
    user_video = input(f"Enter Video Path (default: {config.VIDEO_PATH}): ").strip('"').strip("'").strip().replace('\x16', '')
    if user_video:
         config.VIDEO_PATH = user_video
         
    # Ask for Image Path
    user_image = input(f"Enter Reference Image Path (default: {config.REF_IMAGE_PATH}): ").strip('"').strip("'").strip().replace('\x16', '')
    if user_image:
         config.REF_IMAGE_PATH = user_image
         
    print(f"\nProcessing Video: {config.VIDEO_PATH}")
    print(f"Target Person: {config.REF_IMAGE_PATH}\n")

    # 1. Initialize Modules
    loader = VideoLoader(config.VIDEO_PATH, config.TARGET_FPS)
    detector = FaceDetector()
    recognizer = FaceRecognizer()
    tracker = PersonTracker()
    
    # Initialize MTCNN for runtime face extraction from body crops
    print("Initializing MTCNN for face extraction...")
    mtcnn_runtime = MTCNN(keep_all=False, select_largest=True, device=recognizer.device, min_face_size=15)
    
    # 2. Process Reference Image
    try:
        ref_embedding = load_reference_embedding(recognizer, config.REF_IMAGE_PATH)
        print("Reference embedding generated.")
    except Exception as e:
        print(f"Skipping reference processing (Error: {e}). System will track but not identify.")
        ref_embedding = None

    # Data Structures
    # DATA1: [ {frame, timestamp, track_id, similarity, match_status} ]
    # TRACK_IDENTITY: { track_id: { 'is_target': bool, 'confidence': float, 'last_seen': timestamp } }
    match_history = []
    track_identity = {} 
    
    # Statistics Counters
    count_data1 = 0 # Clear Faces
    count_data2 = 0 # Body Only / Unclear Faces 
    
    # Global Best tracking
    global_best_sim = 0.0
    global_best_image = None
    
    if not os.path.exists(config.OUTPUT_DIR):
        os.makedirs(config.OUTPUT_DIR)
        print(f"Created output directory: {config.OUTPUT_DIR}")
    else:
        # Clear existing files to avoid confusion
        print(f"Cleaning previous results in {config.OUTPUT_DIR}...")
        for f in os.listdir(config.OUTPUT_DIR):
            try:
                os.remove(os.path.join(config.OUTPUT_DIR, f))
            except: pass

    print("Starting video processing...")
    
    for frame_idx, timestamp, frame in loader.get_frame_generator():
        # A. Detection
        detections = detector.detect(frame)
        
        # Prepare for Tracker
        # We need to extract body crops for the tracker/OSNet
        tracker_inputs = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            # Ensure within bounds
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            body_crop = frame[y1:y2, x1:x2]
            det['body_crop'] = body_crop
            tracker_inputs.append(det)
            
        # B. Tracking Update
        # returns list of {'track_id': id, 'bbox': [x1,y1,x2,y2], ...}
        active_tracks = tracker.update_tracks(tracker_inputs, frame)
        
        # Create a clean copy for "Best Match" saving (so we don't include other boxes)
        clean_frame = frame.copy() 
        
        # C. Face Recognition & Logic
        for track in active_tracks:
            tid = track['track_id']
            tx1, ty1, tx2, ty2 = track['bbox']
            
            # Extract face region from Track BBox
            # Note: Track bbox is usually body. We need to find face INSIDE this body or associate.
            # Simple heuristic: Face is top 1/3rd of body? Or re-run face detector on body crop?
            # Or matches original detection.
            # Let's map Track back to Original Detection to find the Face.
            # DeepSORT can keep reference to original detection index.
            
            # Simple approach: Crop the track body, try to detect face inside it.
            # OR better: Assume the original detection had a face.
            
            # Logic:
            # 1. Check if we already know this Track ID is the Target
            is_target = track_identity.get(tid, {}).get('is_target', False)
            
            # 2. If NOT confirmed target, try to find face and match
            if not is_target and ref_embedding is not None:
                # Crop track region (Likely a BODY)
                h, w = frame.shape[:2]
                tx1, ty1, tx2, ty2 = max(0, tx1), max(0, ty1), min(w, tx2), min(h, ty2)
                track_crop = frame[ty1:ty2, tx1:tx2]
                
                if track_crop.size > 0:
                    # ATTEMPT 1: MTCNN to find face in body crop
                    face_crop = None
                    try:
                         # MTCNN needs RGB
                         track_crop_rgb = cv2.cvtColor(track_crop, cv2.COLOR_BGR2RGB)
                         boxes, _ = mtcnn_runtime.detect(track_crop_rgb)
                         if boxes is not None and len(boxes) > 0:
                             # Use largest face found in body
                             bx1, by1, bx2, by2 = map(int, boxes[0])
                             ch, cw = track_crop.shape[:2]
                             bx1, by1 = max(0, bx1), max(0, by1)
                             bx2, by2 = min(cw, bx2), min(ch, by2)
                             face_crop = track_crop[by1:by2, bx1:bx2]
                    except: pass

                    # ATTEMPT 2: Heuristic (Top 25% of body) if MTCNN failed
                    if face_crop is None or face_crop.size == 0:
                         # Assume face is in the top portion
                         th, tw = track_crop.shape[:2]
                         # Take top 20%
                         face_limit = int(th * 0.25)
                         face_crop = track_crop[0:face_limit, :]
                    
                    if QualityAssessor.is_clear_face(face_crop):
                        # DATA1 Case: Clear Face
                        count_data1 += 1
                        
                        curr_emb = recognizer.get_embedding(face_crop)
                        sim = recognizer.compute_similarity(ref_embedding, curr_emb)
                        
                        # DEBUG: Print similarity for first few frames or high-ish scores
                        if sim > 0.3:
                             print(f"  > Frame {frame_idx} | Track {tid} | Similarity: {sim:.3f}")

                        if sim > config.FACE_MATCH_THRESHOLD:
                            print(f"[MATCH] Frame {frame_idx}: Found Target (Track {tid}, Sim {sim:.2f})")
                            track_identity[tid] = {'is_target': True, 'confidence': sim, 'last_seen': timestamp}
                            is_target = True
                        else:
                            # Confirmed NOT match? Or just not sure yet?
                            pass
                    else:
                        # DATA2 Case: Unclear Face / Body Only
                        count_data2 += 1
            
            # 3. Store Result
            if is_target:
                match_history.append({
                    'timestamp': timestamp,
                    'frame': frame_idx,
                    'track_id': tid,
                    'type': 'confirmed'
                })
                # VISUALIZATION
                cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), (0, 255, 0), 2)
                cv2.putText(frame, f"TARGET {tid}", (tx1, ty1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                # Save ONLY if this is the BEST match we have seen in the ENTIRE video so far
                if sim > global_best_sim:
                    global_best_sim = sim
                    filename = "TARGET_FOUND_BEST.jpg"
                    filepath = os.path.join(config.OUTPUT_DIR, filename)
                    
                    # Draw ONLY this target on a clean frame
                    vis_frame = clean_frame.copy()
                    cv2.rectangle(vis_frame, (tx1, ty1), (tx2, ty2), (0, 255, 0), 2)
                    cv2.putText(vis_frame, f"TARGET {tid}", (tx1, ty1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    
                    cv2.imwrite(filepath, vis_frame)
                    print(f"  > New Best Match Found! (Score: {sim:.3f}) -> Saved to {filename}")
                    global_best_image = filename
                    
                    # Store evidence in history (optional, just to flag it)
                    # We can mark it in the history list, but let's just rely on the final file.
            
            # Else: Do nothing (don't draw boxes on non-targets) 

    loader.release()
    cv2.destroyAllWindows()
    
    print(f"\n--- Statistics ---")
    print(f"Total Video Frames Processed: {frame_idx}")
    print(f"DATA1 (Total Face Samples Analyzed): {count_data1}") 
    print(f"DATA2 (Body-Only Samples Analyzed): {count_data2}")
    
    unique_tracks = len(track_identity)
    print(f"Unique Potiental Matches Found (Track IDs): {unique_tracks}")
    
    if global_best_image:
        print(f"\n✅ BEST MATCH SAVED: {os.path.join(config.OUTPUT_DIR, global_best_image)}")
        print(f"   Confidence Score: {global_best_sim:.3f}")
    
    # 4. Timeline Generation
    generate_timeline(match_history)

def generate_timeline(match_history):
    if not match_history:
        print("No matches found.")
        return

    df = pd.DataFrame(match_history)
    df = df.sort_values('timestamp')
    
    # Group by 60 second intervals to form "clips"
    df['grp'] = (df['timestamp'].diff() > 60).cumsum()
    
    print("\n=== TIMELINE REPORT ===")
    for grp_id, group in df.groupby('grp'):
        start = group['timestamp'].min()
        end = group['timestamp'].max()
        duration = end - start
        print(f"Appearance {grp_id+1}: {format_time(start)} to {format_time(end)} (Duration: {duration:.0f}s)")
        
        # List associated track IDs
        tids = group['track_id'].unique()
        print(f"  > Track IDs: {list(tids)}")
        
        # List specific timestamps (Unique seconds)
        timestamps = sorted(group['timestamp'].unique())
        formatted_stamps = [format_time(t) for t in timestamps]
        # De-duplicate strictly by string format to avoid 00:01, 00:01 (from 1.1s, 1.2s)
        unique_stamps = sorted(list(set(formatted_stamps)))
        print(f"  > Detailed Timestamps: {', '.join(unique_stamps)}")
        
        # Evidence printing moved to main summary for singlular output

def format_time(seconds):
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"

if __name__ == "__main__":
    main()
