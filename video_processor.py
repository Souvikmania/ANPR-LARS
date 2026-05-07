import cv2
import argparse
import time
import os
import sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from main import ANPR_LARS_System

def process_video(video_path: str, output_path: str = None, crnn_model: str = "models/crnn_ocr_indian_gpu_v3b.pt"):
    """
    Real-time video pipeline for ANPR-LARS.
    Implements frame sampling (processing every Nth frame) to ensure <100ms equivalent loop time.
    """
    print(f"[INFO] Initializing ANPR-LARS System for Video: {video_path}")
    system = ANPR_LARS_System(crnn_model=crnn_model)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video stream or file {video_path}")
        return
        
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
    frame_skip = max(1, fps // 5)  # Process ~5 frames per second
    frame_count = 0
    
    # Store the last inferred overlay data to paint over skipped frames
    last_bbox = None
    last_text = ""
    last_color = (0, 255, 0)
    
    print(f"[INFO] Starting Processing (Skipping every {frame_skip-1} frames)")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Inference Frame
        if frame_count % frame_skip == 0:
            start_time = time.time()
            
            # Use main.py detector helper logic structure
            detections = system.detector.detect(frame)
            if detections:
                det = detections[0]
                box = det.bbox
                res = system.analyze_crop(det.plate_image)
                
                if "error" not in res:
                    last_bbox = [int(v) for v in box]
                    text_str = f"{res.get('corrected_plate', 'WAIT')} | Risk: {res.get('risk', 'N/A')}"
                    last_text = text_str
                    
                    risk = res.get('risk')
                    if risk == 'HIGH_RISK': last_color = (0, 0, 255) # Red
                    elif risk == 'MEDIUM_RISK': last_color = (0, 165, 255) # Orange
                    else: last_color = (0, 255, 0) # Green
            else:
                last_bbox = None
                
            latency = (time.time() - start_time) * 1000
            if latency > 0:
                cv2.putText(frame, f"Latency: {latency:.1f}ms", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        # Draw Overlays
        if last_bbox:
            x1, y1, x2, y2 = last_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), last_color, 2)
            cv2.putText(frame, last_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, last_color, 2)
            
        if out:
            out.write(frame)
        else:
            cv2.imshow("Real-Time ANPR + LARS", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    print("[INFO] Video Processing Complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True, help="Path to input video (or 0 for webcam)")
    parser.add_argument("--out", type=str, default="", help="Path to save output video (.mp4)")
    args = parser.parse_args()
    
    # Check if video is webcam
    v_path = 0 if args.video == "0" else args.video
    process_video(v_path, args.out if args.out else None)
