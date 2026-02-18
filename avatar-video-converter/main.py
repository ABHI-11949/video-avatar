import cv2
import numpy as np
from pose_detector import PoseDetector
from avatar_renderer import AvatarRenderer
import argparse
from tqdm import tqdm
import os

class AvatarVideoConverter:
    def __init__(self, avatar_style="simple"):
        self.pose_detector = PoseDetector()
        self.avatar_renderer = AvatarRenderer(avatar_style)
        
    def process_video(self, input_path, output_path, show_feed=False):
        """Process video and convert to avatar style"""
        
        # Open video file
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print("Error: Could not open video file")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        frame_count = 0
        pbar = tqdm(total=total_frames, desc="Processing frames")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect pose
            pose_landmarks = self.pose_detector.detect_pose(frame)
            
            # Render avatar
            avatar_frame = self.avatar_renderer.render_avatar(
                frame.shape, pose_landmarks, frame if show_feed else None
            )
            
            # Write frame
            out.write(avatar_frame)
            
            # Show feed if requested
            if show_feed:
                cv2.imshow('Avatar Video Converter', avatar_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
            pbar.update(1)
        
        # Cleanup
        pbar.close()
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        print(f"Video processed successfully! Saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Convert normal video to avatar video')
    parser.add_argument('--input', type=str, required=True, help='Input video path')
    parser.add_argument('--output', type=str, default='output/avatar_video.mp4', help='Output video path')
    parser.add_argument('--style', type=str, default='simple', choices=['simple', 'stickman', 'cartoon'], 
                       help='Avatar style')
    parser.add_argument('--show', action='store_true', help='Show processing feed')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Process video
    converter = AvatarVideoConverter(avatar_style=args.style)
    converter.process_video(args.input, args.output, args.show)

if __name__ == "__main__":
    main()