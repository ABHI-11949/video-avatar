import cv2
import numpy as np
import json

def smooth_landmarks(landmarks_history, new_landmarks, smoothing_factor=0.7):
    """Smooth landmark positions over time"""
    if not landmarks_history:
        return new_landmarks
    
    smoothed = []
    for i, landmark in enumerate(new_landmarks.landmark):
        if i < len(landmarks_history[-1].landmark):
            prev = landmarks_history[-1].landmark[i]
            smoothed_lm = type('obj', (object,), {
                'x': prev.x * smoothing_factor + landmark.x * (1 - smoothing_factor),
                'y': prev.y * smoothing_factor + landmark.y * (1 - smoothing_factor),
                'z': prev.z * smoothing_factor + landmark.z * (1 - smoothing_factor),
                'visibility': landmark.visibility
            })
            smoothed.append(smoothed_lm)
        else:
            smoothed.append(landmark)
    
    return smoothed

def add_effects(frame, effect_type="none"):
    """Add visual effects to avatar video"""
    if effect_type == "glow":
        # Add glow effect
        blur = cv2.GaussianBlur(frame, (0, 0), 10)
        frame = cv2.addWeighted(frame, 1.5, blur, -0.5, 0)
    elif effect_type == "neon":
        # Add neon effect
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hsv[:,:,1] = 255  # Max saturation
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    return frame

def save_pose_data(landmarks_list, output_path):
    """Save pose data to JSON file"""
    data = []
    for landmarks in landmarks_list:
        frame_data = []
        for lm in landmarks.landmark:
            frame_data.append({
                'x': lm.x,
                'y': lm.y,
                'z': lm.z,
                'visibility': lm.visibility
            })
        data.append(frame_data)
    
    with open(output_path, 'w') as f:
        json.dump(data, f)

def create_mosaic_grid(frames, grid_size=(3, 3)):
    """Create mosaic grid from multiple frames"""
    h, w = frames[0].shape[:2]
    grid_h, grid_w = grid_size
    
    mosaic = np.zeros((h * grid_h, w * grid_w, 3), dtype=np.uint8)
    
    for i, frame in enumerate(frames[:grid_h * grid_w]):
        row = i // grid_w
        col = i % grid_w
        mosaic[row*h:(row+1)*h, col*w:(col+1)*w] = frame
    
    return mosaic