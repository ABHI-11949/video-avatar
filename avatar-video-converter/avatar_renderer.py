import cv2
import numpy as np
import math
from PIL import Image, ImageDraw, ImageFont

class AvatarRenderer:
    def __init__(self, style="simple"):
        self.style = style
        self.colors = {
            'simple': {
                'body': (100, 200, 255),  # Light blue
                'joints': (255, 100, 100),  # Red
                'head': (255, 200, 150)  # Skin tone
            },
            'cartoon': {
                'body': (150, 255, 150),  # Light green
                'joints': (255, 150, 150),  # Pink
                'head': (255, 220, 180)  # Light skin
            },
            'stickman': {
                'body': (255, 255, 255),  # White
                'joints': (200, 200, 200),  # Gray
                'head': (255, 255, 255)  # White
            }
        }
        
        # Define body connections for rendering
        self.body_connections = [
            (11, 13), (13, 15),  # Left arm
            (12, 14), (14, 16),  # Right arm
            (11, 23), (12, 24),  # Shoulders to hips
            (23, 25), (25, 27),  # Left leg
            (24, 26), (26, 28),  # Right leg
            (11, 12),  # Shoulders
            (23, 24)  # Hips
        ]
        
    def render_avatar(self, frame_shape, landmarks, original_frame=None):
        """Render avatar based on detected pose"""
        h, w = frame_shape[:2]
        
        if self.style == "stickman":
            avatar_frame = np.zeros((h, w, 3), dtype=np.uint8)
            avatar_frame.fill(50)  # Dark gray background
        else:
            # Create semi-transparent background or use original frame
            if original_frame is not None:
                avatar_frame = original_frame.copy()
                # Add blur effect for privacy
                avatar_frame = cv2.GaussianBlur(avatar_frame, (21, 21), 0)
            else:
                avatar_frame = np.zeros((h, w, 3), dtype=np.uint8)
                avatar_frame.fill(30)  # Dark background
        
        if landmarks:
            if self.style == "simple":
                self._render_simple_avatar(avatar_frame, landmarks)
            elif self.style == "stickman":
                self._render_stickman(avatar_frame, landmarks)
            elif self.style == "cartoon":
                self._render_cartoon_avatar(avatar_frame, landmarks)
        
        return avatar_frame
    
    def _render_simple_avatar(self, frame, landmarks):
        """Render simple colored avatar"""
        h, w = frame.shape[:2]
        color = self.colors['simple']
        
        # Draw body connections
        for connection in self.body_connections:
            p1 = landmarks.landmark[connection[0]]
            p2 = landmarks.landmark[connection[1]]
            
            if p1.visibility > 0.5 and p2.visibility > 0.5:
                x1, y1 = int(p1.x * w), int(p1.y * h)
                x2, y2 = int(p2.x * w), int(p2.y * h)
                
                # Draw line with varying thickness based on body part
                thickness = 8 if connection[0] in [11, 12] else 5
                cv2.line(frame, (x1, y1), (x2, y2), color['body'], thickness)
        
        # Draw head (larger circle for head)
        nose = landmarks.landmark[0]
        if nose.visibility > 0.5:
            x, y = int(nose.x * w), int(nose.y * h)
            head_radius = int(abs(landmarks.landmark[11].y - landmarks.landmark[0].y) * h * 1.5)
            cv2.circle(frame, (x, y - head_radius//2), head_radius, color['head'], -1)
            
            # Draw eyes
            left_eye = landmarks.landmark[2]
            right_eye = landmarks.landmark[5]
            if left_eye.visibility > 0.5:
                ex, ey = int(left_eye.x * w), int(left_eye.y * h)
                cv2.circle(frame, (ex, ey), 5, (0, 0, 0), -1)
            if right_eye.visibility > 0.5:
                ex, ey = int(right_eye.x * w), int(right_eye.y * h)
                cv2.circle(frame, (ex, ey), 5, (0, 0, 0), -1)
        
        # Draw joints
        for landmark in landmarks.landmark:
            if landmark.visibility > 0.5:
                x, y = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (x, y), 4, color['joints'], -1)
    
    def _render_stickman(self, frame, landmarks):
        """Render simple stick figure"""
        h, w = frame.shape[:2]
        color = self.colors['stickman']
        
        # Draw body connections
        for connection in self.body_connections:
            p1 = landmarks.landmark[connection[0]]
            p2 = landmarks.landmark[connection[1]]
            
            if p1.visibility > 0.5 and p2.visibility > 0.5:
                x1, y1 = int(p1.x * w), int(p1.y * h)
                x2, y2 = int(p2.x * w), int(p2.y * h)
                cv2.line(frame, (x1, y1), (x2, y2), color['body'], 2)
        
        # Draw head
        nose = landmarks.landmark[0]
        if nose.visibility > 0.5:
            x, y = int(nose.x * w), int(nose.y * h)
            head_radius = 20
            cv2.circle(frame, (x, y - head_radius), head_radius, color['head'], 2)
    
    def _render_cartoon_avatar(self, frame, landmarks):
        """Render cartoon-style avatar with shapes"""
        h, w = frame.shape[:2]
        
        # Draw body as rectangle
        left_shoulder = landmarks.landmark[11]
        right_shoulder = landmarks.landmark[12]
        left_hip = landmarks.landmark[23]
        right_hip = landmarks.landmark[24]
        
        if all(l.visibility > 0.5 for l in [left_shoulder, right_shoulder, left_hip, right_hip]):
            x1, y1 = int(left_shoulder.x * w), int(left_shoulder.y * h)
            x2, y2 = int(right_shoulder.x * w), int(right_shoulder.y * h)
            x3, y3 = int(left_hip.x * w), int(left_hip.y * h)
            x4, y4 = int(right_hip.x * w), int(right_hip.y * h)
            
            # Create body polygon
            body_pts = np.array([[x1, y1], [x2, y2], [x4, y4], [x3, y3]], np.int32)
            cv2.fillPoly(frame, [body_pts], (100, 150, 200))
        
        # Draw arms and legs as thick lines with rounded ends
        for connection in self.body_connections[:8]:  # Arm and leg connections
            p1 = landmarks.landmark[connection[0]]
            p2 = landmarks.landmark[connection[1]]
            
            if p1.visibility > 0.5 and p2.visibility > 0.5:
                x1, y1 = int(p1.x * w), int(p1.y * h)
                x2, y2 = int(p2.x * w), int(p2.y * h)
                
                # Draw thick line with rounded ends
                cv2.line(frame, (x1, y1), (x2, y2), (150, 200, 250), 12, cv2.LINE_AA)
                cv2.circle(frame, (x1, y1), 6, (200, 150, 100), -1)
                cv2.circle(frame, (x2, y2), 6, (200, 150, 100), -1)