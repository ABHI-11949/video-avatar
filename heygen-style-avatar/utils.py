import cv2
import numpy as np
import torch
import librosa
import soundfile as sf
from typing import List, Tuple, Optional

class VideoProcessor:
    """Video processing utilities"""
    
    @staticmethod
    def extract_frames(video_path: str, max_frames: Optional[int] = None) -> List[np.ndarray]:
        """Extract frames from video"""
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        while len(frames) < (max_frames or float('inf')):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        
        cap.release()
        return frames
    
    @staticmethod
    def resize_frames(frames: List[np.ndarray], target_size: Tuple[int, int]) -> List[np.ndarray]:
        """Resize frames"""
        return [cv2.resize(f, target_size) for f in frames]
    
    @staticmethod
    def normalize_frames(frames: List[np.ndarray]) -> torch.Tensor:
        """Normalize frames for model input"""
        frames = np.array(frames) / 255.0
        frames = torch.FloatTensor(frames).permute(0, 3, 1, 2)
        return frames

class AudioProcessor:
    """Audio processing utilities"""
    
    @staticmethod
    def load_audio(audio_path: str, target_sr: int = 16000) -> np.ndarray:
        """Load audio file"""
        audio, sr = librosa.load(audio_path, sr=target_sr)
        return audio
    
    @staticmethod
    def extract_features(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Extract mel-spectrogram features"""
        mel = librosa.feature.melspectrogram(
            y=audio, sr=sr, 
            n_mels=80, 
            hop_length=256,
            win_length=1024
        )
        mel = librosa.power_to_db(mel)
        return mel
    
    @staticmethod
    def save_audio(audio: np.ndarray, path: str, sr: int = 16000):
        """Save audio to file"""
        sf.write(path, audio, sr)

class FaceUtils:
    """Face processing utilities"""
    
    @staticmethod
    def crop_face(image: np.ndarray, landmarks: List) -> np.ndarray:
        """Crop face region from image"""
        # Get face bounding box from landmarks
        xs = [lm.x for lm in landmarks.landmark]
        ys = [lm.y for lm in landmarks.landmark]
        
        x1, x2 = int(min(xs) * image.shape[1]), int(max(xs) * image.shape[1])
        y1, y2 = int(min(ys) * image.shape[0]), int(max(ys) * image.shape[0])
        
        # Add padding
        pad = 20
        x1 = max(0, x1 - pad)
        x2 = min(image.shape[1], x2 + pad)
        y1 = max(0, y1 - pad)
        y2 = min(image.shape[0], y2 + pad)
        
        return image[y1:y2, x1:x2]
    
    @staticmethod
    def align_face(image: np.ndarray, landmarks: List) -> np.ndarray:
        """Align face based on eye positions"""
        # Get eye landmarks
        left_eye = np.mean([[landmarks.landmark[i].x, landmarks.landmark[i].y] 
                           for i in [33, 133]], axis=0)
        right_eye = np.mean([[landmarks.landmark[i].x, landmarks.landmark[i].y] 
                            for i in [362, 263]], axis=0)
        
        # Calculate angle
        dY = right_eye[1] - left_eye[1]
        dX = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dY, dX))
        
        # Rotate image
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        aligned = cv2.warpAffine(image, M, (w, h))
        
        return aligned

# Performance monitoring
class PerformanceMonitor:
    """Monitor performance and memory usage"""
    
    def __init__(self):
        self.start_time = None
        self.memory_usage = []
        
    def start(self):
        """Start monitoring"""
        import time
        self.start_time = time.time()
        
    def log_memory(self):
        """Log memory usage"""
        import psutil
        memory = psutil.Process().memory_info().rss / 1024 / 1024
        self.memory_usage.append(memory)
        
    def get_stats(self):
        """Get performance statistics"""
        import time
        elapsed = time.time() - self.start_time
        
        return {
            'elapsed_time': elapsed,
            'avg_memory_mb': np.mean(self.memory_usage),
            'peak_memory_mb': max(self.memory_usage)
        }