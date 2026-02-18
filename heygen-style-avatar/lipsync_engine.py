import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import List, Tuple

class LipSyncEngine:
    """Advanced lip-sync engine using Wav2Lip and custom models"""
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        
        # Load Wav2Lip model
        self.wav2lip = self.load_wav2lip()
        
        # Load audio encoder
        self.audio_encoder = self.load_audio_encoder()
        
        # Load lip movement predictor
        self.lip_predictor = self.load_lip_predictor()
        
    def load_wav2lip(self):
        """Load Wav2Lip model"""
        from models.wav2lip.models import Wav2Lip
        
        model = Wav2Lip()
        checkpoint = torch.load('models/wav2lip_gan.pth')
        model.load_state_dict(checkpoint['state_dict'])
        return model.to(self.device).eval()
    
    def load_audio_encoder(self):
        """Load audio encoder for feature extraction"""
        import torchaudio
        
        # Use HuBERT for audio features
        model = torchaudio.pipelines.HUBERT_BASE.get_model()
        return model.to(self.device)
    
    def load_lip_predictor(self):
        """Load lip movement predictor"""
        class LipPredictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(768, 256, 2, batch_first=True)
                self.fc = nn.Linear(256, 20)  # 20 lip landmarks
                
            def forward(self, x):
                x, _ = self.lstm(x)
                x = self.fc(x[:, -1, :])
                return x
        
        model = LipPredictor()
        model.load_state_dict(torch.load('models/lip_predictor.pth'))
        return model.to(self.device).eval()
    
    def generate_from_audio(
        self, 
        audio_features: np.ndarray,
        facial_landmarks: List,
        sync_accuracy: float = 0.95
    ) -> List:
        """
        Generate lip movements synchronized with audio
        
        Args:
            audio_features: Extracted audio features
            facial_landmarks: Base facial landmarks
            sync_accuracy: Lip-sync accuracy (0-1)
        """
        
        # Convert to tensor
        audio_tensor = torch.FloatTensor(audio_features).unsqueeze(0).to(self.device)
        
        # Extract audio embeddings
        with torch.no_grad():
            audio_embeddings = self.audio_encoder(audio_tensor)
        
        # Predict lip movements
        lip_movements = []
        
        for i in range(len(facial_landmarks)):
            # Get audio for this frame
            audio_window = audio_embeddings[:, i:i+5, :]  # 5-frame context
            
            # Predict lip positions
            lip_landmarks = self.lip_predictor(audio_window)
            
            # Apply to facial landmarks
            modified_landmarks = self.apply_lip_movement(
                facial_landmarks[i], 
                lip_landmarks[0].cpu().numpy()
            )
            
            lip_movements.append(modified_landmarks)
        
        return lip_movements
    
    def apply_lip_movement(self, base_landmarks, lip_offsets):
        """Apply predicted lip movements to base landmarks"""
        # Define lip landmark indices
        lip_indices = list(range(48, 68))  # MediaPipe lip indices
        
        modified = base_landmarks.copy()
        
        for idx, offset in zip(lip_indices, lip_offsets):
            if idx < len(modified.landmark):
                modified.landmark[idx].y += offset
        
        return modified
    
    def wav2lip_sync(
        self,
        video_frames: List[np.ndarray],
        audio_path: str,
        padding: List[int] = [0, 0, 0, 0]
    ) -> List[np.ndarray]:
        """
        Use Wav2Lip for high-quality lip sync
        
        Args:
            video_frames: List of video frames
            audio_path: Path to audio file
            padding: Face padding [top, bottom, left, right]
        """
        
        import face_detection
        
        # Detect faces
        detector = face_detection.FaceAlignment(
            face_detection.LandmarksType._2D,
            device=self.device
        )
        
        synced_frames = []
        
        for frame in video_frames:
            # Detect face
            faces = detector.get_detections_for_batch(np.array([frame]))
            
            if len(faces) > 0:
                # Get face region
                y1, y2, x1, x2 = faces[0]
                y1 = max(0, y1 - padding[0])
                y2 = min(frame.shape[0], y2 + padding[1])
                x1 = max(0, x1 - padding[2])
                x2 = min(frame.shape[1], x2 + padding[3])
                
                face_region = frame[y1:y2, x1:x2]
                
                # Prepare for Wav2Lip
                face_region = cv2.resize(face_region, (96, 96))
                face_region = face_region.transpose(2, 0, 1)
                face_region = torch.FloatTensor(face_region).unsqueeze(0).to(self.device)
                
                # Process with Wav2Lip
                with torch.no_grad():
                    synced_face = self.wav2lip(face_region)
                
                # Convert back
                synced_face = synced_face.squeeze().cpu().numpy()
                synced_face = synced_face.transpose(1, 2, 0)
                synced_face = (synced_face * 255).astype(np.uint8)
                
                # Resize back to original face size
                synced_face = cv2.resize(synced_face, (x2-x1, y2-y1))
                
                # Place back in frame
                frame[y1:y2, x1:x2] = synced_face
            
            synced_frames.append(frame)
        
        return synced_frames