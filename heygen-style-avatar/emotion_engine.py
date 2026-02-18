import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List

class EmotionEngine:
    """Advanced emotion detection and application"""
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        
        # Load emotion detector
        self.emotion_detector = self.load_emotion_detector()
        
        # Load emotion-to-expression mapper
        self.expression_mapper = self.load_expression_mapper()
        
        # Emotion parameters
        self.emotion_params = {
            'neutral': {'brow_raise': 0.0, 'smile': 0.0, 'eye_open': 1.0},
            'happy': {'brow_raise': 0.3, 'smile': 0.8, 'eye_open': 0.9, 'cheek_raise': 0.6},
            'sad': {'brow_raise': -0.3, 'smile': -0.5, 'eye_open': 0.7, 'brow_furrow': 0.5},
            'angry': {'brow_raise': -0.5, 'smile': -0.7, 'eye_open': 0.8, 'brow_furrow': 0.9},
            'surprised': {'brow_raise': 0.8, 'smile': 0.2, 'eye_open': 1.3, 'mouth_open': 0.7}
        }
        
    def load_emotion_detector(self):
        """Load emotion detection model"""
        from torchvision import models
        
        model = models.resnet50(pretrained=True)
        model.fc = nn.Linear(2048, 7)  # 7 emotions
        
        model.load_state_dict(torch.load('models/emotion_detector.pth'))
        return model.to(self.device).eval()
    
    def load_expression_mapper(self):
        """Load expression mapping model"""
        class ExpressionMapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(7, 128)
                self.fc2 = nn.Linear(128, 68)  # 68 expression parameters
                
            def forward(self, x):
                x = torch.relu(self.fc1(x))
                x = self.fc2(x)
                return x
        
        model = ExpressionMapper()
        model.load_state_dict(torch.load('models/expression_mapper.pth'))
        return model.to(self.device).eval()
    
    def detect_emotion(self, face_image: np.ndarray) -> Dict[str, float]:
        """
        Detect emotion from face image
        
        Args:
            face_image: Face image array
            
        Returns:
            Dictionary of emotion probabilities
        """
        
        # Preprocess
        face = cv2.resize(face_image, (224, 224))
        face = face.transpose(2, 0, 1)
        face = torch.FloatTensor(face).unsqueeze(0).to(self.device)
        face = face / 255.0
        
        # Predict
        with torch.no_grad():
            emotion_probs = torch.softmax(self.emotion_detector(face), dim=1)
        
        emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        
        return {
            label: prob.item() 
            for label, prob in zip(emotion_labels, emotion_probs[0])
        }
    
    def apply_emotion(self, landmarks: List, emotion: str, intensity: float = 1.0) -> List:
        """
        Apply emotion to facial landmarks
        
        Args:
            landmarks: Base facial landmarks
            emotion: Target emotion
            intensity: Emotion intensity (0-1)
            
        Returns:
            Modified landmarks with emotion
        """
        
        if emotion not in self.emotion_params:
            return landmarks
        
        params = self.emotion_params[emotion]
        modified = landmarks.copy()
        
        # Apply emotion parameters to landmarks
        for i, lm in enumerate(modified.landmark):
            # Modify based on landmark indices
            if 0 <= i <= 16:  # Jaw
                if 'mouth_open' in params:
                    if i in [11, 12, 13, 14, 15, 16]:  # Lower jaw
                        lm.y += params['mouth_open'] * 0.02 * intensity
            
            elif 17 <= i <= 21:  # Left eyebrow
                if 'brow_raise' in params:
                    lm.y -= params['brow_raise'] * 0.02 * intensity
                if 'brow_furrow' in params:
                    lm.y += params['brow_furrow'] * 0.01 * intensity
            
            elif 22 <= i <= 26:  # Right eyebrow
                if 'brow_raise' in params:
                    lm.y -= params['brow_raise'] * 0.02 * intensity
                if 'brow_furrow' in params:
                    lm.y += params['brow_furrow'] * 0.01 * intensity
            
            elif 48 <= i <= 67:  # Mouth
                if 'smile' in params:
                    if i in [48, 54]:  # Mouth corners
                        lm.x += params['smile'] * 0.03 * intensity
                        lm.y += params['smile'] * 0.01 * intensity
        
        return modified