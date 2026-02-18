import cv2
import numpy as np
from typing import List, Optional, Tuple

class BackgroundProcessor:
    """Advanced background processing with AI"""
    
    def __init__(self):
        # Load background removal model
        self.bg_remover = self.load_bg_remover()
        
        # Load depth estimation model
        self.depth_estimator = self.load_depth_estimator()
        
        # Background presets
        self.backgrounds = {
            'studio': self.generate_studio_bg,
            'nature': self.generate_nature_bg,
            'office': self.generate_office_bg,
            'beach': self.generate_beach_bg,
            'space': self.generate_space_bg
        }
        
    def load_bg_remover(self):
        """Load background removal model"""
        from rembg import remove
        return remove
    
    def load_depth_estimator(self):
        """Load depth estimation model"""
        import torch
        model = torch.hub.load('intel-isl/MiDaS', 'MiDaS_small')
        return model
    
    def remove_background(self, frame: np.ndarray) -> np.ndarray:
        """Remove background from frame"""
        return self.bg_remover(frame)
    
    def add_background(
        self, 
        frames: List[np.ndarray], 
        background_type: str,
        custom_bg: Optional[np.ndarray] = None
    ) -> List[np.ndarray]:
        """
        Add background to frames
        
        Args:
            frames: List of video frames
            background_type: Type of background
            custom_bg: Custom background image
            
        Returns:
            Frames with new background
        """
        
        processed_frames = []
        
        for frame in frames:
            # Remove existing background
            foreground = self.remove_background(frame)
            
            # Get new background
            if custom_bg is not None:
                background = custom_bg
            else:
                background = self.backgrounds[background_type](frame.shape)
            
            # Combine
            result = self.combine_foreground_background(foreground, background)
            processed_frames.append(result)
        
        return processed_frames
    
    def combine_foreground_background(
        self, 
        foreground: np.ndarray, 
        background: np.ndarray
    ) -> np.ndarray:
        """Combine foreground and background with alpha blending"""
        
        # Ensure same size
        if background.shape[:2] != foreground.shape[:2]:
            background = cv2.resize(background, (foreground.shape[1], foreground.shape[0]))
        
        # Create mask from alpha channel
        if foreground.shape[2] == 4:
            alpha = foreground[:, :, 3] / 255.0
            alpha = np.stack([alpha, alpha, alpha], axis=2)
            
            # Blend
            result = foreground[:, :, :3] * alpha + background * (1 - alpha)
        else:
            # Simple overlay if no alpha
            result = foreground
        
        return result.astype(np.uint8)
    
    def generate_studio_bg(self, shape: Tuple[int, int, int]) -> np.ndarray:
        """Generate studio background"""
        h, w = shape[:2]
        
        # Create gradient
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        for i in range(h):
            value = int(30 + i * 0.2)
            bg[i, :] = [value, value, value]
        
        return bg
    
    def generate_nature_bg(self, shape: Tuple[int, int, int]) -> np.ndarray:
        """Generate nature background"""
        h, w = shape[:2]
        
        # Create forest-like background
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Sky gradient
        for i in range(h):
            sky_value = int(135 + i * 0.1)
            bg[i, :] = [135, 206, sky_value]  # Sky blue
        
        # Add trees
        for x in range(0, w, 50):
            tree_x = x + np.random.randint(-10, 10)
            tree_h = np.random.randint(50, 150)
            cv2.rectangle(bg, (tree_x, h-tree_h), (tree_x+20, h), (34, 139, 34), -1)
        
        return bg
    
    def generate_office_bg(self, shape: Tuple[int, int, int]) -> np.ndarray:
        """Generate office background"""
        h, w = shape[:2]
        
        bg = np.ones((h, w, 3), dtype=np.uint8) * 240  # Light gray
        
        # Add window
        window_w, window_h = w//3, h//2
        window_x = (w - window_w) // 2
        window_y = (h - window_h) // 2
        cv2.rectangle(bg, (window_x, window_y), 
                     (window_x+window_w, window_y+window_h), 
                     (200, 230, 255), -1)
        
        # Add window frame
        cv2.rectangle(bg, (window_x, window_y), 
                     (window_x+window_w, window_y+window_h), 
                     (100, 100, 100), 3)
        
        return bg
    
    def generate_beach_bg(self, shape: Tuple[int, int, int]) -> np.ndarray:
        """Generate beach background"""
        h, w = shape[:2]
        
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Sky
        bg[:h//2] = [135, 206, 235]  # Sky blue
        
        # Sea
        bg[h//2:3*h//4] = [0, 105, 148]  # Sea blue
        
        # Sand
        bg[3*h//4:] = [238, 214, 175]  # Sand color
        
        # Add sun
        cv2.circle(bg, (w-100, 100), 50, (255, 255, 200), -1)
        
        return bg
    
    def generate_space_bg(self, shape: Tuple[int, int, int]) -> np.ndarray:
        """Generate space background"""
        h, w = shape[:2]
        
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Add stars
        for _ in range(500):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            brightness = np.random.randint(100, 255)
            cv2.circle(bg, (x, y), 1, (brightness, brightness, brightness), -1)
        
        return bg