import torch
import torchaudio
import numpy as np
from typing import Optional

class VoiceCloner:
    """Advanced voice cloning using Tortoise-TTS and YourTTS"""
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        
        # Load Tortoise-TTS for high-quality cloning
        self.tortoise = self.load_tortoise()
        
        # Load YourTTS for multi-lingual support
        self.yourtts = self.load_yourtts()
        
        # Load voice encoder
        self.voice_encoder = self.load_voice_encoder()
        
    def load_tortoise(self):
        """Load Tortoise-TTS model"""
        from tortoise.api import TextToSpeech
        
        tts = TextToSpeech()
        return tts
    
    def load_yourtts(self):
        """Load YourTTS model"""
        from TTS.tts.configs.yourtts_config import YourTTSConfig
        from TTS.tts.models.yourtts import YourTTS
        
        config = YourTTSConfig()
        model = YourTTS.init_from_config(config)
        model.load_checkpoint(config, 'models/yourtts.pth')
        return model.to(self.device)
    
    def load_voice_encoder(self):
        """Load voice encoder for speaker embeddings"""
        import speaker_verification
        
        encoder = speaker_verification.Encoder()
        encoder.load_state_dict(torch.load('models/voice_encoder.pth'))
        return encoder.to(self.device)
    
    def clone_voice(self, audio: np.ndarray, target_speaker: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Clone voice from audio sample
        
        Args:
            audio: Source audio array
            target_speaker: Optional target speaker embedding
            
        Returns:
            Cloned voice audio
        """
        
        # Convert to tensor
        audio_tensor = torch.FloatTensor(audio).unsqueeze(0).to(self.device)
        
        # Extract speaker embedding
        speaker_embedding = self.voice_encoder(audio_tensor)
        
        if target_speaker is not None:
            # Combine with target speaker
            target_embedding = torch.FloatTensor(target_speaker).to(self.device)
            speaker_embedding = 0.3 * speaker_embedding + 0.7 * target_embedding
        
        # Generate cloned voice
        cloned_audio = self.yourtts.synthesize_with_embedding(
            "Voice cloning example",
            speaker_embedding
        )
        
        return cloned_audio
    
    def tts_with_cloning(self, text: str, reference_audio: Optional[str] = None) -> np.ndarray:
        """
        Text-to-speech with voice cloning
        
        Args:
            text: Text to speak
            reference_audio: Path to reference audio for voice cloning
            
        Returns:
            Generated audio
        """
        
        if reference_audio:
            # Clone voice from reference
            ref_audio, sr = torchaudio.load(reference_audio)
            ref_audio = torchaudio.transforms.Resample(sr, 24000)(ref_audio)
            
            # Generate with cloned voice
            audio = self.tortoise.tts_with_preset(
                text,
                voice_samples=[ref_audio],
                preset='high_quality'
            )
        else:
            # Use default voice
            audio = self.tortoise.tts(text)
        
        return np.array(audio)