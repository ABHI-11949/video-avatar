import os
import cv2
import torch
import numpy as np
from typing import Optional, Dict, Any
import gradio as gr
from pathlib import Path

from avatar_generator import AvatarGenerator
from face_synth import FaceSynthesizer
from lipsync_engine import LipSyncEngine
from voice_cloner import VoiceCloner
from emotion_engine import EmotionEngine
from background_processor import BackgroundProcessor
from utils import VideoProcessor, AudioProcessor

class HeygenStyleAvatar:
    """Main Heygen-style avatar generator"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔥 Using device: {self.device}")
        
        # Initialize all components
        self.avatar_gen = AvatarGenerator(device=self.device)
        self.face_synth = FaceSynthesizer(device=self.device)
        self.lipsync = LipSyncEngine(device=self.device)
        self.voice_cloner = VoiceCloner(device=self.device)
        self.emotion_engine = EmotionEngine(device=self.device)
        self.bg_processor = BackgroundProcessor()
        self.video_processor = VideoProcessor()
        self.audio_processor = AudioProcessor()
        
        # Load configurations
        self.load_config(config_path)
        
    def load_config(self, config_path: str):
        """Load configuration file"""
        import yaml
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
    
    def generate_avatar_video(
        self,
        input_video: Optional[str] = None,
        input_audio: Optional[str] = None,
        input_text: Optional[str] = None,
        avatar_image: Optional[str] = None,
        avatar_style: str = "realistic",
        emotion: str = "neutral",
        background: str = "studio",
        voice_clone: bool = False,
        super_resolution: bool = True
    ) -> str:
        """
        Generate Heygen-style avatar video
        
        Args:
            input_video: Source video path (optional)
            input_audio: Audio file path (optional)
            input_text: Text to speech (optional)
            avatar_image: Avatar image path (optional)
            avatar_style: realistic, cartoon, 3d, anime
            emotion: neutral, happy, sad, angry, surprised
            background: studio, nature, office, custom
            voice_clone: Whether to clone voice
            super_resolution: Enhance video quality
        """
        
        print("🎬 Starting Heygen-style avatar generation...")
        
        # Step 1: Load or create avatar
        if avatar_image:
            avatar = self.load_avatar_image(avatar_image)
        else:
            avatar = self.create_digital_avatar(avatar_style)
        
        # Step 2: Process audio
        if input_audio:
            audio = self.audio_processor.load_audio(input_audio)
            if voice_clone:
                audio = self.voice_cloner.clone_voice(audio)
        elif input_text:
            audio = self.text_to_speech(input_text, voice_clone)
        else:
            raise ValueError("Either input_audio or input_text required")
        
        # Step 3: Extract audio features
        audio_features = self.audio_processor.extract_features(audio)
        
        # Step 4: Generate facial animations
        if input_video:
            # Use source video for motion
            facial_landmarks = self.extract_facial_motion(input_video)
        else:
            # Generate motion from audio
            facial_landmarks = self.generate_motion_from_audio(
                audio_features, emotion
            )
        
        # Step 5: Apply emotion to landmarks
        facial_landmarks = self.emotion_engine.apply_emotion(
            facial_landmarks, emotion
        )
        
        # Step 6: Generate lip-sync
        lip_movements = self.lipsync.generate_from_audio(
            audio_features, facial_landmarks
        )
        
        # Step 7: Synthesize face frames
        frames = []
        total_frames = len(lip_movements)
        
        for i, (landmarks, lip_pose) in enumerate(zip(facial_landmarks, lip_movements)):
            # Combine landmarks with lip movements
            combined_landmarks = self.merge_landmarks(landmarks, lip_pose)
            
            # Generate face frame
            face_frame = self.face_synth.synthesize_face(
                avatar, combined_landmarks, avatar_style
            )
            
            # Apply super resolution
            if super_resolution:
                face_frame = self.enhance_face_quality(face_frame)
            
            frames.append(face_frame)
            
            if i % 30 == 0:
                print(f"🔄 Generated {i}/{total_frames} frames")
        
        # Step 8: Add background
        frames = self.bg_processor.add_background(frames, background)
        
        # Step 9: Create final video
        output_path = self.create_video(
            frames, 
            audio, 
            self.config['output_settings']
        )
        
        print(f"✅ Avatar video generated: {output_path}")
        return output_path
    
    def create_digital_avatar(self, style: str = "realistic") -> np.ndarray:
        """Create digital avatar from scratch using GANs"""
        if style == "realistic":
            return self.avatar_gen.generate_realistic()
        elif style == "cartoon":
            return self.avatar_gen.generate_cartoon()
        elif style == "3d":
            return self.avatar_gen.generate_3d_avatar()
        elif style == "anime":
            return self.avatar_gen.generate_anime()
        else:
            raise ValueError(f"Unknown style: {style}")
    
    def text_to_speech(self, text: str, clone_voice: bool = False) -> np.ndarray:
        """Convert text to speech with voice cloning"""
        from TTS.api import TTS
        
        if clone_voice:
            # Clone voice from reference
            audio = self.voice_cloner.tts_with_cloning(text)
        else:
            # Use default TTS
            tts = TTS("tts_models/en/ljspeech/tacotron2-DDC")
            audio = tts.tts(text)
        
        return np.array(audio)
    
    def extract_facial_motion(self, video_path: str) -> list:
        """Extract facial landmarks and motion from video"""
        import mediapipe as mp
        
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        
        cap = cv2.VideoCapture(video_path)
        landmarks_seq = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(frame_rgb)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                landmarks_seq.append(landmarks)
        
        cap.release()
        return landmarks_seq
    
    def generate_motion_from_audio(
        self, 
        audio_features: np.ndarray, 
        emotion: str
    ) -> list:
        """Generate facial motion from audio features"""
        # Use transformer model for motion generation
        from models.motion_generator import MotionGenerator
        
        motion_gen = MotionGenerator(self.device)
        landmarks = motion_gen.generate(audio_features, emotion)
        
        return landmarks
    
    def enhance_face_quality(self, face_frame: np.ndarray) -> np.ndarray:
        """Apply super-resolution for better quality"""
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        
        model = RRDBNet(num_in_ch=3, num_out_ch=3)
        upsampler = RealESRGANer(
            scale=2,
            model_path='models/RealESRGAN_x2plus.pth',
            model=model
        )
        
        enhanced, _ = upsampler.enhance(face_frame)
        return enhanced
    
    def create_video(
        self, 
        frames: list, 
        audio: np.ndarray, 
        settings: dict
    ) -> str:
        """Create final video with audio"""
        import moviepy.editor as mp
        
        # Create video clip
        clip = mp.ImageSequenceClip(
            [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames],
            fps=settings['fps']
        )
        
        # Add audio
        audio_clip = mp.AudioArrayClip(
            audio.reshape(-1, 1), 
            fps=settings['audio_fps']
        )
        final_clip = clip.set_audio(audio_clip)
        
        # Write video
        output_path = "output/avatar_video.mp4"
        final_clip.write_videofile(
            output_path,
            codec='libx264',
            audio_codec='aac',
            bitrate=settings['bitrate']
        )
        
        return output_path
    
    def realtime_stream(
        self,
        camera_id: int = 0,
        avatar_style: str = "realistic"
    ):
        """Real-time avatar streaming"""
        import mediapipe as mp
        
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True
        )
        
        cap = cv2.VideoCapture(camera_id)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect face
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(frame_rgb)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                
                # Generate avatar frame
                avatar_frame = self.face_synth.synthesize_face_realtime(
                    landmarks, avatar_style
                )
                
                # Display
                cv2.imshow('Heygen Avatar Stream', avatar_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

# Gradio Web Interface
def create_web_interface():
    """Create Gradio web UI"""
    avatar_gen = HeygenStyleAvatar()
    
    with gr.Blocks(title="Heygen-Style Avatar Generator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🎭 Heygen-Style Avatar Video Generator
        Create professional avatar videos with AI
        """)
        
        with gr.Row():
            with gr.Column():
                input_type = gr.Radio(
                    ["Text to Speech", "Upload Audio", "Upload Video"],
                    label="Input Type"
                )
                
                text_input = gr.Textbox(
                    label="Text",
                    placeholder="Enter text to speak...",
                    visible=True
                )
                
                audio_input = gr.Audio(
                    label="Upload Audio",
                    type="filepath",
                    visible=False
                )
                
                video_input = gr.Video(
                    label="Upload Video",
                    visible=False
                )
                
                avatar_image = gr.Image(
                    label="Avatar Image (Optional)",
                    type="numpy"
                )
                
                with gr.Row():
                    avatar_style = gr.Dropdown(
                        ["realistic", "cartoon", "3d", "anime"],
                        label="Avatar Style",
                        value="realistic"
                    )
                    
                    emotion = gr.Dropdown(
                        ["neutral", "happy", "sad", "angry", "surprised"],
                        label="Emotion",
                        value="neutral"
                    )
                    
                    background = gr.Dropdown(
                        ["studio", "nature", "office", "beach", "custom"],
                        label="Background",
                        value="studio"
                    )
                
                with gr.Row():
                    voice_clone = gr.Checkbox(label="Clone Voice", value=False)
                    super_res = gr.Checkbox(label="4K Enhancement", value=True)
                
                generate_btn = gr.Button("🎬 Generate Avatar Video", variant="primary")
            
            with gr.Column():
                output_video = gr.Video(label="Generated Avatar Video")
                output_audio = gr.Audio(label="Generated Audio", type="filepath")
        
        # Input type change handler
        def update_inputs(input_type):
            if input_type == "Text to Speech":
                return [
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(visible=False)
                ]
            elif input_type == "Upload Audio":
                return [
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(visible=False)
                ]
            else:
                return [
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=True)
                ]
        
        input_type.change(
            update_inputs,
            inputs=[input_type],
            outputs=[text_input, audio_input, video_input]
        )
        
        # Generate handler
        def generate_avatar(
            input_type, text, audio, video,
            avatar_img, style, emotion, bg,
            clone_voice, super_res
        ):
            if input_type == "Text to Speech":
                output = avatar_gen.generate_avatar_video(
                    input_text=text,
                    avatar_image=avatar_img,
                    avatar_style=style,
                    emotion=emotion,
                    background=bg,
                    voice_clone=clone_voice,
                    super_resolution=super_res
                )
            elif input_type == "Upload Audio":
                output = avatar_gen.generate_avatar_video(
                    input_audio=audio,
                    avatar_image=avatar_img,
                    avatar_style=style,
                    emotion=emotion,
                    background=bg,
                    voice_clone=clone_voice,
                    super_resolution=super_res
                )
            else:
                output = avatar_gen.generate_avatar_video(
                    input_video=video,
                    avatar_image=avatar_img,
                    avatar_style=style,
                    emotion=emotion,
                    background=bg,
                    voice_clone=clone_voice,
                    super_resolution=super_res
                )
            
            return output, None
        
        generate_btn.click(
            generate_avatar,
            inputs=[
                input_type, text_input, audio_input, video_input,
                avatar_image, avatar_style, emotion, background,
                voice_clone, super_res
            ],
            outputs=[output_video, output_audio]
        )
    
    return demo

if __name__ == "__main__":
    # Create web interface
    demo = create_web_interface()
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)