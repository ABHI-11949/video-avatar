import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk
import threading
from main import AvatarVideoConverter
import os

class AvatarConverterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Avatar Video Converter")
        self.root.geometry("800x600")
        
        self.input_path = ""
        self.output_path = ""
        self.is_processing = False
        
        self.setup_ui()
        
    def setup_ui(self):
        # Title
        title_label = ttk.Label(self.root, text="Avatar Video Converter", 
                                font=("Arial", 20, "bold"))
        title_label.pack(pady=10)
        
        # Input file selection
        input_frame = ttk.Frame(self.root)
        input_frame.pack(pady=10, padx=20, fill="x")
        
        ttk.Label(input_frame, text="Input Video:").pack(side="left")
        self.input_entry = ttk.Entry(input_frame, width=50)
        self.input_entry.pack(side="left", padx=5)
        ttk.Button(input_frame, text="Browse", 
                  command=self.browse_input).pack(side="left")
        
        # Output file selection
        output_frame = ttk.Frame(self.root)
        output_frame.pack(pady=10, padx=20, fill="x")
        
        ttk.Label(output_frame, text="Output Video:").pack(side="left")
        self.output_entry = ttk.Entry(output_frame, width=50)
        self.output_entry.pack(side="left", padx=5)
        ttk.Button(output_frame, text="Browse", 
                  command=self.browse_output).pack(side="left")
        
        # Style selection
        style_frame = ttk.Frame(self.root)
        style_frame.pack(pady=10)
        
        ttk.Label(style_frame, text="Avatar Style:").pack(side="left")
        self.style_var = tk.StringVar(value="simple")
        style_combo = ttk.Combobox(style_frame, textvariable=self.style_var,
                                   values=["simple", "stickman", "cartoon"],
                                   state="readonly", width=15)
        style_combo.pack(side="left", padx=5)
        
        # Preview checkbox
        self.preview_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.root, text="Show preview while processing",
                       variable=self.preview_var).pack(pady=5)
        
        # Process button
        self.process_btn = ttk.Button(self.root, text="Convert to Avatar",
                                      command=self.start_processing,
                                      style="Accent.TButton")
        self.process_btn.pack(pady=20)
        
        # Progress bar
        self.progress = ttk.Progressbar(self.root, mode='indeterminate')
        self.progress.pack(pady=10, padx=20, fill="x")
        
        # Status label
        self.status_label = ttk.Label(self.root, text="Ready")
        self.status_label.pack(pady=5)
        
        # Preview area
        self.preview_label = ttk.Label(self.root)
        self.preview_label.pack(pady=10, expand=True)
        
    def browse_input(self):
        filename = filedialog.askopenfilename(
            title="Select input video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )
        if filename:
            self.input_entry.delete(0, tk.END)
            self.input_entry.insert(0, filename)
            self.input_path = filename
            
    def browse_output(self):
        filename = filedialog.asksaveasfilename(
            title="Save output video",
            defaultextension=".mp4",
            filetypes=[("MP4 files", "*.mp4")]
        )
        if filename:
            self.output_entry.delete(0, tk.END)
            self.output_entry.insert(0, filename)
            self.output_path = filename
            
    def start_processing(self):
        if not self.input_path or not self.output_path:
            messagebox.showerror("Error", "Please select input and output files")
            return
            
        if self.is_processing:
            return
            
        self.is_processing = True
        self.process_btn.config(state="disabled")
        self.progress.start()
        self.status_label.config(text="Processing...")
        
        # Start processing in separate thread
        thread = threading.Thread(target=self.process_video)
        thread.daemon = True
        thread.start()
        
    def process_video(self):
        try:
            converter = AvatarVideoConverter(avatar_style=self.style_var.get())
            converter.process_video(
                self.input_path, 
                self.output_path, 
                show_feed=self.preview_var.get()
            )
            
            self.root.after(0, self.processing_completed, True, "")
        except Exception as e:
            self.root.after(0, self.processing_completed, False, str(e))
            
    def processing_completed(self, success, error_msg):
        self.is_processing = False
        self.process_btn.config(state="normal")
        self.progress.stop()
        
        if success:
            self.status_label.config(text="Processing completed!")
            messagebox.showinfo("Success", f"Video saved to {self.output_path}")
        else:
            self.status_label.config(text="Error occurred")
            messagebox.showerror("Error", f"Processing failed: {error_msg}")

def main():
    root = tk.Tk()
    app = AvatarConverterGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()