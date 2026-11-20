import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multimodal.audio_processor import audio_to_text
from multimodal.image_processor import image_to_text
from multimodal.video_processor import video_to_text

def process_input(file_path, file_type):
    try:
        if file_type == "audio":
            return audio_to_text(file_path)
        elif file_type == "image":
            return image_to_text(file_path)
        elif file_type == "video":
            return video_to_text(file_path)
        else:
            return "Unsupported file type"
    except Exception as e:
        return f"Processing error: {str(e)}"