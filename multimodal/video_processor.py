import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from multimodal.image_processor import image_to_text

MAX_FRAMES = 10  # Limit to avoid processing very long videos forever


def video_to_text(video_path):
    """
    Extract text descriptions from video frames.
    Samples 1 frame every 60 frames, up to MAX_FRAMES total.
    Uses temp/ directory and cleans up after processing.
    """
    cap = cv2.VideoCapture(video_path)
    frame_texts = []
    frame_count = 0
    processed = 0

    os.makedirs("temp", exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % 60 == 0 and processed < MAX_FRAMES:
            frame_path = f"temp/frame_{processed}.jpg"
            cv2.imwrite(frame_path, frame)

            try:
                caption = image_to_text(frame_path)
                frame_texts.append(caption)
            except Exception as e:
                print(f"Frame {processed} processing error: {e}")
            finally:
                # Cleanup temp frame
                try:
                    os.remove(frame_path)
                except OSError:
                    pass

            processed += 1

        frame_count += 1

    cap.release()

    final_text = " ".join(frame_texts)
    return final_text