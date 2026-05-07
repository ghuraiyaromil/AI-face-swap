import cv2
import insightface
import numpy as np
import os
import gradio as gr
from moviepy.editor import VideoFileClip
import moviepy.editor as mpy

# Initialize FaceAnalyzer
print("Initializing InsightFace analyzer. This might download the 'buffalo_l' model on first run...")
# use ctx_id=-1 for CPU, 0 for GPU
# For local local, assuming CPU (fallback if GPU not available)
app = insightface.app.FaceAnalysis(name='buffalo_l')
# Using det_size=(640,640)
app.prepare(ctx_id=-1, det_size=(640, 640))

# Initialize the face swapper
print("Loading inswapper_128.onnx. Ensure this file is in the same directory.")
swapper_path = 'inswapper_128.onnx'
if not os.path.exists(swapper_path):
    print(f"Error: {swapper_path} not found! Please run download_models.py first.")

swapper = insightface.model_zoo.get_model(swapper_path, download=False, download_zip=False)

def swap_face_in_video(source_img_path, target_video_path):
    print("Processing image...")
    if not source_img_path or not target_video_path:
        return None, "Please provide both an image and a video."
    
    source_img = cv2.imread(source_img_path)
    source_faces = app.get(source_img)
    if not source_faces:
        return None, "No face detected in source image."
    
    source_face = source_faces[0]
    
    print("Loading video...")
    clip = VideoFileClip(target_video_path)
    
    output_frames = []
    total_frames = int(clip.fps * clip.duration)
    fps = clip.fps
    
    print(f"Processing roughly {total_frames} frames. This will take time on CPU...")
    
    processed = 0
    for frame in clip.iter_frames():
        frame_bgr = frame[:, :, ::-1]
        
        target_faces = app.get(frame_bgr)
        
        if target_faces:
            target_face = target_faces[0]
            res_frame_bgr = swapper.get(frame_bgr, target_face, source_face, paste_back=True)
            res_frame_rgb = res_frame_bgr[:, :, ::-1]
            output_frames.append(res_frame_rgb)
        else:
            output_frames.append(frame)
        
        processed += 1
        if processed % 15 == 0: # More frequent updates since CPU is slow
            print(f"Processed {processed}/{total_frames} frames...")
            
    print("Generating final video with audio...")
    out_clip = mpy.ImageSequenceClip(output_frames, fps=fps)
    if clip.audio is not None:
        out_clip = out_clip.set_audio(clip.audio)
        
    output_path = "output_swapped_video.mp4"
    out_clip.write_videofile(output_path, codec="libx264", audio_codec="aac", logger=None)
    
    return output_path, "Success! Video generated."

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎭 AI Face Swapper (Local Edition)")
    gr.Markdown("Upload an image of your face and a video of someone dancing. This is running locally, which may be slow on CPU for longer videos.")
    
    with gr.Row():
        with gr.Column():
            source_image = gr.Image(type="filepath", label="Your Face (Source Image)")
            target_video = gr.Video(label="Dance Video (Target Video)")
            btn = gr.Button("Generate Swapped Video", variant="primary")
        
        with gr.Column():
            output_video = gr.Video(label="Output Video")
            message = gr.Textbox(label="Status", interactive=False)
            
    btn.click(fn=swap_face_in_video, inputs=[source_image, target_video], outputs=[output_video, message])

if __name__ == "__main__":
    demo.launch(debug=True)
