import gradio as gr
import cv2
import numpy as np
import os
from core.frequency import FrequencyAnalyzer
from core.noise import NoiseAnalyzer
from core.reconstruction import ReconstructionAnalyzer
from core.temporal import TemporalAnalyzer
from core.fusion import FusionLayer

# Initialize modules
freq_analyzer = FrequencyAnalyzer()
noise_analyzer = NoiseAnalyzer()
recon_analyzer = ReconstructionAnalyzer()
temp_analyzer = TemporalAnalyzer()
fusion_layer = FusionLayer()

def process_media(file):
    if file is None:
        return "Please upload a file.", 0, ""

    file_ext = os.path.splitext(file.name)[1].lower()
    is_video = file_ext in ['.mp4', '.avi', '.mov', '.mkv']
    
    if is_video:
        frames = temp_analyzer.extract_frames(file.name, max_frames=20)
        if not frames:
            return "Error extracting frames.", 0, ""
        
        # Analyze first frame for spatial/freq/noise
        sample_frame = frames[0]
        f_score = freq_analyzer.analyze_checkerboard(sample_frame)
        n_score = noise_analyzer.calculate_nci(sample_frame)
        r_score = recon_analyzer.calculate_dire(sample_frame)
        
        # Analyze all frames for temporal
        embeddings = temp_analyzer.get_latent_trajectory(frames)
        t_score = temp_analyzer.calculate_tcs(embeddings)
        
        final_score = fusion_layer.fuse(f_score, n_score, r_score, t_score)
        explanation = fusion_layer.get_explanation({
            'frequency': f_score, 'noise': n_score, 'reconstruction': r_score, 'temporal': t_score
        })
    else:
        # Image processing
        image = cv2.imread(file.name)
        if image is None:
            return "Error loading image.", 0, ""
            
        f_score = freq_analyzer.analyze_checkerboard(image)
        n_score = noise_analyzer.calculate_nci(image)
        r_score = recon_analyzer.calculate_dire(image)
        
        final_score = fusion_layer.fuse(f_score, n_score, r_score)
        explanation = fusion_layer.get_explanation({
            'frequency': f_score, 'noise': n_score, 'reconstruction': r_score
        })

    label = "AI GENERATED" if final_score > fusion_layer.threshold else "REAL / AUTHENTIC"
    confidence = f"{final_score*100:.2f}%"
    
    return label, confidence, explanation

# Define Gradio Interface
with gr.Blocks(title="ChronoTrace_AI: Detection System") as demo:
    gr.Markdown("# ChronoTrace_AI")
    gr.Markdown("Detecting AI-generated media using intrinsic mathematical fingerprints.")
    
    with gr.Row():
        with gr.Column():
            input_file = gr.File(label="Upload Image or Video")
            submit_btn = gr.Button("Analyze Media", variant="primary")
            
        with gr.Column():
            output_label = gr.Textbox(label="Detection Result")
            output_confidence = gr.Textbox(label="AI Confidence Score")
            output_explanation = gr.Textbox(label="Artifact Explanation")

    submit_btn.click(
        fn=process_media,
        inputs=input_file,
        outputs=[output_label, output_confidence, output_explanation]
    )
    
    gr.Examples(
        examples=[], # Add example paths if available
        inputs=input_file
    )

if __name__ == "__main__":
    demo.launch(share=False)
