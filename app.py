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


def process_media(file, progress=gr.Progress(track_tqdm=True)):
    logs = []

    def log(msg):
        logs.append(msg)
        return "\n".join(logs)

    if file is None:
        return "Please upload a file.", "0%", "", "⚠️ No file uploaded."

    # Gradio 4+ returns file path as a plain string
    file_path = file if isinstance(file, str) else file.name
    file_ext = os.path.splitext(file_path)[1].lower()
    is_video = file_ext in ['.mp4', '.avi', '.mov', '.mkv']

    status = log(f"📂 File received: {os.path.basename(file_path)}")
    yield "Analyzing...", "—", "", status

    if is_video:
        status = log("🎞️ [1/5] Extracting video frames...")
        yield "Analyzing...", "—", "", status

        frames = temp_analyzer.extract_frames(file_path, max_frames=20)
        if not frames:
            yield "Error", "0%", "", log("❌ Failed to extract frames.")
            return

        status = log(f"✅ Extracted {len(frames)} frames.")
        yield "Analyzing...", "—", "", status

        sample_frame = frames[0]

        status = log("🔢 [2/5] Running Frequency Analysis (DCT/FFT)...")
        yield "Analyzing...", "—", "", status
        f_score = freq_analyzer.analyze_checkerboard(sample_frame)
        status = log(f"   → Frequency score: {f_score:.4f}")
        yield "Analyzing...", "—", "", status

        status = log("📊 [3/5] Calculating Noise Consistency Index (NCI)...")
        yield "Analyzing...", "—", "", status
        n_score = noise_analyzer.calculate_nci(sample_frame)
        status = log(f"   → NCI score: {n_score:.4f}")
        yield "Analyzing...", "—", "", status

        status = log("🌀 [4/5] Computing DIRE Reconstruction Error...")
        yield "Analyzing...", "—", "", status
        r_score = recon_analyzer.calculate_dire(sample_frame)
        status = log(f"   → DIRE score: {r_score:.4f}")
        yield "Analyzing...", "—", "", status

        status = log("⏱️ [5/5] Analyzing Temporal Curvature Score (TCS)...")
        yield "Analyzing...", "—", "", status
        embeddings = temp_analyzer.get_latent_trajectory(frames)
        t_score = temp_analyzer.calculate_tcs(embeddings)
        status = log(f"   → TCS score: {t_score:.4f}")
        yield "Analyzing...", "—", "", status

        final_score = fusion_layer.fuse(f_score, n_score, r_score, t_score)
        explanation = fusion_layer.get_explanation({
            'frequency': f_score, 'noise': n_score,
            'reconstruction': r_score, 'temporal': t_score
        })

    else:
        status = log("🖼️ [1/4] Loading image...")
        yield "Analyzing...", "—", "", status

        image = cv2.imread(file_path)
        if image is None:
            yield "Error", "0%", "", log("❌ Failed to load image. Unsupported format or corrupt file.")
            return

        status = log(f"   → Image loaded: {image.shape[1]}×{image.shape[0]} px")
        yield "Analyzing...", "—", "", status

        status = log("🔢 [2/4] Running Frequency Analysis (DCT/FFT)...")
        yield "Analyzing...", "—", "", status
        f_score = freq_analyzer.analyze_checkerboard(image)
        status = log(f"   → Frequency score: {f_score:.4f}")
        yield "Analyzing...", "—", "", status

        status = log("📊 [3/4] Calculating Noise Consistency Index (NCI)...")
        yield "Analyzing...", "—", "", status
        n_score = noise_analyzer.calculate_nci(image)
        status = log(f"   → NCI score: {n_score:.4f}")
        yield "Analyzing...", "—", "", status

        status = log("🌀 [4/4] Computing DIRE Reconstruction Error...")
        yield "Analyzing...", "—", "", status
        r_score = recon_analyzer.calculate_dire(image)
        status = log(f"   → DIRE score: {r_score:.4f}")
        yield "Analyzing...", "—", "", status

        final_score = fusion_layer.fuse(f_score, n_score, r_score)
        explanation = fusion_layer.get_explanation({
            'frequency': f_score, 'noise': n_score, 'reconstruction': r_score
        })

    label = "🤖 AI GENERATED" if final_score > fusion_layer.threshold else "✅ REAL / AUTHENTIC"
    confidence = f"{final_score * 100:.2f}%"

    status = log(f"\n{'='*40}")
    status = log(f"🏁 RESULT  : {label}")
    status = log(f"📈 SCORE   : {confidence}")
    status = log(f"{'='*40}")
    yield label, confidence, explanation, "\n".join(logs)


# ── Gradio UI ────────────────────────────────────────────────────────────────
with gr.Blocks(title="ChronoTrace AI — Detection System", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
# 🔍 ChronoTrace AI
### AI-Generated Media Detection via Intrinsic Mathematical Fingerprints
""")

    with gr.Row():
        with gr.Column(scale=1):
            input_file = gr.File(label="📁 Upload Image or Video")
            submit_btn = gr.Button("🔬 Analyze Media", variant="primary", size="lg")

        with gr.Column(scale=1):
            output_label = gr.Textbox(label="🎯 Detection Result", interactive=False)
            output_confidence = gr.Textbox(label="📈 AI Confidence Score", interactive=False)
            output_explanation = gr.Textbox(label="🔎 Artifact Explanation", interactive=False, lines=3)

    gr.Markdown("### 📋 Analysis Log")
    output_log = gr.Textbox(
        label="Live Status",
        interactive=False,
        lines=16,
        max_lines=30,
    )

    submit_btn.click(
        fn=process_media,
        inputs=input_file,
        outputs=[output_label, output_confidence, output_explanation, output_log],
    )

if __name__ == "__main__":
    demo.launch(share=False)
