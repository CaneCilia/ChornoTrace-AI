# ChronoTrace_AI 🔍

> **A research-driven AI-generated media detection framework** — identifying synthetic images and videos by targeting intrinsic generation artifacts, not just surface-level features.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat-square&logo=pytorch)
![Gradio](https://img.shields.io/badge/Gradio-UI-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 📖 Overview

ChronoTrace_AI is a multi-domain detection system that analyzes media at the **mathematical level** — targeting the hidden statistical fingerprints left behind by GANs and diffusion models. Unlike approaches that rely purely on pre-trained classifiers, this framework is designed to remain robust as generative AI continues to evolve.

> This implementation follows the requirements and feature design described in `projectplan.md`, including NCI, DIRE-inspired reconstruction, frequency forensics, and TCS video analysis.

---

## 🧠 Detection Techniques

### 🌀 DIRE — Diffusion Reconstruction Error
AI-generated images reconstruct near-perfectly when passed through a diffusion model (they are "in-distribution"). Real photographs produce high reconstruction error. ChronoTrace_AI measures this divergence as a strong authenticity signal.

### 📊 NCI — Noise Consistency Index *(Novel Metric)*
Natural images contain noise consistent with real-world shot noise (Poisson/Gaussian). AI-generated images exhibit overly smooth or artificially structured noise patterns. NCI quantifies how "natural" an image's noise distribution is.

### 🔢 Frequency Domain Forensics (DCT/FFT)
Convolutional upsampling in GANs introduces invisible checkerboard patterns. By analysing the Discrete Cosine Transform (DCT) and Fast Fourier Transform (FFT) spectra, ChronoTrace_AI detects these unnatural high-frequency artifacts.

### 🎞️ TCS — Temporal Curvature Score *(Novel Metric, Video Only)*
AI video generators fail to maintain frame-to-frame physical consistency. Frames are projected into a latent embedding space and their trajectory over time is analysed — real videos form smooth linear paths; AI videos produce nonlinear, jittery trajectories.

---

## 🏗️ Architecture

```
Input (Image / Video)
        │
        ├── Frequency Analyzer   → DCT/FFT checkerboard detection
        ├── Noise Analyzer       → Noise Consistency Index (NCI)
        ├── Reconstruction Analyzer → DIRE-inspired reconstruction error
        └── Temporal Analyzer    → TCS latent trajectory (video only)
                │
                ▼
          Fusion Layer
     (weighted confidence score)
                │
                ▼
     Result: REAL / AI GENERATED
     + Confidence % + Explanation
```

---

## 📦 Project Structure

```
ChronoTrace_AI/
├── app.py                   # Gradio web interface & inference pipeline
├── requirements.txt         # Python dependencies
├── projectplan.md           # Full research proposal & system design
├── core/
│   ├── frequency.py         # DCT/FFT frequency domain analysis
│   ├── noise.py             # Noise Consistency Index (NCI)
│   ├── reconstruction.py    # DIRE-inspired reconstruction error
│   ├── temporal.py          # Temporal Curvature Score (TCS) for video
│   └── fusion.py            # Multi-signal fusion layer
└── data/                    # Sample media for testing
```

---

## ⚙️ Setup

### Prerequisites
- Python 3.9+
- CUDA-compatible GPU *(recommended for reconstruction analysis)*

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/ChronoTrace_AI.git
cd ChronoTrace_AI

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
python app.py
```

Open your browser at **http://localhost:7860** and upload any image or video file.

### Supported Formats
| Type  | Formats                        |
|-------|--------------------------------|
| Image | `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp` |
| Video | `.mp4`, `.avi`, `.mov`, `.mkv` |

---

## 📤 Output

| Field | Description |
|-------|-------------|
| **Detection Result** | `REAL / AUTHENTIC` or `AI GENERATED` |
| **AI Confidence Score** | Percentage likelihood of synthetic origin |
| **Artifact Explanation** | Which signals triggered the detection |

---

## Result

![ChronoTrace Interface](docs/images/overview.png)

![Live Analysis Result](docs/images/result-1.png)

![Detection Result](docs/images/result-2.png)

---

## � Documentation

For a full usage guide and explanation of how the detection score is scaled and classified, see `docs/guide.md`.

---

## �🔬 Research Background

This project is inspired by and extends:
- **DIRE** — *Wang et al., "DIRE for Diffusion-Generated Image Detection", ICCV 2023*
- **FIND** — Noise-perturbation based natural distribution learning
- **Frequency forensics** — GAN upsampling artifact detection via DCT
- **Perceptual Straightening** — Temporal trajectory analysis in latent space

---

## 📋 Requirements

```
torch
torchvision
transformers
opencv-python
numpy
scipy
gradio
matplotlib
scikit-image
diffusers
accelerate
```

---

## 🗺️ Roadmap

- [x] Frequency domain analysis (DCT/FFT)
- [x] Noise Consistency Index (NCI)
- [x] DIRE-inspired reconstruction error
- [x] Temporal Curvature Score (TCS) for video
- [x] Gradio web interface
- [ ] Custom ViT-based hybrid model (trained from scratch)
- [ ] Robustness augmentation pipeline (JPEG, blur, resize)
- [ ] Dynamic thresholding with precision-recall tuning
- [ ] Hugging Face Spaces deployment
- [ ] Benchmarking on FaceForensics++ and DiffusionForensics datasets

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 👤 Author

Built as part of an original research initiative into AI-generated media forensics.
