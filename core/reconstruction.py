import cv2
import torch
import numpy as np
from PIL import Image

try:
    from diffusers import StableDiffusionImg2ImgPipeline
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

class ReconstructionAnalyzer:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.pipe = None
        if not DIFFUSERS_AVAILABLE:
            print("[ReconstructionAnalyzer] diffusers not installed. Using default score.")
            return
        self.model_id = "runwayml/stable-diffusion-v1-5"
        try:
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            ).to(device)
            print(f"[ReconstructionAnalyzer] Model loaded on {device}.")
        except Exception as e:
            print(f"[ReconstructionAnalyzer] Could not load model: {e}. Using default score.")
            self.pipe = None

    def calculate_dire(self, image_input):
        """Calculate Diffusion Reconstruction Error (DIRE)."""
        if self.pipe is None:
            return 0.5  # Default score when model is unavailable

        if isinstance(image_input, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))
        else:
            image = image_input

        reconstructed = self.pipe(
            prompt="",
            image=image,
            strength=0.1,
            guidance_scale=0,
            output_type="np"
        ).images[0]

        orig_np = np.array(image.resize((512, 512))) / 255.0
        recon_np = reconstructed
        mse = np.mean((orig_np - recon_np) ** 2)
        return mse

    def pixel_error_map(self, orig, recon):
        return np.abs(orig - recon)
