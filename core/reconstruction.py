import torch
import numpy as np
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline

class ReconstructionAnalyzer:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        # Using a small SD model for DIRE-inspired reconstruction
        # Note: In a real environment, we'd use a specific pre-trained model path
        self.model_id = "runwayml/stable-diffusion-v1-5" 
        try:
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32
            ).to(device)
        except Exception as e:
            print(f"Error loading diffusion model: {e}. Falling back to CPU/dummy.")
            self.pipe = None

    def calculate_dire(self, image_input):
        """Calculate Diffusion Reconstruction Error (DIRE)."""
        if self.pipe is None:
            return 0.5 # Default score if no model
            
        if isinstance(image_input, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))
        else:
            image = image_input

        # 1. Add noise and reconstruct
        # For DIRE, we use a very low strength to see if the model "recognizes" its own pixels
        reconstructed = self.pipe(
            prompt="", 
            image=image, 
            strength=0.1, 
            guidance_scale=0,
            output_type="np"
        ).images[0]

        # 2. Measure divergence
        orig_np = np.array(image.resize((512, 512))) / 255.0
        recon_np = reconstructed
        
        # Multi-scale error (pixel space for now)
        mse = np.mean((orig_np - recon_np) ** 2)
        
        # AI images should have LOWER recon error than real ones 
        # (because they are in-distribution for the model)
        return mse

    def pixel_error_map(self, orig, recon):
        return np.abs(orig - recon)
