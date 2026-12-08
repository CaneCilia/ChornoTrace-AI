import cv2
import torch
import numpy as np
from PIL import Image
from scipy.fftpack import dct, idct


class ReconstructionAnalyzer:
    """
    Lightweight DIRE-inspired Reconstruction Error Analysis.

    Instead of using a full diffusion model (which requires large downloads),
    we implement a DCT-based compression-reconstruction pipeline:
      1. Convert image to frequency domain (DCT)
      2. Apply a 'reconstruction' by zeroing weak high-frequency coefficients
         (simulating what a generative model would 'fill in')
      3. Invert back to pixel space (IDCT)
      4. Measure multi-scale pixel error between original and reconstructed

    Key insight: AI-generated images have more redundant/structured frequency
    patterns, so their reconstruction error is LOWER than real photos.
    """

    def __init__(self, quality_levels=(10, 30, 60)):
        """
        quality_levels: JPEG quality levels used for multi-scale reconstruction.
        Lower quality = more aggressive lossy reconstruction.
        """
        self.quality_levels = quality_levels

    def _dct2(self, block):
        return dct(dct(block.T, norm='ortho').T, norm='ortho')

    def _idct2(self, block):
        return idct(idct(block.T, norm='ortho').T, norm='ortho')

    def _dct_reconstruct(self, image_gray, keep_ratio=0.15):
        """
        Reconstruct image by zeroing the weakest (keep_ratio * 100)% 
        high-frequency DCT coefficients, then inverting.
        """
        img_float = np.float32(image_gray)
        coeffs = self._dct2(img_float)

        # Zero out low-energy high-frequency components
        threshold = np.percentile(np.abs(coeffs), (1 - keep_ratio) * 100)
        coeffs_filtered = np.where(np.abs(coeffs) >= threshold, coeffs, 0)

        reconstructed = self._idct2(coeffs_filtered)
        reconstructed = np.clip(reconstructed, 0, 255).astype(np.float32)
        return reconstructed

    def _jpeg_reconstruct(self, image, quality):
        """Reconstruct via JPEG lossy compression at a given quality."""
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, enc = cv2.imencode('.jpg', image, encode_param)
        decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return decoded.astype(np.float32)

    def calculate_dire(self, image_input):
        """
        Calculate a DIRE-inspired Reconstruction Error Score.
        Returns a value in [0, 1]:
          - LOW  score → likely AI generated (low reconstruction error)
          - HIGH score → likely real photo  (high reconstruction error)
        """
        if isinstance(image_input, np.ndarray):
            image = image_input.copy()
        else:
            image = np.array(image_input.convert('RGB'))
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Resize to standard size for consistent comparison
        image = cv2.resize(image, (256, 256))
        orig_float = image.astype(np.float32)

        errors = []

        # --- Method 1: DCT reconstruction error (grayscale) ---
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        for keep in [0.05, 0.10, 0.20]:
            recon = self._dct_reconstruct(gray, keep_ratio=keep)
            mse = np.mean((gray - recon) ** 2)
            # Normalized sigmoid-like scaling: AI reconstructs perfectly (low MSE), real has higher MSE
            errors.append(float(np.clip(mse / (mse + 80.0), 0, 1)))

        # --- Method 2: Multi-quality JPEG reconstruction error ---
        for q in self.quality_levels:
            recon_jpeg = self._jpeg_reconstruct(image, quality=q)
            mse = np.mean((orig_float - recon_jpeg) ** 2)
            # Scale more aggressively: real images have much higher JPEG error than AI
            errors.append(float(np.clip(mse / (mse + 100.0), 0, 1)))

        # --- Method 3: Non-local means denoising reconstruction ---
        denoised = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        mse_nlm = np.mean((orig_float - denoised.astype(np.float32)) ** 2)
        # NLM is aggressive on AI (smooths it further = low error)
        errors.append(float(np.clip(mse_nlm / (mse_nlm + 60.0), 0, 1)))

        # Average reconstruction error across all methods
        dire_score = float(np.mean(errors))
        return dire_score

    def pixel_error_map(self, orig, recon):
        return np.abs(orig - recon)
