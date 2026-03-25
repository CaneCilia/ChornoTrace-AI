import cv2
import numpy as np
from scipy import ndimage
from skimage.restoration import denoise_nl_means, estimate_sigma

class NoiseAnalyzer:
    def __init__(self):
        pass

    def estimate_noise_residual(self, image):
        """Estimate the noise component of an image by subtracting a denoised version."""
        if len(image.shape) == 3:
            image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            image_gray = image
            
        # Use a simple median filter or NLM for estimation
        denoised = cv2.medianBlur(image_gray, 3)
        residual = image_gray.astype(np.float32) - denoised.astype(np.float32)
        return residual

    def calculate_nci(self, image):
        """Calculate the Noise Consistency Index (NCI).
        Natural images tend to have noise distributions consistent with shot noise (Poisson/Gaussian).
        AI-generated images often have overly uniform or structured noise.
        """
        residual = self.estimate_noise_residual(image)
        
        # Statistical properties of the residual
        std = np.std(residual)
        mean = np.mean(residual)
        kurt = self._kurtosis(residual)
        
        # NCI logic: lower entropy/variance in residual often indicates synthetic distribution
        # This is a simplified proxy for the proposed NCI
        entropy = self._entropy(residual)
        
        # Score normalization (stub for actual research-based formula)
        nci_score = np.clip(entropy / (std + 1e-6), 0, 1)
        return nci_score

    def _kurtosis(self, x):
        m2 = np.mean((x - np.mean(x))**2)
        m4 = np.mean((x - np.mean(x))**4)
        return m4 / (m2**2 + 1e-8) - 3

    def _entropy(self, x):
        # Histogram-based entropy
        hist, _ = np.histogram(x, bins=256, range=(-50, 50))
        hist = hist / (np.sum(hist) + 1e-8)
        return -np.sum(hist * np.log2(hist + 1e-8))
