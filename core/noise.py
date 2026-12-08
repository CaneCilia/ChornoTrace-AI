import cv2
import numpy as np
from scipy import ndimage


class NoiseAnalyzer:
    """
    Robust Noise Consistency Index (NCI) for AI vs. real image detection.

    Three complementary signals, each in [0, 1] where HIGH = more AI-like:

    1. Local Variance Uniformity (LVU)
       Real photos have spatially non-uniform noise (more noise in dark regions,
       less in highlights — shot noise pattern).  AI images have more uniform
       synthetic noise across regions → higher LVU → higher AI score.

    2. Noise Kurtosis Deviation (NKD)
       Real camera noise follows a near-Gaussian distribution (kurtosis ≈ 0).
       AI images often produce residuals with either very heavy or very light
       tails.  We measure |kurtosis| normalized to [0,1].

    3. High-Pass Residual Gradient Coherence (HPGC)
       Real images have incoherent (chaotic) noise gradients.
       AI images often show slightly structured residuals → more coherent
       gradient field → higher score.

    calculate_nci() returns a composite score in [0, 1]. HIGH = more AI-like.
    """

    def __init__(self, block_size: int = 16):
        self.block_size = block_size

    # ------------------------------------------------------------------ helpers
    def _noise_residual(self, image):
        """Estimate noise residual by subtracting a denoised version."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        denoised = cv2.medianBlur(gray, 3)
        return gray.astype(np.float32) - denoised.astype(np.float32)

    def _high_pass(self, image):
        """Sharper high-pass using Laplacian."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            gray = image.astype(np.float32)
        return cv2.Laplacian(gray, cv2.CV_32F)

    # ------------------------------------------------------------------ signal 1
    def _local_variance_uniformity(self, residual):
        """
        Measure how uniform local noise variance is across the image.
        High uniformity → more AI-like.
        Returns [0, 1].
        """
        h, w = residual.shape
        bs = self.block_size
        variances = []
        for r in range(0, h - bs, bs):
            for c in range(0, w - bs, bs):
                block = residual[r:r+bs, c:c+bs]
                variances.append(np.var(block))

        if len(variances) < 2:
            return 0.5

        variances = np.array(variances, dtype=np.float32)
        mean_var = np.mean(variances) + 1e-8
        cv = np.std(variances) / mean_var  # coeff of variation

        # Real photos: high cv (non-uniform noise).  AI: low cv.
        # Typical real photos: cv ~ 1-5;  AI: cv ~ 0.1-0.5
        # Boost AI detection: be more aggressive on uniform noise
        lvu = float(np.clip(1.0 - cv / 2.5, 0, 1))
        return lvu

    # ------------------------------------------------------------------ signal 2
    def _kurtosis_deviation(self, residual):
        """
        |excess kurtosis| of the noise residual.
        Real Gaussian noise: kurtosis ≈ 0.
        AI residuals often deviate strongly → higher score.
        Returns [0, 1].
        """
        x = residual.ravel()
        m2 = np.mean((x - np.mean(x))**2)
        m4 = np.mean((x - np.mean(x))**4)
        kurt = m4 / (m2**2 + 1e-8) - 3.0  # excess kurtosis
        # Map |kurt| to [0,1]; typical range 0-20
        nkd = float(np.clip(abs(kurt) / 20.0, 0, 1))
        return nkd

    # ------------------------------------------------------------------ signal 3
    def _gradient_coherence(self, residual):
        """
        Gradient coherence of the high-pass residual.
        Real images: chaotic, incoherent gradients → low coherence.
        AI images:   slightly structured residuals → higher coherence.
        Returns [0, 1].
        """
        gx = cv2.Sobel(residual, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(residual, cv2.CV_32F, 0, 1, ksize=3)

        # Gradient direction consistency via circular statistics
        angles = np.arctan2(gy, gx)  # -π to π
        # Mean resultant length R ∈ [0,1]: 1 = all same direction, 0 = uniform
        R = float(np.abs(np.mean(np.exp(1j * angles))))
        # Boost slightly: real photos R ~ 0.05-0.20, AI ~ 0.20-0.50
        return float(np.clip((R - 0.05) / 0.45, 0, 1))

    # ------------------------------------------------------------------ public
    def calculate_nci(self, image):
        """
        Composite Noise Consistency Index. Returns [0, 1] where HIGH = more AI.
        """
        residual = self._noise_residual(image)

        lvu  = self._local_variance_uniformity(residual)   # [0,1] high=AI
        nkd  = self._kurtosis_deviation(residual)           # [0,1] high=AI
        hpgc = self._gradient_coherence(residual)           # [0,1] high=AI

        composite = lvu * 0.45 + nkd * 0.30 + hpgc * 0.25
        return float(np.clip(composite, 0, 1))

    # ------------------------------------------------------------------ back-compat
    def estimate_noise_residual(self, image):
        return self._noise_residual(image)
