import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.fftpack import dct


class FrequencyAnalyzer:
    """
    Multi-signal frequency-domain detector.

    Three complementary signals, each in [0, 1] where HIGH = more AI-like:

    1. High-Frequency Energy Ratio (HFER)
       AI images (diffusion / GAN) tend to have LESS natural high-freq noise
       than real photos taken with a camera sensor.  A real photo has grain;
       a synthetic image has smooth plains → lower HFER → we invert so that
       low natural HF energy → high AI score.

    2. Spectral Flatness (SFM)
       Geometric mean / arithmetic mean of the power spectrum.
       Real images: pink-noise spectrum (1/f), very non-flat.
       AI images: more uniform spectrum → higher flatness → higher AI score.

    3. Azimuthal Uniformity Index (AUI)
       Real photos show directional content (edges, textures).
       Many generative models produce more isotropic (rotationally uniform)
       high-frequency patterns → lower std of azimuthal profile → higher AI score.

    analyze_checkerboard() now returns a COMPOSITE score in [0, 100] for
    back-compat with fusion.py (which divides by 100 to normalize).
    """

    def __init__(self):
        pass

    # ------------------------------------------------------------------ helpers
    def _to_gray_float(self, image):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return np.float32(image)

    def _fft_magnitude(self, gray):
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        return np.abs(fshift)

    # ------------------------------------------------------------------ signal 1
    def _high_freq_energy_ratio(self, mag):
        """
        Fraction of total spectral energy that lives in the outer 50% of the
        spectrum (high frequencies).  AI images are smoother → lower value
        → we invert so that lower = more AI.
        Returns value in [0, 1].
        """
        h, w = mag.shape
        # Binary ring mask: outer half of frequency plane
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        r = np.sqrt((Y - cy)**2 + (X - cx)**2)
        r_max = min(cy, cx)
        outer_mask = r > (r_max * 0.5)

        total_energy = np.sum(mag**2) + 1e-8
        outer_energy = np.sum((mag * outer_mask)**2)
        hfer = outer_energy / total_energy          # real photos: higher

        # Invert: low HFER → high AI-likelihood
        return float(np.clip(1.0 - hfer * 2.5, 0, 1))

    # ------------------------------------------------------------------ signal 2
    def _spectral_flatness(self, mag):
        """
        Spectral Flatness Measure (SFM): geo_mean / arith_mean of power.
        1/f spectra (real photos) → very low SFM.
        Flatter spectra (AI)      → higher SFM.
        Returns value in [0, 1].
        """
        power = mag.ravel()**2 + 1e-8
        log_mean = np.mean(np.log(power))
        arith_mean = np.mean(power)
        sfm = np.exp(log_mean) / arith_mean        # in (0, 1)
        # Scale: typical real ~ 0-0.05, AI ~0.05-0.3
        return float(np.clip(sfm * 5.0, 0, 1))

    # ------------------------------------------------------------------ signal 3
    def _azimuthal_uniformity(self, mag):
        """
        Compute the azimuthal (angular) profile of the magnitude spectrum.
        High std → directional content (real photos, edges).
        Low std  → isotropic/rotationally symmetric → more AI-like.
        Returns value in [0, 1] where 1 = more uniform = more AI.
        """
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        angles = np.degrees(np.arctan2(Y - cy, X - cx)) % 180  # 0-180
        n_bins = 36
        bin_means = []
        for i in range(n_bins):
            lo, hi = i * (180 / n_bins), (i + 1) * (180 / n_bins)
            mask = (angles >= lo) & (angles < hi)
            if mask.any():
                bin_means.append(np.mean(mag[mask]))
        if not bin_means:
            return 0.0
        std_az = np.std(bin_means)
        mean_az = np.mean(bin_means) + 1e-8
        cv = std_az / mean_az                      # coeff of variation
        # Real photos → high cv; AI → low cv
        return float(np.clip(1.0 - cv * 2.0, 0, 1))

    # ------------------------------------------------------------------ public
    def analyze_checkerboard(self, image):
        """
        Composite frequency-domain AI-likelihood score.
        Returns a value in [0, 100] (fusion.py divides by 100).
        High → more AI-like.
        """
        gray = self._to_gray_float(image)
        mag  = self._fft_magnitude(gray)

        hfer  = self._high_freq_energy_ratio(mag)   # [0,1] high=AI
        sfm   = self._spectral_flatness(mag)         # [0,1] high=AI
        aui   = self._azimuthal_uniformity(mag)      # [0,1] high=AI

        composite = (hfer * 0.4 + sfm * 0.35 + aui * 0.25) * 100.0
        return float(composite)

    # kept for back-compat
    def get_dct2d(self, image):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        img_float = np.float32(image)
        return dct(dct(img_float.T, norm='ortho').T, norm='ortho')

    def get_fft2d(self, image):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        f = np.fft.fft2(image)
        fshift = np.fft.fftshift(f)
        return 20 * np.log(np.abs(fshift) + 1e-8)


class FrequencyAttentionBlock(nn.Module):
    """Learnable frequency-aware attention module."""
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.pool  = nn.AdaptiveAvgPool2d(1)
        self.fc    = nn.Sequential(
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(),
            nn.Linear(in_channels // 4, in_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, h, w = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
