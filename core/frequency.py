import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.fftpack import dct

class FrequencyAnalyzer:
    def __init__(self):
        pass

    def get_dct2d(self, image):
        """Compute the 2D Discrete Cosine Transform of an image."""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Convert to float32
        img_float = np.float32(image)
        
        # Apply 2D DCT
        dct_coeffs = dct(dct(img_float.T, norm='ortho').T, norm='ortho')
        return dct_coeffs

    def get_fft2d(self, image):
        """Compute the 2D Fast Fourier Transform and its magnitude spectrum."""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        f = np.fft.fft2(image)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
        return magnitude_spectrum

    def analyze_checkerboard(self, image):
        """Detect potential checkerboard artifacts in the frequency domain."""
        dct_coeffs = self.get_dct2d(image)
        # GANs often show peaks at fixed intervals in the high-frequency regions
        # We can look for periodic spikes in the magnitude spectrum
        mag = np.abs(dct_coeffs)
        
        # Simple heuristic: measure the energy in the high-frequency corners
        h, w = mag.shape
        high_freq_region = mag[h//2:, w//2:]
        mean_high = np.mean(high_freq_region)
        
        return mean_high

class FrequencyAttentionBlock(nn.Module):
    """A learnable frequency-aware attention module as proposed in the plan."""
    def __init__(self, in_channels):
        super(FrequencyAttentionBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(),
            nn.Linear(in_channels // 4, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x is assumed to be spatial features, but we could also feed frequency features
        b, c, h, w = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
