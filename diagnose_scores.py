import numpy as np
import cv2
from core.frequency import FrequencyAnalyzer
from core.noise import NoiseAnalyzer
from core.reconstruction import ReconstructionAnalyzer
from core.fusion import FusionLayer

# create a synthetic realistic-like image: gradient + fine texture
img = np.tile(np.linspace(50, 200, 256, dtype=np.uint8), (256, 1))
noise = (np.random.randn(256, 256) * 8).astype(np.int16)
img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

freq = FrequencyAnalyzer().analyze_checkerboard(img)
noise_s = NoiseAnalyzer().calculate_nci(img)
recon = ReconstructionAnalyzer().calculate_dire(img)
fuse = FusionLayer().fuse_detailed(freq, noise_s, recon)
print('freq', freq, 'noise', noise_s, 'recon', recon, 'total', fuse['total'], 'breakdown', fuse['breakdown'])
