import numpy as np
import cv2
import os
from core.frequency import FrequencyAnalyzer
from core.noise import NoiseAnalyzer
from core.reconstruction import ReconstructionAnalyzer
from core.fusion import FusionLayer

# Create test images
os.makedirs('data', exist_ok=True)

# Real-like image: gradient with noise
real_img = np.tile(np.linspace(50, 200, 256, dtype=np.uint8), (256, 1))
noise = (np.random.randn(256, 256) * 12).astype(np.int16)
real_img = np.clip(real_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
real_img = cv2.cvtColor(real_img, cv2.COLOR_GRAY2BGR)
cv2.imwrite('data/real_sample.jpg', real_img)

# AI-like image: smooth gradient
ai_img = np.tile(np.linspace(50, 200, 256, dtype=np.uint8), (256, 1))
ai_img = cv2.GaussianBlur(ai_img, (31, 31), 15)
ai_img = cv2.cvtColor(ai_img, cv2.COLOR_GRAY2BGR)
cv2.imwrite('data/ai_sample.jpg', ai_img)

print('Test images created in data/')

# Test the analyzers
freq_analyzer = FrequencyAnalyzer()
noise_analyzer = NoiseAnalyzer()
recon_analyzer = ReconstructionAnalyzer()
fusion_layer = FusionLayer()

for label, img_path in [('REAL', 'data/real_sample.jpg'), ('AI', 'data/ai_sample.jpg')]:
    img = cv2.imread(img_path)
    freq = freq_analyzer.analyze_checkerboard(img)
    noise_s = noise_analyzer.calculate_nci(img)
    recon = recon_analyzer.calculate_dire(img)
    fused = fusion_layer.fuse_detailed(freq, noise_s, recon)
    verdict = "🤖 AI GENERATED" if fused['total'] > fusion_layer.threshold else "✅ REAL / AUTHENTIC"
    print(f'{label} sample:')
    print(f'  Frequency: {freq:.2f}')
    print(f'  Noise (NCI): {noise_s:.3f}')
    print(f'  Reconstruction (DIRE): {recon:.3f}')
    print(f'  Total Score: {fused["total"]:.3f}')
    print(f'  Verdict: {verdict}')
    print(f'  Breakdown: {fused["breakdown"]}')
    print()