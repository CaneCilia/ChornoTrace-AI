import cv2, numpy as np, sys
from core.frequency import FrequencyAnalyzer
from core.noise import NoiseAnalyzer
from core.reconstruction import ReconstructionAnalyzer
from core.fusion import FusionLayer

freq   = FrequencyAnalyzer()
noise  = NoiseAnalyzer()
recon  = ReconstructionAnalyzer()
fusion = FusionLayer()

img = np.zeros((256,256,3), dtype=np.uint8)
for i in range(256):
    img[i,:] = (max(0,int(180-i*0.3)), max(0,int(140-i*0.2)), max(0,int(120-i*0.1)))

f_score = freq.analyze_checkerboard(img)
n_score = noise.calculate_nci(img)
r_score = recon.calculate_dire(img)

lines = [
    f"f_score (raw freq)  : {f_score:.6f}",
    f"n_score (raw NCI)   : {n_score:.6f}",
    f"r_score (raw DIRE)  : {r_score:.6f}",
]
detail = fusion.fuse_detailed(f_score, n_score, r_score)
lines += [
    f"Normalized s_freq   : {detail['breakdown']['Frequency']}",
    f"Normalized s_noise  : {detail['breakdown']['Noise']}",
    f"Normalized s_recon  : {detail['breakdown']['Reconstruction']}",
    f"TOTAL score         : {detail['total']:.6f}",
    f"Threshold           : {fusion.threshold}",
    "Result: " + ("AI GENERATED" if detail['total'] > fusion.threshold else "REAL / AUTHENTIC"),
]

with open("diag_out.txt", "w") as f:
    f.write("\n".join(lines))
print("done")
