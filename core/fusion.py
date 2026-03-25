import numpy as np

class FusionLayer:
    def __init__(self):
        # Weights for different signals (can be learned, but starting with heuristics)
        self.weights = {
            'frequency': 0.25,
            'noise': 0.20,
            'reconstruction': 0.35,
            'temporal': 0.20  # Only for video
        }
        # Threshold for classification
        self.threshold = 0.65

    def fuse(self, frequency_score, noise_score, reconstruction_score, temporal_score=None):
        """Combine multiple detection signals into a single confidence score."""
        
        # Normalize scores to [0, 1] if not already
        # High score means more likely AI
        
        # 1. Frequency: High energy in high-freq is suspicious
        s_freq = np.clip(frequency_score / 100.0, 0, 1) 
        
        # 2. Noise: Low NCI (synthetic distribution) is suspicious
        s_noise = 1.0 - noise_score 
        
        # 3. Reconstruction: Low DIRE (in-distribution for model) is suspicious
        s_recon = 1.0 - np.clip(reconstruction_score * 10.0, 0, 1)
        
        total_score = (
            s_freq * self.weights['frequency'] +
            s_noise * self.weights['noise'] +
            s_recon * self.weights['reconstruction']
        )
        
        if temporal_score is not None:
            # 4. Temporal: High TCS (jitter) is suspicious
            s_temp = np.clip(temporal_score / 10.0, 0, 1)
            # Re-normalize weights if video
            norm_factor = sum(self.weights.values())
            total_score = (total_score + s_temp * self.weights['temporal']) / norm_factor
        else:
            # Re-normalize for image only
            norm_factor = self.weights['frequency'] + self.weights['noise'] + self.weights['reconstruction']
            total_score = total_score / norm_factor
            
        return total_score

    def get_explanation(self, scores):
        explanations = []
        if scores.get('frequency', 0) > 0.5:
            explanations.append("Unnatural frequency artifacts detected (checkerboard patterns).")
        if scores.get('noise', 1) < 0.4:
            explanations.append("Synthetic noise distribution identified (Noise Consistency Index).")
        if scores.get('reconstruction', 1) < 0.05:
            explanations.append("Image is highly consistent with diffusion model reconstruction (DIRE).")
        if scores.get('temporal') is not None and scores['temporal'] > 0.5:
            explanations.append("Temporal inconsistencies/jitter detected in video frames.")
            
        return " ".join(explanations) if explanations else "No significant AI artifacts detected."
