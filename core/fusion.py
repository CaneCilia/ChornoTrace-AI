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

    def _normalize_scores(self, frequency_score, noise_score, reconstruction_score, temporal_score=None):
        """Return normalized [0,1] per-module AI-likelihood scores."""
        s_freq  = float(np.clip(frequency_score / 100.0, 0, 1))
        s_noise = float(1.0 - noise_score)
        s_recon = float(1.0 - np.clip(reconstruction_score * 10.0, 0, 1))
        s_temp  = float(np.clip(temporal_score / 10.0, 0, 1)) if temporal_score is not None else None
        return s_freq, s_noise, s_recon, s_temp

    def fuse(self, frequency_score, noise_score, reconstruction_score, temporal_score=None):
        """Combine multiple detection signals into a single confidence score."""
        s_freq, s_noise, s_recon, s_temp = self._normalize_scores(
            frequency_score, noise_score, reconstruction_score, temporal_score
        )

        total_score = (
            s_freq  * self.weights['frequency'] +
            s_noise * self.weights['noise'] +
            s_recon * self.weights['reconstruction']
        )

        if s_temp is not None:
            norm_factor = sum(self.weights.values())
            total_score = (total_score + s_temp * self.weights['temporal']) / norm_factor
        else:
            norm_factor = self.weights['frequency'] + self.weights['noise'] + self.weights['reconstruction']
            total_score = total_score / norm_factor

        return total_score

    def fuse_detailed(self, frequency_score, noise_score, reconstruction_score, temporal_score=None):
        """Same as fuse(), but also returns the intermediate normalized scores per module.

        Returns
        -------
        dict
            {
              'total': float,          # overall AI-likelihood [0,1]
              'breakdown': {
                  'Frequency':      float,
                  'Noise':          float,
                  'Reconstruction': float,
                  'Temporal':       float | None,
              }
            }
        """
        s_freq, s_noise, s_recon, s_temp = self._normalize_scores(
            frequency_score, noise_score, reconstruction_score, temporal_score
        )

        total_score = (
            s_freq  * self.weights['frequency'] +
            s_noise * self.weights['noise'] +
            s_recon * self.weights['reconstruction']
        )

        if s_temp is not None:
            norm_factor = sum(self.weights.values())
            total_score = (total_score + s_temp * self.weights['temporal']) / norm_factor
        else:
            norm_factor = self.weights['frequency'] + self.weights['noise'] + self.weights['reconstruction']
            total_score = total_score / norm_factor

        return {
            'total': float(total_score),
            'breakdown': {
                'Frequency':      round(s_freq,  4),
                'Noise':          round(s_noise, 4),
                'Reconstruction': round(s_recon, 4),
                'Temporal':       round(s_temp,  4) if s_temp is not None else None,
            }
        }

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
