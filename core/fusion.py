import numpy as np

class FusionLayer:
    def __init__(self):
        # Weights for different signals (reconstruction is the strongest AI fingerprint)
        self.weights = {
            'frequency': 0.10,
            'noise': 0.25,
            'reconstruction': 0.55,  # Boosted: DIRE is the most reliable AI signal
            'temporal': 0.10,   # Only for video
        }
        # Classification threshold (0.45 = more sensitive to AI detection)
        self.threshold = 0.45

    def _normalize_scores(self, frequency_score, noise_score, reconstruction_score, temporal_score=None):
        """
        Normalize raw analyzer outputs to [0, 1] where HIGH = more AI-like.

        frequency_score : composite [0, 100] from FrequencyAnalyzer (HIGH=AI)
        noise_score     : composite [0,   1] from NoiseAnalyzer      (HIGH=AI)
        reconstruction_score: DIRE [0, 1] from ReconstructionAnalyzer (LOW=AI, so invert)
        temporal_score  : TCS [0..∞] from TemporalAnalyzer            (HIGH=AI)
        """
        s_freq  = float(np.clip(frequency_score / 100.0, 0, 1))
        s_noise = float(np.clip(noise_score, 0, 1))                      # already high=AI
        # Follow projectplan.md requirements: low DIRE reconstruction error => high AI-likelihood.
        s_recon = float(1.0 - np.clip(reconstruction_score, 0, 1))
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
        """
        scores dict uses RAW analyzer outputs (not normalized).
        Thresholds are tuned to the new analyzers.
        """
        explanations = []
        # frequency_score raw is [0,100]; normalize for comparison
        f_norm = scores.get('frequency', 0) / 100.0
        if f_norm > 0.35:
            explanations.append(
                f"Anomalous spectral energy distribution detected (frequency score {f_norm:.2f}).")
        # noise is now high=AI directly
        if scores.get('noise', 0) > 0.35:
            explanations.append(
                f"Unnaturally uniform noise pattern detected (NCI {scores['noise']:.2f}).")
        # reconstruction raw DIRE is low=AI
        if scores.get('reconstruction', 1) < 0.50:
            explanations.append(
                f"Low reconstruction error — consistent with generative model output (DIRE {scores['reconstruction']:.4f}).")
        if scores.get('temporal') is not None and scores['temporal'] > 0.5:
            explanations.append("Temporal inconsistencies detected in video latent trajectory.")

        return " ".join(explanations) if explanations else "No significant AI artifacts detected."

