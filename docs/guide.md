# ChronoTrace_AI Guide

This guide explains how the system analyzes and scales detection values, and how the final `REAL / AUTHENTIC` vs `AI GENERATED` decision is made.

## 1. Detection Flow

### Image detection
- Spatial analysis: noise consistency and reconstruction error.
- Frequency analysis: DCT/FFT spectral artifacts.
- Final decision: fusion of all module signals.

### Video detection
- Frame sampling: extract a limited number of frames (10 frames total, 5 frames used for per-frame analysis).
- Per-frame classification: compute frequency, noise, and reconstruction scores per selected frame.
- Temporal analysis: compute Temporal Curvature Score (TCS) across the full frame sequence.
- Aggregate decision: average per-frame spatial/frequency signals plus temporal consistency.

## 2. Score scales and meanings

### Frequency score
- Raw value range: **0 to 100**.
- Higher value = more AI-like.
- Normalized for fusion: `frequency / 100` → **0.0 to 1.0**.

### Noise Consistency Index (NCI)
- Raw value range: **0.0 to 1.0**.
- Higher value = more AI-like.
- Typical behavior:
  - `0.0–0.25` → natural noise, likely real
  - `0.25–0.50` → weak AI signal
  - `0.50–1.00` → stronger AI noise pattern

### DIRE reconstruction score
- Raw value range: **0.0 to 1.0**.
- Lower value = more AI-like (low reconstruction error).
- Higher value = more real-like (high reconstruction error).
- In fusion, the score is inverted so the AI-likelihood scale is consistent with the other signals.

### Temporal Curvature Score (TCS)
- Raw value range: **0.0 to ∞**.
- Higher value = more AI-like temporal instability.
- The implementation clips and normalizes this value into a **0.0 to 1.0** range for fusion.
- A higher TCS indicates a jittery latent trajectory, which is more likely for AI-generated video.

## 3. Final classification scale

The fusion layer combines normalized module values into a single confidence score in the range **0.0 to 1.0**.

| Final score | Classification |
|-------------|----------------|
| `0.00–0.25` | Strong `REAL / AUTHENTIC` |
| `0.25–0.50` | Leaning `REAL / AUTHENTIC` |
| `0.50` | Decision boundary |
| `0.50–0.75` | Leaning `AI GENERATED` |
| `0.75–1.00` | Strong `AI GENERATED` |

### Threshold
- The model uses a decision threshold of **0.50**.
- If the combined score is above `0.50`, the result is `AI GENERATED`.
- If the score is `0.50` or below, the result is `REAL / AUTHENTIC`.

## 4. How to interpret per-module values

A real image should usually show:
- Frequency: lower to moderate
- Noise: lower
- Reconstruction: higher
- TCS: lower (for video)

An AI image should usually show:
- Frequency: higher or anomalous spectral artifacts
- Noise: higher (uniform/artificial noise)
- Reconstruction: lower (easy to reconstruct)
- TCS: higher (temporal jitter for video)

## 5. Example interpretation

If the system produces:
- Frequency = `0.40`
- Noise = `0.75`
- Reconstruction = `0.03`
- Final score = `0.82`

Then the image is classified as **AI GENERATED** because the combined evidence is strong.

If the system produces:
- Frequency = `0.40`
- Noise = `0.44`
- Reconstruction = `0.68`
- Final score = `0.35`

Then the image is classified as **REAL / AUTHENTIC** because the reconstruction error and noise pattern favor a real photo.

## 6. Practical note

The guide helps you understand the scale values. If a result feels wrong, compare the raw module scores in the app summary to see which signal is dominating the decision.

For video, the temporal score is especially important: it distinguishes real sequential motion from AI-generated frame instability.
