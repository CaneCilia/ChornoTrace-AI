import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

class TemporalAnalyzer:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        # Use ResNet as a feature extractor for latent embeddings
        self.encoder = models.resnet18(pretrained=True).to(device)
        self.encoder.eval()
        # Remove the last FC layer to get 512-dim embedding
        self.encoder = nn.Sequential(*list(self.encoder.children())[:-1])
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def extract_frames(self, video_path, max_frames=30):
        cap = cv2.VideoCapture(video_path)
        frames = []
        count = 0
        while cap.isOpened() and count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            count += 1
        cap.release()
        return frames

    def get_latent_trajectory(self, frames):
        embeddings = []
        with torch.no_grad():
            for frame in frames:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                input_tensor = self.transform(frame_rgb).unsqueeze(0).to(self.device)
                features = self.encoder(input_tensor).squeeze().cpu().numpy()
                embeddings.append(features)
        return np.array(embeddings)

    def calculate_tcs(self, embeddings):
        """Calculate Temporal Curvature Score (TCS).
        Measures the jitter/non-linearity in the latent space trajectory.
        """
        if len(embeddings) < 3:
            return 0.0
            
        # Calculate first-order (velocity) and second-order (acceleration) derivatives
        velocity = np.diff(embeddings, axis=0)
        acceleration = np.diff(velocity, axis=0)
        
        # TCS is the norm of the acceleration (curvature/jitter)
        curvature = np.linalg.norm(acceleration, axis=1)
        tcs_score = np.mean(curvature)
        
        return float(tcs_score)
