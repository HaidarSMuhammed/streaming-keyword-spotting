"""Chunked inference from raw audio: sample buffer, feature buffer and model state."""
import torch

from .features import HOP, N_MELS, WIN, log_mel, num_frames
from .model import SUB


class Streamer:
    def __init__(self, model, batch=1, dtype=torch.float32):
        if not model.causal:
            raise ValueError("streaming needs a causal model")
        self.model = model.eval()
        self.audio = torch.zeros(batch, 0, dtype=dtype)
        self.feats = torch.zeros(batch, 0, N_MELS, dtype=dtype)
        self.state = None

    @torch.no_grad()
    def push(self, samples):
        """samples (B, n), any n. Returns logits (B, new_frames, classes), possibly empty."""
        self.audio = torch.cat([self.audio, samples], 1)
        n = num_frames(self.audio.shape[1])
        if n:
            new = log_mel(self.audio[:, :WIN + (n - 1) * HOP])
            self.feats = torch.cat([self.feats, new], 1)
            self.audio = self.audio[:, n * HOP:]
        m = self.feats.shape[1] // SUB * SUB
        if not m:
            return self.audio.new_zeros(self.audio.shape[0], 0, self.model.head.out_features)
        logits, self.state = self.model(self.feats[:, :m], self.state)
        self.feats = self.feats[:, m:]
        return logits
