"""Log-mel front end. No centre padding: frame t only sees samples [t*HOP, t*HOP + WIN)."""
import torch

SR, WIN, HOP, N_FFT, N_MELS = 16000, 400, 160, 512, 40
F_MIN, F_MAX = 20.0, 8000.0


def hz_to_mel(f):
    return 2595.0 * torch.log10(1.0 + f / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_mels=N_MELS, n_fft=N_FFT, sr=SR, f_min=F_MIN, f_max=F_MAX):
    """Triangular HTK-mel filters, shape (n_fft // 2 + 1, n_mels), unit peak."""
    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1, dtype=torch.float64)
    lo, hi = hz_to_mel(torch.tensor([f_min, f_max], dtype=torch.float64)).tolist()
    edges = mel_to_hz(torch.linspace(lo, hi, n_mels + 2, dtype=torch.float64))
    left, mid, right = edges[:-2], edges[1:-1], edges[2:]
    up = (freqs[:, None] - left) / (mid - left)
    down = (right - freqs[:, None]) / (right - mid)
    return torch.minimum(up, down).clamp(min=0).float()


FB = mel_filterbank()


def num_frames(n_samples):
    return 0 if n_samples < WIN else 1 + (n_samples - WIN) // HOP


def log_mel(wave):
    """wave (B, samples) -> (B, frames, N_MELS)."""
    frames = wave.unfold(-1, WIN, HOP)
    window = torch.hann_window(WIN, dtype=wave.dtype)
    power = torch.fft.rfft(frames * window, N_FFT).abs() ** 2
    return torch.log(power @ FB.to(wave.dtype) + 1e-6)
