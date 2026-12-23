"""mini Speech Commands (CC BY 4.0): download, speaker-disjoint split, augmentation and noise."""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .features import SR

URL = "http://download.tensorflow.org/data/mini_speech_commands.zip"
WORDS = ["down", "go", "left", "no", "right", "stop", "up", "yes"]


def speaker_of(name):
    return Path(name).name.split("_nohash_")[0]


def split_of(name):
    """80/10/10 by a hash of the speaker id, so one speaker never spans two splits."""
    bucket = int(hashlib.sha1(speaker_of(name).encode()).hexdigest(), 16) % 100
    return "train" if bucket < 80 else "val" if bucket < 90 else "test"


def download(root):
    words = root / "mini_speech_commands"
    if words.exists():
        return words
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "mini_speech_commands.zip"
    if not archive.exists():
        print(f"downloading {URL}", flush=True)
        part = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(root, [n for n in z.namelist()
                            if n.startswith("mini_speech_commands/") and n.endswith(".wav")])
    return words


def load(root=Path("data")):
    """{split: (int16 audio (N, SR), labels (N,), speaker ids)}; clips padded or cut to 1 s."""
    words = download(root)
    clips = {s: ([], [], []) for s in ("train", "val", "test")}
    for label, word in enumerate(WORDS):
        for path in sorted((words / word).glob("*.wav")):
            wave, sr = sf.read(path, dtype="int16")
            assert sr == SR and wave.ndim == 1
            buf = np.zeros(SR, np.int16)
            buf[:min(SR, len(wave))] = wave[:SR]
            x, y, who = clips[split_of(path.name)]
            x.append(buf)
            y.append(label)
            who.append(speaker_of(path.name))
    return {s: (torch.from_numpy(np.stack(x)), torch.tensor(y), who)
            for s, (x, y, who) in clips.items()}


def to_float(x):
    return x.float() / 32768.0


def coloured_noise(n, alpha, gen, length=SR):
    """Gaussian noise with power spectrum ~ 1/f^alpha (0 white, 1 pink, 2 brown)."""
    spec = torch.fft.rfft(torch.randn(n, length, generator=gen))
    f = torch.arange(spec.shape[-1]).float().clamp(min=20)
    return torch.fft.irfft(spec * f ** (-alpha / 2), length)


def babble(pool, n, gen, voices=6):
    """Sum of randomly chosen, randomly rotated utterances from `pool` (int16)."""
    idx = torch.randint(len(pool), (n, voices), generator=gen)
    shift = torch.randint(pool.shape[1], (n, voices), generator=gen)
    out = torch.zeros(n, pool.shape[1])
    for v in range(voices):
        t = (torch.arange(pool.shape[1])[None] - shift[:, v:v + 1]) % pool.shape[1]
        clip = to_float(pool[idx[:, v]]).gather(1, t)
        out += clip / clip.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-4)
    return out


def mix(clean, noise, snr_db):
    """Scale noise so that 10 log10(P_clean / P_noise) = snr_db over the whole clip."""
    p_clean = clean.pow(2).mean(-1, keepdim=True)
    p_noise = noise.pow(2).mean(-1, keepdim=True).clamp(min=1e-12)
    return clean + noise * (p_clean / p_noise * 10 ** (-snr_db / 10)).sqrt()


def time_shift(x, max_shift, gen):
    """Independent zero-padded shift of each row by up to +-max_shift samples."""
    shift = torch.randint(-max_shift, max_shift + 1, (len(x), 1), generator=gen)
    src = torch.arange(x.shape[1])[None] - shift
    valid = (src >= 0) & (src < x.shape[1])
    return x.gather(1, src.clamp(0, x.shape[1] - 1)) * valid


def augment_wave(x, gen, p_noise=0.8):
    x = time_shift(x, SR // 10, gen)
    alpha = 2 * torch.rand(len(x), 1, generator=gen)
    snr = 30 * torch.rand(len(x), 1, generator=gen)
    noisy = mix(x, coloured_noise(len(x), alpha, gen), snr)
    return torch.where(torch.rand(len(x), 1, generator=gen) < p_noise, noisy, x)


def spec_augment(feats, fill, gen, n_masks=2, max_f=7, max_t=12):
    """Replace random frequency bands and time spans with `fill` (the training mean)."""
    B, T, M = feats.shape
    mask = torch.zeros(B, T, M, dtype=torch.bool)
    for size, width, shape in ((M, max_f, (B, 1, M)), (T, max_t, (B, T, 1))):
        for _ in range(n_masks):
            w = torch.randint(width + 1, (B, 1), generator=gen)
            start = (torch.rand(B, 1, generator=gen) * (size - w + 1)).long()
            i = torch.arange(size)[None]
            mask |= ((i >= start) & (i < start + w)).view(shape)
    return torch.where(mask, fill.expand_as(feats), feats)
