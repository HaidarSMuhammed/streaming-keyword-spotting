from pathlib import Path

import pytest
import torch
import torchaudio

from kws.data import WORDS, coloured_noise, mix, speaker_of, split_of, time_shift
from kws.features import HOP, N_FFT, SR, WIN, log_mel, mel_filterbank, num_frames
from kws.model import Conformer
from kws.stream import Streamer


def model(causal=True):
    torch.manual_seed(0)
    return Conformer(d=32, layers=2, left=5, kernel=7, pool=9, causal=causal).double().eval()


def noise(seed, shape):
    return 0.1 * torch.randn(*shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))


def stream(m, x, sizes):
    s, out, i, k = Streamer(m, batch=len(x), dtype=x.dtype), [], 0, 0
    while i < x.shape[1]:
        n = sizes[k % len(sizes)]
        out.append(s.push(x[:, i:i + n]))
        i, k = i + n, k + 1
    return torch.cat(out, 1), s


@pytest.mark.parametrize("sizes", [[640], [160], [1], [37, 2000, 5, 901], [48000]])
def test_streaming_equals_offline(sizes):
    m = model()
    x = noise(1, (2, 3 * SR if sizes != [1] else SR // 4))
    with torch.no_grad():
        offline = m(log_mel(x))[0]
    online, _ = stream(m, x, sizes)
    assert online.shape == offline.shape
    assert (online - offline).abs().max() < 1e-10


def test_streaming_state_is_bounded():
    _, s = stream(model(), noise(1, (1, 3 * SR)), [640])
    sub, blocks, pooled = s.state
    for (k, v), conv in blocks:
        assert k.shape[2] == v.shape[2] == 5 and conv.shape[1] == 6
    assert pooled.shape[1] == 8 and s.audio.shape[1] < WIN and s.feats.shape[1] < 4


@pytest.mark.parametrize("causal", [True, False])
def test_future_audio_only_matters_without_causality(causal):
    m = model(causal)
    x = noise(1, (1, SR))
    y = x.clone()
    y[:, SR // 2:] = noise(2, (1, SR - SR // 2))
    with torch.no_grad():
        a, b = m(log_mel(x))[0], m(log_mel(y))[0]
    # encoder frame i needs samples below (4i + 3) * HOP + WIN
    early = (SR // 2 - WIN - 3 * HOP) // (4 * HOP) + 1
    diff = (a[:, :early] - b[:, :early]).abs().max()
    assert diff < 1e-10 if causal else diff > 1e-6


def test_mel_filterbank_matches_torchaudio():
    ref = torchaudio.functional.melscale_fbanks(N_FFT // 2 + 1, 20.0, 8000.0, 40, SR,
                                                norm=None, mel_scale="htk")
    assert torch.allclose(mel_filterbank(), ref, atol=1e-4)


def test_log_mel_matches_torchaudio():
    x = noise(3, (2, SR)).float()
    # torchaudio centres the 400-sample window inside the 512-point frame, so its frames are
    # offset by 56 samples; feed it the padded signal to line the two up.
    pad = (N_FFT - WIN) // 2
    ref = torchaudio.transforms.MelSpectrogram(SR, N_FFT, WIN, HOP, 20.0, 8000.0, n_mels=40,
                                               center=False)(torch.nn.functional.pad(x, (pad, pad)))
    got = log_mel(x)
    assert got.shape[1] == num_frames(SR) == 98
    assert torch.allclose(got, torch.log(ref.transpose(1, 2) + 1e-6), atol=1e-3)


def check_disjoint(names):
    speakers = {s: set() for s in ("train", "val", "test")}
    for n in names:
        speakers[split_of(n)].add(speaker_of(n))
    assert all(speakers.values())
    a, b, c = speakers.values()
    assert not (a & b or a & c or b & c)
    return speakers


def test_split_has_no_speaker_overlap():
    names = [f"{i:08x}_nohash_{j}.wav" for i in range(500) for j in range(3)]
    speakers = check_disjoint(names)
    assert 0.7 < len(speakers["train"]) / 500 < 0.9
    assert split_of("abc_nohash_0.wav") == split_of("some/dir/abc_nohash_7.wav")


def test_split_on_real_files():
    root = Path(__file__).parent.parent / "data" / "mini_speech_commands"
    if not root.exists():
        pytest.skip("dataset not downloaded")
    check_disjoint([p.name for w in WORDS for p in (root / w).glob("*.wav")])


def test_mix_hits_requested_snr_and_noise_slope():
    gen = torch.Generator().manual_seed(0)
    clean = torch.randn(4, SR, generator=gen)
    for snr in (-5.0, 0.0, 12.0):
        added = mix(clean, coloured_noise(4, 1.0, gen), snr) - clean
        got = 10 * torch.log10(clean.pow(2).mean(1) / added.pow(2).mean(1))
        assert torch.allclose(got, torch.full((4,), snr), atol=1e-3)
    for alpha in (0.0, 1.0, 2.0):
        p = torch.fft.rfft(coloured_noise(200, alpha, gen)).abs().pow(2).mean(0)
        slope = torch.log2(p[2000:4000].mean() / p[1000:2000].mean())
        assert abs(slope + alpha) < 0.05


def test_time_shift_moves_and_zero_pads():
    x = torch.arange(1.0, 101.0).repeat(50, 1)
    y = time_shift(x, 10, torch.Generator().manual_seed(0))
    for row in y:
        nz = row.nonzero().flatten()
        shift = int(nz[0] + 1 - row[nz[0]])
        assert abs(shift) <= 10 and torch.equal(row[nz], x[0][nz - shift])
        assert len(nz) == 100 - abs(shift)
