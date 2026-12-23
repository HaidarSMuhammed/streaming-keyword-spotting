"""Rebuild every figure from saved results; no model or dataset needed.

The hero animation shows recorded per-clip outputs when results/demo.npz exists
(written by record.py), and otherwise the accuracy curve from metrics.json.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from kws.style import AQUA, BG, BLUE, GREY, MUTED, ORANGE, use

SNRS = [20, 10, 5, 0, -5]
SERIES = {  # metrics key -> (label, colour, line style)
    "conformer-causal": ("causal Conformer", BLUE, "-"),
    "conformer-noncausal": ("non-causal Conformer", ORANGE, "-"),
    "cnn": ("small CNN", AQUA, "-"),
    "conformer-causal-noaug": ("causal, no augmentation", GREY, "--"),
}
SIZE, FRAME_MS = (9.5, 5.2), 80  # 950 x 520 px GIF, 12.5 fps


def robustness(m, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True)
    for ax, kind, title in zip(axes, ("white", "pink", "babble"),
                               ("White noise", "Pink noise", "Babble (not trained on)")):
        keys = ["clean"] + [f"{kind}@{v}" for v in SNRS]
        for name, (label, colour, style) in SERIES.items():
            s = m["summary"][name]
            ax.errorbar(range(len(keys)), [100 * s["test_mean"][k] for k in keys],
                        [100 * s["test_std"][k] for k in keys], color=colour, ls=style,
                        marker="o", ms=3, capsize=2, label=label)
        ax.set_xticks(range(len(keys)), ["clean"] + [str(v) for v in SNRS])
        ax.set(title=title, xlabel="SNR (dB)", ylim=(10, 100))
    axes[0].set_ylabel("test accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "robustness.png")
    plt.close(fig)


def early_curve(m):
    e = m["early_decision"]
    acc = 100 * np.array(e["accuracy"])
    return np.array(e["audio_ms"]), acc.mean(0), acc.std(0)


def streaming(m, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    t, mean, std = early_curve(m)
    ax[0].plot(t, mean, color=BLUE)
    ax[0].fill_between(t, mean - std, mean + std, color=BLUE, alpha=0.25, lw=0)
    ax[0].set(title="Accuracy as audio arrives", xlabel="audio heard (ms)",
              ylabel="test accuracy, clean (%)", ylim=(0, 100))
    lat = m["latency"]
    rows = [("causal, streaming", lat["streaming"]["40"], BLUE)] + [
        (f"{SERIES[k][0]}, recompute", v, SERIES[k][1])
        for k, v in lat["recompute_1s_window"].items()]
    for i, (_, row, colour) in enumerate(rows):
        ax[1].barh(i, row["mean_ms"], 0.55, color=colour, alpha=1 if i == 0 else 0.6)
        ax[1].text(row["mean_ms"] + 0.15, i, f"{row['mean_ms']:.1f}", va="center", fontsize=10)
    ax[1].set_yticks(range(len(rows)), [r[0] for r in rows])
    ax[1].invert_yaxis()
    ax[1].grid(axis="y", visible=False)
    ax[1].set(title="Compute per 40 ms of audio", xlabel="ms, one CPU thread",
              xlim=(0, 1.15 * max(r[1]["mean_ms"] for r in rows)))
    fig.tight_layout()
    fig.savefig(out / "streaming.png")
    plt.close(fig)


def render(fig):
    """Draw at 2x and downsample."""
    fig.set_dpi(200)
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def save_hero(frames, out):
    """frames: list of (2x image, duration in ms)."""
    frames[-1][0].save(out / "hero.png")
    small = [f.resize((f.width // 2, f.height // 2), Image.LANCZOS) for f, _ in frames]
    palette = small[-1].quantize(255, dither=Image.Dither.NONE)
    images = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in small]
    images[0].save(out / "hero.gif", save_all=True, append_images=images[1:],
                   duration=[d for _, d in frames], loop=0, optimize=True)


def hero_from_curve(m, out):
    t, mean, std = early_curve(m)
    full = {k: 100 * m["summary"][k]["test_mean"]["clean"] for k in ("conformer-noncausal", "cnn")}
    frames = []
    for now in np.linspace(t[0], t[-1], 96):
        k = int(np.searchsorted(t, now, side="right")) - 1
        fig = plt.figure(figsize=SIZE)
        fig.text(0.07, 0.93, "A causal Conformer can answer before the 1 s clip has ended",
                 fontsize=14, weight="bold")
        fig.text(0.07, 0.875, f"8 words, {m['meta']['splits']['test']['clips']} clips from unseen "
                 "speakers, mean of 3 seeds. Playback is slowed down.", fontsize=10, color=MUTED)
        fig.text(0.07, 0.755, f"{mean[k]:.1f}%", fontsize=30, weight="bold", color=BLUE)
        fig.text(0.27, 0.765, f"accuracy after {t[k]:.0f} ms of audio", fontsize=12)
        ax = fig.add_axes((0.08, 0.12, 0.87, 0.58))
        for name, colour, note in (("conformer-noncausal", ORANGE, "non-causal Conformer"),
                                   ("cnn", AQUA, "small CNN")):
            ax.axhline(full[name], color=colour, ls="--", lw=1.3)
            ax.text(t[0], full[name] + 1.5, f"{note}, needs the full 1 s window: {full[name]:.1f}%",
                    color=colour, fontsize=10)
        seen = np.append(t[:k + 1], now)
        ax.plot(seen, np.interp(seen, t, mean), color=BLUE, lw=2.5)
        ax.fill_between(t[:k + 1], (mean - std)[:k + 1], (mean + std)[:k + 1], color=BLUE,
                        alpha=0.25, lw=0)
        ax.plot(t[k], mean[k], "o", color=BLUE, ms=7)
        ax.set(xlim=(0, 1000), ylim=(0, 108), xlabel="audio heard (ms)",
               ylabel="test accuracy (%)", yticks=range(0, 101, 20))
        frames.append((render(fig), FRAME_MS))
        plt.close(fig)
    frames[-1] = (frames[-1][0], 1500)
    save_hero(frames, out)


def hero_from_clips(demo, out):
    """One column per recorded clip: spectrogram so far, streaming probabilities, baseline."""
    words = [str(w) for w in demo["words"]]
    probs, feats, times = demo["probs"], demo["feats"], demo["audio_ms"]
    labels, base = demo["labels"], demo["noncausal"]
    frames = []
    for k in range(len(times)):
        fig = plt.figure(figsize=SIZE)
        fig.text(0.05, 0.93, "Streaming keyword spotting: the answer forms as the word is heard",
                 fontsize=14, weight="bold")
        fig.text(0.05, 0.875, f"{times[k]:.0f} ms heard, slowed down. First test clip per word. "
                 f"Test accuracy: {100 * demo['acc_causal']:.1f}% causal, "
                 f"{100 * demo['acc_noncausal']:.1f}% non-causal.", fontsize=10, color=MUTED)
        for c in range(len(labels)):
            x = 0.09 + 0.31 * c
            fig.text(x, 0.805, f'spoken: "{words[labels[c]]}"', fontsize=12, weight="bold")
            ax = fig.add_axes((x, 0.58, 0.24, 0.2))
            shown = feats[c].T.copy()
            shown[:, int(times[k] / 10):] = np.nan
            ax.imshow(shown, origin="lower", aspect="auto", cmap="Blues_r",
                      vmin=feats[c].min(), vmax=feats[c].max())
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            bars = fig.add_axes((x, 0.17, 0.24, 0.38))
            bars.barh(range(len(words)), probs[c, k], 0.65, color=BLUE)
            bars.set_yticks(range(len(words)), words)
            bars.set(xlim=(0, 1), xticks=[0, 0.5, 1], xticklabels=["0", "0.5", "1"])
            bars.invert_yaxis()
            bars.grid(axis="y", visible=False)
            done = k == len(times) - 1
            fig.text(x, 0.085, f'causal now: "{words[probs[c, k].argmax()]}"', color=BLUE,
                     fontsize=11, weight="bold")
            fig.text(x, 0.04, f'non-causal: "{words[base[c].argmax()]}"' if done else
                     "non-causal: waiting for 1 s", color=ORANGE, fontsize=11)
        frames.append((render(fig), 4 * FRAME_MS))
        plt.close(fig)
    frames[-1] = (frames[-1][0], 1500)
    save_hero(frames, out)


def build(results):
    use()
    out = Path(results)
    m = json.loads((out / "metrics.json").read_text())
    robustness(m, out)
    streaming(m, out)
    if (out / "demo.npz").exists():
        hero_from_clips(np.load(out / "demo.npz"), out)
    else:
        hero_from_curve(m, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    build(ap.parse_args().results)
