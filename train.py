"""Train the CNN baseline and causal / non-causal Conformers, then measure robustness,
streaming equivalence and latency. Writes results/metrics.json and the figures."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kws.data import (WORDS, augment_wave, babble, coloured_noise, load, mix, spec_augment,
                      to_float)
from kws.features import HOP, SR, WIN, log_mel
from kws.model import CNN, SUB, Conformer
from kws.stream import Streamer
from visualise import build

OUT = Path("results")
SNRS = [20, 10, 5, 0, -5]
NOISES = ["white", "pink", "babble"]
# name -> (model factory, augment)
VARIANTS = {
    "cnn": (lambda: CNN(len(WORDS)), True),
    "conformer-noncausal": (lambda: Conformer(len(WORDS), causal=False, left=32), True),
    "conformer-causal": (lambda: Conformer(len(WORDS)), True),
    "conformer-causal-noaug": (lambda: Conformer(len(WORDS)), False),
}


class Conditions:
    """Fixed noisy versions of a split, identical for every model. Only the noise is stored;
    mixtures are formed on demand to keep memory low."""

    def __init__(self, clean, babble_pool, seed):
        gen = torch.Generator().manual_seed(seed)
        n = len(clean)
        self.clean = clean
        self.noise = {"white": coloured_noise(n, 0.0, gen), "pink": coloured_noise(n, 1.0, gen),
                      "babble": babble(babble_pool, n, gen)}

    def __iter__(self):
        yield "clean", self.clean
        for kind in NOISES:
            for snr in SNRS:
                yield f"{kind}@{snr}", mix(self.clean, self.noise[kind], snr)


@torch.no_grad()
def logits_for(model, wave, bs=256):
    model.eval()
    return torch.cat([model(log_mel(wave[i:i + bs]))[0] for i in range(0, len(wave), bs)])


def accuracy(model, wave, y):
    return (logits_for(model, wave)[:, -1].argmax(-1) == y).float().mean().item()


def validation_sets(data):
    clean = to_float(data["val"][0])
    gen = torch.Generator().manual_seed(123)
    return {"clean": clean, "pink@10": mix(clean, coloured_noise(len(clean), 1.0, gen), 10)}


def train(name, seed, data, val_sets, epochs, bs, max_seconds):
    make, augment = VARIANTS[name]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    model = make()
    x, y, _ = data["train"]
    with torch.no_grad():
        ref = log_mel(to_float(x[::16]))
        model.mean.copy_(ref.mean((0, 1)))
        model.std.copy_(ref.std((0, 1)))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    per_epoch = len(x) // bs
    total, warm = epochs * per_epoch, 3 * per_epoch
    lr = lambda s: min(1, (s + 1) / max(1, warm)) * (0.05 + 0.475 * (1 + math.cos(math.pi * s / total)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr)
    best, best_state, curve, t0 = -1.0, None, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=gen)
        running = 0.0
        for b in range(per_epoch):
            idx = order[b * bs:(b + 1) * bs]
            wave = to_float(x[idx])
            if augment:
                wave = augment_wave(wave, gen)
            feats = log_mel(wave)
            if augment:
                feats = spec_augment(feats, model.mean, gen)
            out = model(feats)[0][:, -1]
            loss = F.cross_entropy(out, y[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            running += loss.item()
        val = {k: accuracy(model, v, data["val"][1]) for k, v in val_sets.items()}
        score = sum(val.values()) / len(val)
        curve.append({"epoch": epoch, "train_loss": running / per_epoch, **val})
        print(f"{name} seed {seed} epoch {epoch:3d} loss {running / per_epoch:.3f} "
              + " ".join(f"val[{k}] {v:.3f}" for k, v in val.items())
              + f" {time.time() - t0:.0f}s", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if time.time() - t0 > max_seconds:
            print(f"{name}: time cap reached after {epoch} epochs", flush=True)
            break
    model.load_state_dict(best_state)
    return model.eval(), {"params": sum(p.numel() for p in model.parameters()),
                          "best_epoch": best_epoch, "epochs_run": epoch, "val_score": best,
                          "train_seconds": time.time() - t0, "curve": curve}


def stream_check(model, wave, chunk=640):
    """Largest logit gap and prediction agreement between chunked and offline inference."""
    s = Streamer(model, batch=len(wave))
    online = torch.cat([s.push(wave[:, i:i + chunk]) for i in range(0, wave.shape[1], chunk)], 1)
    offline = logits_for(model, wave)
    assert online.shape == offline.shape
    return {"clips": len(wave), "frames_per_clip": online.shape[1],
            "max_abs_logit_diff": (online - offline).abs().max().item(),
            "max_abs_logit": offline.abs().max().item(),
            "frame_prediction_agreement": (online.argmax(-1) == offline.argmax(-1)).float().mean().item()}


def percentiles(ms):
    return {"mean_ms": float(np.mean(ms)), "p95_ms": float(np.percentile(ms, 95))}


def latency(models, audio, reps):
    """Single-thread wall-clock cost. Streaming processes only the new chunk; the other rows
    recompute the last 1 s window every 40 ms, the alternative without cached state."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    res = {"streaming": {}, "recompute_1s_window": {}}
    for chunk_ms in (40, 80, 160, 320):
        chunk = SR * chunk_ms // 1000
        s, times = Streamer(models["conformer-causal"]), []
        for i in range(reps + 20):
            start = (i * chunk) % (audio.shape[1] - chunk)
            piece = audio[:, start:start + chunk]
            t = time.perf_counter()
            s.push(piece)
            times.append(1000 * (time.perf_counter() - t))
        row = percentiles(times[20:])
        row["real_time_factor"] = row["mean_ms"] / chunk_ms
        res["streaming"][str(chunk_ms)] = row
    window = audio[:, :SR]
    for name in ("conformer-causal", "conformer-noncausal", "cnn"):
        times = []
        for _ in range(reps + 5):
            t = time.perf_counter()
            logits_for(models[name], window)
            times.append(1000 * (time.perf_counter() - t))
        res["recompute_1s_window"][name] = percentiles(times[5:])
    torch.set_num_threads(threads)
    return res


def summarise(runs):
    out = {}
    for name, rs in runs.items():
        keys = rs[0]["test"].keys()
        out[name] = {"params": rs[0]["params"], "seeds": len(rs),
                     "test_mean": {k: float(np.mean([r["test"][k] for r in rs])) for k in keys},
                     "test_std": {k: float(np.std([r["test"][k] for r in rs])) for k in keys}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--budget-min", type=float, default=300)
    ap.add_argument("--latency-reps", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="clips per split, for smoke runs")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    data = load()
    if a.limit:
        for k, (x, y, who) in data.items():
            keep = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:a.limit]
            data[k] = (x[keep], y[keep], [who[i] for i in keep])
    meta = {"words": WORDS, "epochs": a.epochs, "batch": a.batch,
            "splits": {k: {"clips": len(v[0]), "speakers": len(set(v[2]))} for k, v in data.items()}}
    print(meta["splits"], flush=True)

    val_sets = validation_sets(data)
    # test babble is built from validation speakers, so it shares no voice with train or test
    test_sets = Conditions(to_float(data["test"][0]), data["val"][0], seed=456)
    y_test = data["test"][1]

    runs, kept, early = {}, {}, {"audio_ms": [], "accuracy": []}
    metrics = {"meta": meta}

    def save():
        metrics.update(runs=runs, summary=summarise(runs), early_decision=early)
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    start, round_time = time.time(), 0.0
    for seed in range(a.seeds):
        # whole seed rounds only, so every variant always has the same number of seeds
        if seed and time.time() - start + round_time > 60 * a.budget_min:
            print(f"budget reached, stopping after {seed} seed(s)", flush=True)
            break
        t_round = time.time()
        for name in VARIANTS:
            model, row = train(name, seed, data, val_sets, a.epochs, a.batch,
                               60 * a.budget_min / len(VARIANTS))
            row["seed"] = seed
            row["test"] = {k: accuracy(model, v, y_test) for k, v in test_sets}
            print(f"{name} seed {seed} TEST clean {row['test']['clean']:.4f} "
                  f"babble@5 {row['test']['babble@5']:.4f}", flush=True)
            runs.setdefault(name, []).append(row)
            if seed == 0:
                kept[name] = model
            if name == "conformer-causal":
                pred = logits_for(model, test_sets.clean).argmax(-1)
                early["accuracy"].append((pred == y_test[:, None]).float().mean(0).tolist())
                early["audio_ms"] = [1000 * ((SUB * i + 3) * HOP + WIN) / SR
                                     for i in range(pred.shape[1])]
                row["stream_check"] = stream_check(model, test_sets.clean[:256])
                print("stream check", row["stream_check"], flush=True)
            save()
        round_time = time.time() - t_round

    metrics["latency"] = latency(kept, test_sets.clean[:20].reshape(1, -1), a.latency_reps)
    # the first encoder frame needs 880 samples; later ones arrive every 640
    metrics["latency"]["frame_hop_ms"] = 1000 * SUB * HOP / SR
    metrics["latency"]["threads"] = 1
    save()
    print(json.dumps(metrics["latency"], indent=2), flush=True)
    build(OUT)


if __name__ == "__main__":
    main()
