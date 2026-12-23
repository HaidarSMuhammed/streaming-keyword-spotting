"""Retrain seed 0 of the causal and non-causal Conformer with the reported settings and record
their outputs on a few fixed test clips to results/demo.npz, the input of the clip animation."""
import numpy as np
import torch

from kws.data import WORDS, load, to_float
from kws.features import HOP, SR, WIN, log_mel
from kws.model import SUB
from kws.stream import Streamer
from train import OUT, accuracy, logits_for, train, validation_sets

SHOWN = ["yes", "stop", "go"]


def main():
    OUT.mkdir(exist_ok=True)
    data = load()
    val_sets = validation_sets(data)
    x, y, _ = data["test"]
    test = to_float(x)
    # the first test clip of each word in file order, chosen before seeing any output
    labels = [WORDS.index(w) for w in SHOWN]
    clips = test[[int((y == c).nonzero()[0]) for c in labels]]
    models, acc = {}, {}
    for name in ("conformer-causal", "conformer-noncausal"):
        models[name], _ = train(name, 0, data, val_sets, 40, 128, float("inf"))
        acc[name] = accuracy(models[name], test, y)
        print(name, "test accuracy", acc[name], flush=True)
    stream = Streamer(models["conformer-causal"], batch=len(clips))
    probs = torch.cat([stream.push(clips[:, i:i + 640]) for i in range(0, SR, 640)], 1).softmax(-1)
    base = logits_for(models["conformer-noncausal"], clips)[:, -1].softmax(-1)
    np.savez_compressed(
        OUT / "demo.npz", words=np.array(WORDS), labels=np.array(labels), probs=probs.numpy(),
        noncausal=base.numpy(), feats=log_mel(clips).numpy(),
        audio_ms=np.array([1000 * ((SUB * i + 3) * HOP + WIN) / SR for i in range(probs.shape[1])]),
        acc_causal=acc["conformer-causal"], acc_noncausal=acc["conformer-noncausal"])
    print("wrote", OUT / "demo.npz", flush=True)


if __name__ == "__main__":
    main()
