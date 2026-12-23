# Streaming keyword spotting with a causal Conformer

A Conformer and log-mel front end written from scratch in PyTorch, run chunk by chunk on raw audio with cached state, and compared with a non-causal Conformer and a small CNN on 8 spoken words.

![Streaming keyword spotting as audio arrives](results/hero.gif)

Each column is the first test clip of that word in file order, chosen before seeing any output. The animation comes from one extra training run of seed 0 (`record.py`), so its accuracies (93.5% causal, 94.0% non-causal) differ slightly from the 3-seed means below.

On clean test audio the causal model reaches 93.3% against 94.1% for the non-causal one, and streaming inference matches offline inference to within 2.4e-6 in the logits.

## Results

Test accuracy in percent, mean ± standard deviation over 3 seeds. The test set has 926 clips from 183 speakers who appear in neither training (6214 clips, 1381 speakers) nor validation (860 clips, 186 speakers).

| Model | Parameters | Clean | White 10 dB | White 0 dB | Pink 0 dB | Babble 10 dB | Babble 0 dB |
|---|---|---|---|---|---|---|---|
| Causal Conformer | 409,240 | 93.3 ± 0.3 | 91.9 ± 0.8 | 86.3 ± 0.6 | 85.5 ± 0.9 | 68.4 ± 0.6 | 39.5 ± 0.6 |
| Non-causal Conformer | 410,008 | 94.1 ± 0.1 | 92.3 ± 0.5 | 85.8 ± 1.9 | 86.7 ± 0.6 | 73.1 ± 0.7 | 40.8 ± 0.7 |
| Small CNN | 56,584 | 83.6 ± 1.2 | 77.0 ± 2.6 | 60.5 ± 1.8 | 57.7 ± 4.1 | 49.6 ± 1.2 | 29.8 ± 0.3 |
| Causal, no augmentation | 409,240 | 92.7 ± 0.1 | 72.1 ± 1.3 | 37.6 ± 3.4 | 58.1 ± 5.2 | 67.8 ± 0.8 | 39.8 ± 0.5 |

![Accuracy against signal-to-noise ratio](results/robustness.png)

- Causality costs 0.8 points on clean audio. The gap is larger under babble (68.4 against 73.1 at 10 dB).
- Augmentation matters for the noise it was trained on: at white 0 dB it raises accuracy from 37.6 to 86.3.
- It does **not** transfer to babble, which was never used in training. With or without augmentation the causal model scores about the same there.

### Accuracy before the clip ends

The causal model gives an answer after every encoder frame. Mean clean accuracy by audio heard:

| Audio heard (ms) | 415 | 495 | 615 | 815 | 975 |
|---|---|---|---|---|---|
| Accuracy (%) | 49.6 | 63.1 | 81.0 | 90.3 | 93.3 |

The loss is applied to the final frame only, so early answers are a by-product and were not optimised.

### Streaming cost

![Accuracy over time and compute per chunk](results/streaming.png)

Wall-clock time per chunk on one CPU thread, including the front end. The real-time factor is compute time divided by chunk duration.

| Chunk (ms) | 40 | 80 | 160 | 320 |
|---|---|---|---|---|
| Mean (ms) | 5.1 | 5.6 | 5.8 | 5.9 |
| 95th percentile (ms) | 5.5 | 6.0 | 6.4 | 6.3 |
| Real-time factor | 0.128 | 0.070 | 0.036 | 0.018 |

Recomputing the last 1 s window every 40 ms instead takes 7.5 ms (causal), 7.0 ms (non-causal) and 4.7 ms (CNN). Cached streaming is therefore only about 1.5 times cheaper than recomputing the same Conformer, because a 1 s window is just 24 encoder frames, and the small CNN is cheaper still.

Streaming against offline, on 256 test clips and all 3 seeds: every frame-level prediction agrees, and the largest absolute logit difference is 2.4e-6 (32-bit floats).

## Method

**Front end.** 16 kHz audio, 25 ms Hann window, 10 ms hop, 512-point FFT, 40 triangular HTK-mel filters between 20 Hz and 8 kHz, then `log(E + 1e-6)`. There is no centre padding, and features are normalised with fixed statistics from the training set.

**Encoder.** Two causal stride-2 convolutions reduce 100 feature frames per second to 25. Four Conformer blocks follow (width 64, 4 heads):

```
x <- x + 1/2 FFN(x)
x <- x + SelfAttention(x)
x <- x + Convolution(x)          # GLU, depthwise conv (kernel 15), SiLU
x <- LayerNorm(x + 1/2 FFN(x))
```

Attention logits are `q_i · k_j / sqrt(d_head) + b_head(i - j)`, with a learned bias per relative offset. LayerNorm replaces BatchNorm, so no statistic pools over time. The classifier reads the mean of the last 25 encoder frames (1 s).

**Causal and non-causal.** The causal model restricts attention to `0 <= i - j <= 16` and pads convolutions on the left only. The non-causal one attends to all frames and pads symmetrically. Both use the same causal subsampling.

**Streaming state.** Leftover samples and feature frames, one input frame per subsampling convolution, 16 past keys and values and 14 past frames per block, and 24 past encoder outputs for pooling. Offline inference is the same code with one chunk and empty state. The first output needs 55 ms of audio, later ones arrive every 40 ms, and no layer looks ahead.

**Training.** AdamW, 40 epochs, batch 128, warm-up and cosine schedule, label smoothing 0.05. The epoch with the best mean validation accuracy (clean and pink noise at 10 dB) is kept. Augmentation: time shift up to ±100 ms, coloured noise with spectrum `1/f^a` (a uniform in [0, 2]) at 0 to 30 dB SNR on 80% of clips, and SpecAugment. The CNN has three convolution layers and uses the same augmentation.

**Noise tests.** SNR is computed over the whole 1 s clip. Babble is a sum of 6 utterances from validation speakers. The noisy test sets are identical for every model.

## Run

```
pip install -r requirements.txt
python train.py          # downloads the data, trains 4 models x 3 seeds
python record.py         # optional: per-clip outputs for the clip animation
python visualise.py      # rebuilds all figures from results/
pytest
```

The reported run used a 4-core cloud CPU and took 226 minutes. Numbers are in `results/metrics.json`.

The tests check that streaming equals offline for several chunk sizes, that the state stays bounded, that future audio cannot change causal outputs, the mel filterbank and log-mel against torchaudio, speaker-disjoint splits, and the noise mixing.

## Limitations

- Closed set of 8 words. There is no silence or unknown class, so this is not a wake-word detector, and false alarms per hour are not measured.
- Only 1 s clips are evaluated. Behaviour on long continuous audio is not.
- The CNN has about a seventh of the Conformer's parameters, so that comparison is not matched in size. Its best epoch was at or near the last one, so it may be under-trained.
- Hyperparameters were not tuned per model.
- Noise is synthetic or mixed from the same word recordings. No real room recordings or reverberation.
- Timings are from Python on one thread of a shared cloud CPU. They measure compute only, not audio buffering.

## Data

mini Speech Commands, a subset of the Speech Commands dataset (CC BY 4.0).

## References

- P. Warden, "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition", arXiv:1804.03209, 2018.
- A. Gulati et al., "Conformer: Convolution-augmented Transformer for Speech Recognition", Interspeech 2020.
- D. S. Park et al., "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition", Interspeech 2019.
- P. Shaw, J. Uszkoreit, A. Vaswani, "Self-Attention with Relative Position Representations", NAACL 2018.
