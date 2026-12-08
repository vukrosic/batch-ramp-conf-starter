# Under Muon, a Batch Ramp Matches Only a Shallow Learning-Rate Decay

## Abstract

Growing the batch during training at a constant learning rate is known to stand in for a learning-rate decay: a ramp of K matches a decay to 1/K under plain SGD (Smith et al., 2017) and to 1/√K under Adam-type training (Meterez et al., 2025). We test this under Muon at equal tokens on small transformers (92k and 238k parameters, 240 runs, each arm at its best learning rate). At width 64 and 205k tokens, ramps of 2x to 16x all match the same shallow decay, to about 0.7 of the peak rate, and recover only 23-32% of the best decay's loss gain, following neither rule. The weakest setting is width 32, where ramps recover up to two thirds of the gain and sit near the square-root rule at 4x-8x. In an Adam-only control the matched decay tracks 1/K, but there no decay helps. Ramping and decaying together, as Seesaw does, loses to the decay alone. All models have 2 layers and train on a laptop CPU; nothing is checked on a GPU.

![](figs/fig1_main.png)

**Figure 1.** Under Muon, a constant-learning-rate batch ramp of any size from 2x to 16x matches only a shallow decay. (a) Validation loss of each arm minus the constant schedule, every arm at its own best peak learning rate; below zero is better. "to 0.25" is a learning-rate decay to 0.25 of the peak at a constant batch; "ramp xK" grows the batch K-fold at a constant learning rate; "both" does the two together. Shaded blocks group decays, ramps and combined arms. (b) The decay floor (final learning rate as a share of the peak) whose loss equals each ramp's loss, against the ramp factor K. Dashed: the plain-SGD rule, ramp K equals decay to 1/K. Dotted: the square-root rule for normalized optimizers, decay to 1/√K. The Muon curves stay between 0.37 and 0.75 at every K, flattest at width 64 with 205k tokens (dark blue); only the Adam-only control (red) follows a rule. Width = size of the hidden vector; tokens = training tokens. In panel (b) the weakest Muon setting is width 32 (light blue), whose curve falls to the square-root line at 8x before flattening.

## 1 Introduction

A learning-rate decay at the end of training cuts the noise in each update. Growing the batch cuts the same noise in another way. Smith et al. (2017) showed that for SGD the two are interchangeable: instead of dividing the rate by 10, multiply the batch by 10. The ramp has a practical pull: late in training the batch is large, so the run takes fewer steps and parallelizes better.

The rule changes for normalized optimizers. Meterez et al. (2025, Seesaw) argue that for Adam-type updates a batch doubling at fixed rate is worth a rate cut of only √2, not 2. They confirm it at 150M-600M parameters: a ramp matches cosine decay at equal compute only if each batch doubling also cuts the rate by √2.

Muon (Jordan et al., 2024) is used for the hidden matrices of many language models. It replaces each matrix's update with an orthogonal matrix of fixed size. A larger batch makes the gradient direction cleaner but cannot make Muon's step shorter; only the learning rate can. That gives a reason to expect a ramp to be a weaker stand-in for decay under Muon than under SGD or Adam.

We compare four kinds of schedule at the same token budget, each at its own best learning rate: constant rate and batch, rate decay at a constant batch, batch ramp at a constant rate, and both together. We find:

1. **A constant-rate ramp recovers only part of a decay's gain.** At width 64 and 205k tokens, ramps of 2x-16x close 23-32% of the gap between the constant schedule and the best decay (Section 3.1).
2. **The decay a ramp matches does not follow 1/K or 1/√K under Muon.** At width 64 and 205k tokens every ramp from 2x to 16x matches a decay to 0.68-0.75 of the peak. The Adam-only control matches 1/K closely (Section 3.2).
3. **Adding a ramp to a decay does not help.** Seesaw-style arms that combine a ramp of K with a decay to 1/√K lose 0.013-0.050 to the decay they are meant to equal (Section 3.3).

Who it is for: anyone deciding whether to grow the batch instead of decaying the learning rate in a Muon run.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head, 2 layers and 2 heads. Width 64 has 238,016 parameters and width 32 has 92,384. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains, with the same peak learning rate. In the Adam-only control the block matrices also use Adam (betas 0.9 and 0.95) at that rate. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens and 64-token sequences.

**Schedules.** Every run sees the same number of tokens: 400 steps at batch 8 (204,800 tokens) or 200 steps (102,400 tokens). All runs warm up over the first 5%. Decay arms hold the peak rate, then decay linearly over the last half of the tokens to a floor of 0.5, 0.25, 0.125, 0.0625 or 0 times the peak (a warmup-stable-decay schedule). Ramp arms keep the peak rate and grow the batch over the same last half, from 8 to 8K sequences. The 1/g ramp sets the batch to 8/g, where g falls linearly from 1 to 1/K with tokens seen; the batch then grows the way the noise scale shrinks under a linear rate decay. The linear ramp grows the batch linearly with tokens. Because tokens are fixed, a ramp run takes fewer steps: 351 at 2x and 308 at 16x for the 1/g ramp, 239 for the linear 16x ramp, against 400. Schedules follow tokens seen, not steps. Combined arms use both, for example a 16x ramp with a decay to 0.25.

**Learning rate.** Each arm is swept over 5-7 peak rates, 0.00125-0.02 for Muon (plus 0.04 for one arm) and 0.001-0.016 for Adam, and scored at its best. No best rate sits at the edge of its sweep.

**Matched decay floor.** For each setting, the decay arms give a curve of loss against the floor (the constant schedule counts as floor 1). The matched floor of a ramp is where its loss crosses that curve, interpolated in log floor between the constant schedule and the best decay. The share of the decay gain is (constant loss − ramp loss) / (constant loss − best decay loss).

**Runs.** 240 new runs, each 2-15 s on one laptop CPU thread (9 runs went over 10 s while the machine was shared). Settings: Muon at width 64 with 205k tokens (83 runs), Muon at width 32 with 205k tokens (51), Muon at width 64 with 102k tokens (50), and Adam only at width 64 with 205k tokens (56). The earlier batch-size packs on this testbed vary the batch between runs, not within one, so none of their runs could be reused.

## 3 Results

| Arm | Muon w64, 205k | Muon w32, 205k | Muon w64, 102k | Adam only w64, 205k |
|---|---|---|---|---|
| constant | 4.523 | 4.604 | 4.773 | 4.711 |
| best decay (floor) | 4.466 (1/8) | 4.529 (1/16) | 4.699 (1/4) | 4.760 (1/4) |
| ramp x2 | 4.508 (0.73) | 4.573 (0.54) | 4.733 (0.48) | 4.732 (0.55) |
| ramp x4 | 4.510 (0.75) | 4.560 (0.41) | 4.724 (0.40) | 4.756 (0.28) |
| ramp x8 | 4.505 (0.68) | 4.555 (0.37) | 4.731 (0.45) | 4.779 (0.13) |
| ramp x16 | 4.509 (0.74) | 4.557 (0.38) | 4.739 (0.53) | 4.786 (0.10) |
| linear ramp x16 | 4.556 | 4.582 (0.64) | 4.854 | not run |
| ramp x16 with decay to 1/4 | 4.499 | 4.543 | 4.763 | not run |
| share of decay gain, ramps | 23-32% | 41-66% | 45-65% | not defined |

**Table 1.** Under Muon a constant-rate ramp lands between the constant schedule and the best decay, closest to the constant schedule at width 64 with 205k tokens. Validation loss of each arm at its own best learning rate; in brackets, the matched decay floor (no bracket: worse than the constant schedule). Plain-SGD rule: ramp xK matches floor 1/K; square-root rule: 1/√K. For Adam only, no decay beats the constant schedule, so the matched floor there means "the decay whose loss penalty is the same" and the gain share is not defined.

### 3.1 A ramp recovers part of a decay's gain

In every Muon setting each ramp beats the constant schedule and loses to the best decay (Table 1, Figure 1a). At width 64 and 205k tokens the best ramp, 8x, reaches 4.505 against 4.523 for the constant schedule and 4.466 for the best decay, 32% of the gain. The best ramp factor is inside the swept range in every Muon setting: 8x at 205k tokens at both widths, 4x at 102k tokens. Larger ramps lose again because they take fewer steps.

The share of the gain is largest in the smaller or shorter settings: 41-66% at width 32 and 45-65% at 102k tokens, against 23-32% at width 64 with 205k tokens. With two widths and two lengths this is a direction, not a fitted trend.

The best learning rate of a ramp sits between the constant schedule and the decays: 0.0025-0.005 at width 64, where the constant schedule is best at 0.0025 and every decay at 0.005 (Figure 2a). A decay lets the run use a higher peak rate; a ramp only partly does.

![](figs/fig2_lr_sweeps.png)

**Figure 2.** Under Muon the ramp's sweep sits between the constant schedule and the decays at every rate above the best; under Adam only, every schedule change is worse than the constant schedule. Validation loss against peak learning rate at width 64 and 205k tokens. (a) Muon. (b) Adam only, where the loss jumps between 2x and 4x the best rate.

### 3.2 The matched decay does not follow either rule under Muon

At width 64 and 205k tokens the matched floor is 0.73, 0.75, 0.68 and 0.74 for ramps of 2x, 4x, 8x and 16x (Figure 1b). The plain-SGD rule predicts 0.5 down to 0.0625 and the square-root rule 0.71 down to 0.25. Only the 2x ramp is near a rule. Growing the batch further buys nothing.

At width 32 the matched floor falls from 0.54 at 2x to 0.41 at 4x and 0.37 at 8x, close to the square-root rule (0.50 and 0.35), and then stops at 0.38 for 16x (rule: 0.25). At 102k tokens it stays in 0.40-0.53. No Muon setting follows the plain-SGD rule past 2x.

The Adam-only control follows the plain-SGD rule: 0.55, 0.28, 0.13 and 0.10 against 0.5, 0.25, 0.125 and 0.0625. In these runs a decay hurts Adam (the constant schedule is best), and a ramp of K hurts by about as much as a decay to 1/K. This control is weak: it shows the ramp and decay move together under Adam, not that the ramp helps. It does show the flat Muon curve is not a property of the testbed or the ramp code.

A likely reason, not tested here: Muon's orthogonalized update has a fixed size, so a larger batch only cleans the update's direction, while a decay also shrinks the step. Under Adam, a cleaner gradient changes the size of the normalized step too.

### 3.3 Combining ramp and decay, and the linear ramp

Seesaw's rule says a ramp of K plus a decay to 1/√K equals a decay to 1/K. Under Muon the combined arms lose to that decay in every case: 4x with a decay to 0.5 reaches 4.482 against 4.468 for a decay to 0.25; 16x with a decay to 0.25 loses 0.031 at width 64, 0.014 at width 32 and 0.050 at 102k tokens against a decay to 1/16. A ramp with a decay to 0 loses 0.022 to the decay to 0 alone. The extra steps of the constant batch are worth more than the noise the ramp removes.

The linear ramp, which grows the batch early in the window, is better than the 1/g ramp at 4x (4.496, matched floor 0.56) and worse than the constant schedule at 16x in two of three Muon settings (4.556 and 4.854), because it takes only 239 steps.

## 4 Related work

Closest paper: Meterez et al. (2025, Seesaw) derive that for normalized SGD a batch doubling at fixed rate equals a rate cut of √2, and show at 150M-600M parameters with Adam-type training that a batch ramp matches cosine decay when each doubling also cuts the rate by √2. We test the same equivalence under Muon at equal tokens and find the matched decay does not scale with the ramp at all past 2x at width 64.

Smith et al. (2017) introduced batch increase in place of decay for SGD with momentum on images. Merrill et al. (2025) grow the batch early in training up to a measured critical batch. Naganuma and Gupta (2026) adapt the batch online for Muon from a spectral-norm noise scale at 160M parameters and match constant-batch loss in fewer steps, without comparing against a decay at equal tokens. Wang et al. (2026) and Li et al. (2026) derive optimal batch schedules from scaling-law and convex theory; both favour large batches late. Hägele et al. (2024) and Hu et al. (2024) show that a short linear decay at the end of a constant-rate run (warmup-stable-decay) matches cosine, the decay arms used here.

## 5 Limits and open questions

All models have 2 layers and 92k-238k parameters, train for 102k-205k tokens on a laptop CPU, and use one learning-rate sweep per arm with no repeated runs; nothing is checked on a GPU or above 238k parameters. Differences between the 1/g ramp arms (at most 0.005 at width 64) are close to the noise of a single run, so the flat matched-floor curve at width 64 could hide a small slope. The share of the decay gain falls from the smaller and shorter settings to width 64 with 205k tokens, but two widths and two lengths cannot fix a trend. The Adam-only control is in a regime where no decay helps, so it does not test the square-root rule directly. The ramp always covers the last half of the tokens and starts at batch 8, far below the critical batch. Open questions, each with a command, are in direction/IDEAS.md.

## References

- Smith, S. L., Kindermans, P.-J., Ying, C., and Le, Q. V. Don't decay the learning rate, increase the batch size. ICLR 2018. arXiv:1711.00489.
- Meterez, A., et al. Seesaw: Accelerating training by balancing learning rate and batch size scheduling. arXiv:2510.14717, 2025.
- Merrill, W., et al. Critical batch size revisited: A simple empirical approach to large-batch language model training. arXiv:2505.23971, 2025.
- Naganuma and Gupta. Adaptive batch sizes for Muon. arXiv:2602.03001, 2026.
- Wang et al. Fast catch-up, late switching: Optimal batch size scheduling via functional scaling laws. arXiv:2602.14208, 2026.
- Li et al. Towards joint scaling laws with optimal batch size schedules. arXiv:2607.27731, 2026.
- Hägele, A., Bakouch, E., Kosson, A., Ben Allal, L., Von Werra, L., and Jaggi, M. Scaling laws and compute-optimal training beyond fixed training durations. arXiv:2405.18392, 2024.
- Hu, S., et al. MiniCPM: Unveiling the potential of small language models with scalable training strategies. arXiv:2404.06395, 2024.
- Hoffmann, J., et al. Training compute-optimal large language models. arXiv:2203.15556, 2022.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
