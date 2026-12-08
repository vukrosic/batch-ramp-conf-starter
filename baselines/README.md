# Baselines: does a batch ramp match a learning-rate decay at equal tokens under Muon?

Score on this pack's test: validation loss at each method's own best peak learning rate, Muon, 2 layers, width 64 (238,016 parameters), 204,800 training tokens, starting batch 8. Lower is better. Numbers come from runs/summary.json.

| # | Method or rule | Source | What it predicts | How to score it here | Score |
|---|---|---|---|---|---|
| 1 | Warmup-stable-decay, linear decay to zero | Hägele et al. 2024 (arXiv:2405.18392); Hu et al. 2024, MiniCPM (arXiv:2404.06395) | A short linear decay at the end of a constant-rate run matches cosine | decay to 0 over the last half of tokens, constant batch | 4.477 |
| 2 | Decay to a nonzero floor (10% of peak) | Hoffmann et al. 2022, Chinchilla (arXiv:2203.15556) | Ending at about 10% of the peak rate is better than ending at zero | decay to 1/8 of peak (nearest swept floor), constant batch; best arm of the study | 4.466 |
| 3 | Increase the batch instead of decaying | Smith et al. 2017 (arXiv:1711.00489) | A ramp of K at constant rate matches a decay to 1/K | 1/g batch ramp at constant rate; best factor 8x shown (2x 4.508, 4x 4.510, 16x 4.509) | 4.505 |
| 4 | Seesaw: ramp K with decay to 1/√K | Meterez et al. 2025 (arXiv:2510.14717) | Matches a decay to 1/K at fewer steps | 4x ramp with decay to 0.5 (target: decay to 0.25, 4.468); 16x with decay to 0.25 gives 4.499 (target 4.468) | 4.482 |
| 5 | Batch size warmup | Merrill et al. 2025 (arXiv:2505.23971) | Growing the batch toward the critical batch costs little loss | linear batch ramp at constant rate, 4x (16x gives 4.556) | 4.496 |
| | constant rate and batch (plain, extra row) | default | | constant schedule after warmup | 4.523 |
