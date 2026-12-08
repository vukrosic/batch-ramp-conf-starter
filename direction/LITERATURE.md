# Closest published work

Closest paper: Meterez et al. 2025 (arXiv 2510.14717, "Seesaw"): at 150M-600M parameters with Adam-type training, a batch ramp matches cosine decay at equal FLOPs only if each batch doubling also multiplies the learning rate by 1/sqrt(2); their theory says a batch doubling at fixed lr is worth a lr cut of sqrt(2) for normalized SGD, not 2 as for plain SGD (Smith et al. 2017, arXiv 1711.00489).

Other close work:
- Smith et al. 2017 (arXiv 1711.00489): SGD and momentum on images; growing the batch by the decay factor gives the same curve as lr decay.
- Naganuma and Gupta 2026 (arXiv 2602.03001): adaptive batch sizes from a spectral-norm gradient noise scale for Muon at 160M parameters; matches constant-batch loss with up to 66% fewer steps. It adapts the batch online and does not compare against lr decay at equal tokens.
- Wang et al. 2026 (arXiv 2602.14208): optimal batch schedules switch to large batches late ("fast catch-up").
- Li et al. 2026 (arXiv 2607.27731): closed-form batch schedule for a given lr schedule, convex theory.
- Merrill et al. 2025 (arXiv 2505.23971): batch size warmup from a measured critical batch.

Gap this starter takes: at equal tokens, under Muon and at small scale, how much of an lr decay's gain a constant-lr batch ramp recovers, and which decay depth a ramp of a given size matches (plain-SGD rule: ramp factor k = decay k; Seesaw rule for normalized optimizers: ramp k = decay sqrt(k)). Same arms with an Adam-only row to see if the answer is Muon-specific.

Verdict: PARTLY KNOWN. The ramp-vs-decay equivalence is published for SGD (Smith 2017) and Adam (Seesaw 2025). No paper measures it for Muon at equal tokens or tests which decay depth a constant-lr ramp matches. Novelty is narrow: a Muon check of the Seesaw rule plus the ramp-size to decay-depth map.
