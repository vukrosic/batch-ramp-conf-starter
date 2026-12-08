# Research direction

- Question (one sentence): At equal training tokens, does growing the batch during a run at a constant learning rate match a learning-rate decay when the hidden matrices use Muon?
- One-sentence result: Under Muon a constant-rate batch ramp of 2x-16x matches only a shallow decay (to about 0.7 of peak at width 64 and 205k tokens) and recovers 23-32% of the best decay's gain, while an Adam-only control tracks the plain-SGD rule of a decay to 1/K.
- Findings (numbers, runs, how they were checked):
  - 240 new runs, 4 settings, every arm swept over 5-7 learning rates and scored at its best; no best at a sweep edge.
  - Muon width 64, 205k tokens: constant 4.523, best decay (to 1/8) 4.466, 1/g ramps 2x-16x 4.505-4.510, matched floors 0.68-0.75.
  - Muon width 32, 205k tokens: ramps recover 41-66%, matched floor 0.54 to 0.37 from 2x to 8x, then 0.38 at 16x.
  - Muon width 64, 102k tokens: ramps recover 45-65%, matched floors 0.40-0.53.
  - Adam only, width 64: matched floors 0.55, 0.28, 0.13, 0.10 for 2x-16x (1/K rule), but no decay beats the constant schedule there.
  - Seesaw-style ramp plus decay loses 0.013-0.050 to the decay it targets in every Muon setting.
  - Best ramp factor is interior in every Muon setting (8x, 8x, 4x).
- Who it is for (one sentence): Anyone choosing between a batch ramp and a learning-rate decay at the end of a Muon run.
- What is not shown yet: models above 238k parameters or deeper than 2 layers, a GPU check, other data, an Adam setting where decay helps, ramps that start earlier or at a larger batch, and why Muon's matched floor is flat (update size versus direction is untested).
