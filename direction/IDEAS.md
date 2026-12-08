# Open questions

Each one starts from this pack's code. Runs use the main setting unless stated: 2 layers, width 64, 64-token sequences, starting batch 8, 204,800 tokens, ramp and decay over the last half of the tokens. Commands run from the pack folder.

1. **Does the ramp's benefit come from fewer steps or from less noise?** Hold the step count at 400 and let the ramp add tokens instead (no token budget). If the ramp then matches a deep decay, the equal-token ramp loses because it takes fewer steps.
   `python3 testbed/train.py --d 64 --layers 2 --heads 2 --seq 64 --batch 8 --steps 400 --sched const --batch_ramp 8 --decay 0.5 --lr 0.005` (needs a fixed-steps switch in the ramp loop).
2. **Does Muon's momentum blunt the ramp?** Rerun the ramp arms at momentum 0.8 and 0.99. A bigger batch averages away noise that momentum already averages; with low momentum the matched decay floor should fall toward the 1/K line.
   `... --sched const --batch_ramp 8 --momentum 0.8`
3. **Start the ramp earlier.** Ramp over the whole run instead of the last half (ramp start 0). Seesaw ramps from the first decay step; an early ramp may buy more.
   `... --sched const --batch_ramp 8 --ramp_start 0`
4. **Larger starting batch.** Start at batch 32 with the same token budget (100 steps). Near the critical batch (about 70-170 sequences at this size, from the critical-batch study) a ramp should lose even more.
5. **Geometric ramp.** The code has a geometric shape (batch doubles at even token intervals, like Smith et al. 2017's step ramp). Compare it with the 1/g and linear shapes at K = 4 and 16.
   `... --sched const --batch_ramp 16 --ramp_shape geo`
6. **Adam control with a stable baseline.** In this pack's Adam-only runs no decay helps and the learning-rate sweep jumps at 2x the best rate. A longer warmup or lower beta2 might make decay help under Adam, which would test the square-root rule (Seesaw) directly.
7. **Width 128 and up on a GPU.** Width 128 took over 10 s per run on the laptop. The matched floor near 0.7 should be checked at 1M-20M parameters before anyone relies on it.
8. **What Muon update size does a ramp change?** Log the update norm and the gradient noise share per step. Muon's orthogonalized update has a fixed size, so a bigger batch cannot shrink it; only the direction gets cleaner. Measuring the cosine between successive updates would show how much cleaner.
