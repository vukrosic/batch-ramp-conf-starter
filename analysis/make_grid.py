"""Write the run grids for the batch-ramp study.

    python3 analysis/make_grid.py

Every run spends the same tokens: 400 steps x batch 8 x 64 tokens = 204,800 tokens.
Arms (all with 5% warmup; decay and ramp share the same window, the last 50% of tokens):
  const        constant lr, constant batch 8
  decay_f      lr falls linearly to f x peak, constant batch 8
  inv_K        constant lr, batch grows from 8 to 8K as 1/g (g falls linearly from 1 to 1/K)
  lin_K        constant lr, batch grows linearly from 8 to 8K
  both_K_f     lr falls to f x peak and the batch grows to 8K (inv shape) at the same time
Muon at width 64 (all arms), width 32 and width 64 with half the tokens (200 steps, 10 arms); Adam-only at width 64.
Width 128 was dropped: a run took 55 s on the shared server and over 10 s on the laptop.
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = dict(data="fineweb_v1024", layers=2, heads=2, seq=64, batch=8, steps=400, eval_tokens=16384,
            warmup=0.05, decay=0.5)
MUON_LR = [0.00125, 0.0025, 0.005, 0.01, 0.02]
ADAM_LR = [0.001, 0.0014, 0.002, 0.0028, 0.004, 0.008, 0.016]


def arms(full=True, adam=False):
    out = {"const": dict(sched="const")}
    for f in ([0.5, 0.25, 0.125, 0.0625, 0.0] if full else [0.25, 0.0625, 0.0]):
        out[f"decay_{f:g}"] = dict(sched="wsd", min_lr_frac=f)
    for K in [2, 4, 8, 16]:
        out[f"inv_{K}"] = dict(sched="const", batch_ramp=K, ramp_shape="inv")
    if not full and not adam:
        out["lin_16"] = dict(sched="const", batch_ramp=16, ramp_shape="lin")
        out["both_16_0.25"] = dict(sched="wsd", min_lr_frac=0.25, batch_ramp=16, ramp_shape="inv")
    if full:
        for K in (4, 16):
            out[f"lin_{K}"] = dict(sched="const", batch_ramp=K, ramp_shape="lin")
        out["both_4_0.5"] = dict(sched="wsd", min_lr_frac=0.5, batch_ramp=4, ramp_shape="inv")
        out["both_16_0.25"] = dict(sched="wsd", min_lr_frac=0.25, batch_ramp=16, ramp_shape="inv")
        out["both_4_0"] = dict(sched="wsd", min_lr_frac=0.0, batch_ramp=4, ramp_shape="inv")
    return out


def rows(d, opt, lrs, full, steps=400):
    for arm, extra in arms(full, opt == "adam").items():
        for lr in lrs:
            args = dict(BASE, d=d, lr=lr, steps=steps, **extra)
            if opt == "adam":
                args["opt"] = "adam"
            yield dict(tag=f"{opt}_d{d}{'' if steps == 400 else f's{steps}'}_{arm}_lr{lr:g}", args=args)


def write(name, it):
    p = os.path.join(ROOT, "runs", "grids", name)
    with open(p, "w") as f:
        n = 0
        for r in it:
            f.write(json.dumps(r) + "\n"); n += 1
    print(p, n)


if __name__ == "__main__":
    write("muon_d64.jsonl", rows(64, "muon", MUON_LR, True))
    write("muon_d32.jsonl", rows(32, "muon", MUON_LR, False))
    write("muon_d64s200.jsonl", rows(64, "muon", MUON_LR, False, steps=200))
    write("adam_d64.jsonl", rows(64, "adam", ADAM_LR, False))
