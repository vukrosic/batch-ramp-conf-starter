"""Batch ramp vs learning-rate decay at equal tokens: tables, matched decay depth, Figure 1 and Figure 2.

    python3 analysis/ramp_analysis.py            # reads runs/new.jsonl, writes runs/summary.json, figs/

For every setting (optimizer, width, steps) and arm, each arm keeps its lowest-loss learning rate.
Matched decay floor of a ramp: the floor f at which the decay arms (const = floor 1) reach the ramp's
loss, by linear interpolation of best loss against log2(f) between neighbouring floors.
Rules for which floor a batch ramp of factor K should match:
  linear rule (Smith et al. 2017, plain SGD): f = 1/K
  square-root rule (Meterez et al. 2025, Seesaw, normalized SGD and Adam): f = 1/sqrt(K)
"""
import json, math, os, re, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    rows = {}
    for name in ("new.jsonl",):
        p = os.path.join(ROOT, "runs", name)
        for l in open(p):
            r = json.loads(l)
            rows[r["tag"]] = r
    return list(rows.values())


def setting_of(tag):
    m = re.match(r"(muon|adam)_d(\d+)(?:s(\d+))?_(.+)_lr([\d.e-]+)$", tag)
    opt, d, s, arm, lr = m.groups()
    return (opt, int(d), int(s or 400)), arm, float(lr)


def best_table(rows):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        st, arm, lr = setting_of(r["tag"])
        v = r["val_loss"] if math.isfinite(r["val_loss"]) else 99.0
        by[st][arm].append((lr, v, r))
    out = {}
    for st, arms in by.items():
        out[st] = {}
        for arm, pts in arms.items():
            pts.sort()
            lrs = [p[0] for p in pts]
            i = min(range(len(pts)), key=lambda k: pts[k][1])
            out[st][arm] = dict(loss=pts[i][1], lr=pts[i][0], edge=i in (0, len(pts) - 1), n=len(pts),
                                steps=pts[i][2].get("steps_done"), lrs=lrs,
                                sweep=[[p[0], p[1]] for p in pts], seconds=max(p[2]["seconds"] for p in pts))
    return out


def floor_curve(arms):
    """(log2 floor, loss) points of const + decay arms with floor > 0, sorted by floor high to low."""
    pts = [(0.0, arms["const"]["loss"])] if "const" in arms else []
    for a, v in arms.items():
        if a.startswith("decay_"):
            f = float(a.split("_")[1])
            if f > 0:
                pts.append((math.log2(f), v["loss"]))
    return sorted(pts, reverse=True)


def matched_floor(curve, loss):
    """Floor at which the decay curve reaches this loss; None if outside the tested floors."""
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        lo, hi = min(y0, y1), max(y0, y1)
        if lo <= loss <= hi and y0 != y1:
            return 2 ** (x0 + (loss - y0) * (x1 - x0) / (y1 - y0))
    return None


def main():
    rows = load()
    T = best_table(rows)
    summary = {"settings": {}, "n_runs": len(rows)}
    for st in sorted(T):
        arms = T[st]
        key = f"{st[0]}_d{st[1]}_s{st[2]}"
        if "const" not in arms or not any(a.startswith("decay_") for a in arms):
            continue
        curve = floor_curve(arms)
        c = arms.get("const", {}).get("loss")
        bestdec = min((v["loss"], a) for a, v in arms.items() if a.startswith("decay_"))
        ent = dict(arms=arms, best_decay=bestdec[1], best_decay_loss=bestdec[0], matched={})
        for a, v in arms.items():
            if a.startswith(("inv_", "lin_")):
                K = float(a.split("_")[1])
                f = matched_floor(curve, v["loss"])
                ent["matched"][a] = dict(K=K, floor=f, linear_rule=1 / K, sqrt_rule=1 / math.sqrt(K),
                                         gain_share=(c - v["loss"]) / (c - bestdec[0]) if c else None,
                                         below_all=v["loss"] < min(y for _, y in curve))
        summary["settings"][key] = ent
    json.dump(summary, open(os.path.join(ROOT, "runs", "summary.json"), "w"), indent=1, default=str)
    # printed table
    for key, ent in summary["settings"].items():
        print(f"\n== {key}  best decay {ent['best_decay']} {ent['best_decay_loss']:.4f}")
        for a, v in sorted(ent["arms"].items(), key=lambda x: x[1]["loss"]):
            m = ent["matched"].get(a)
            extra = ""
            if m:
                fs = f"{m['floor']:.3f}" if m["floor"] else ("below all decays" if m["below_all"] else "n/a")
                extra = f"  matched floor {fs} (1/K {m['linear_rule']:.3f}, 1/sqrt K {m['sqrt_rule']:.3f}) gain share {m['gain_share']:.2f}"
            print(f"  {a:14s} {v['loss']:.4f} lr {v['lr']:g}{' EDGE' if v['edge'] else ''} steps {v['steps']} "
                  f"max {v['seconds']}s{extra}")
    if "--fig" in sys.argv or True:
        figs(summary)


def figs(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(ROOT, "figs"), exist_ok=True)
    S = summary["settings"]
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    # (a) loss above const per arm group, settings as colours
    order = ["const", "decay_0.5", "decay_0.25", "decay_0.125", "decay_0.0625", "decay_0",
             "inv_2", "inv_4", "inv_8", "inv_16", "lin_4", "lin_16", "both_4_0.5", "both_16_0.25", "both_4_0"]
    labels = {"const": "constant", "decay_0": "decay to 0"}
    cols = {"muon_d64_s400": "#1f5fa8", "muon_d32_s400": "#5fa8d3", "muon_d64_s200": "#2a9d8f",
            "adam_d64_s400": "#c8553d"}
    names = {"muon_d64_s400": "Muon, width 64, 205k tokens", "muon_d32_s400": "Muon, width 32, 205k tokens",
             "muon_d64_s200": "Muon, width 64, 102k tokens", "adam_d64_s400": "Adam only, width 64, 205k tokens"}
    xs = {a: i for i, a in enumerate(order)}
    for j, (key, ent) in enumerate(sorted(S.items(), key=lambda x: list(cols).index(x[0]) if x[0] in cols else 9)):
        c0 = ent["arms"]["const"]["loss"]
        px = [xs[a] + (j - 1.5) * 0.17 for a in order if a in ent["arms"]]
        py = [ent["arms"][a]["loss"] - c0 for a in order if a in ent["arms"]]
        ax[0].scatter(px, py, s=16, color=cols.get(key, "k"), label=names.get(key, key), zorder=3)
    ax[0].axhline(0, color="grey", lw=0.6)
    for x0, x1, t in ((0.6, 5.4, "lr decay, batch 8"), (5.6, 11.4, "batch ramp, constant lr"), (11.6, 14.4, "both")):
        ax[0].axvspan(x0, x1, color="0.93" if t != "batch ramp, constant lr" else "0.97", zorder=0)
    ax[0].set_xticks(range(len(order)))
    ax[0].set_xticklabels([labels.get(a, a.replace("decay_", "to ").replace("inv_", "ramp x").replace("lin_", "lin ramp x")
                           .replace("both_", "both x").replace("_", " to ")) for a in order], rotation=60, ha="right",
                          fontsize=7)
    ax[0].set_ylabel("best loss minus constant-schedule loss")
    ax[0].set_title("(a) every arm at its own best learning rate")
    ax[0].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2, frameon=False)
    # (b) matched floor vs K
    Ks = [2, 4, 8, 16]
    kk = [1.5, 20]
    ax[1].plot(kk, [1 / k for k in kk], "k--", lw=1, label="linear rule 1/K (Smith et al. 2017)")
    ax[1].plot(kk, [1 / math.sqrt(k) for k in kk], "k:", lw=1.2, label="square-root rule 1/sqrt(K) (Seesaw)")
    for key, ent in S.items():
        for shape, mk in (("inv", "o"), ("lin", "s")):
            pts = [(m["K"], m["floor"]) for a, m in ent["matched"].items() if a.startswith(shape) and m["floor"]]
            if pts:
                pts.sort()
                ax[1].plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, ms=5, lw=1,
                           color=cols.get(key, "k"), ls="-" if shape == "inv" else "-.",
                           label=f"{names.get(key, key).split(',')[0]}, w{key.split('_d')[1].split('_')[0]}"
                                 f"{', 102k tokens' if key.endswith('s200') else ''}, {'1/g' if shape == 'inv' else 'linear'} ramp")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log", base=2)
    ax[1].set_xticks(Ks); ax[1].set_xticklabels([str(k) for k in Ks])
    ax[1].set_yticks([1, 0.5, 0.25, 0.125, 0.0625]); ax[1].set_yticklabels(["1", "1/2", "1/4", "1/8", "1/16"])
    ax[1].set_xlabel("batch ramp factor K (final batch / starting batch)")
    ax[1].set_ylabel("decay floor (share of peak lr) with equal loss")
    ax[1].set_title("(b) which decay a constant-learning-rate ramp matches")
    ax[1].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figs", "fig1_main.png"), dpi=150)
    # Figure 2: lr sweeps of const, best decay, inv_16 at muon d64
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.0))
    nice2 = {"const": "constant", "decay_0": "decay to 0", "decay_0.0625": "decay to 1/16",
             "inv_4": "batch ramp x4", "inv_16": "batch ramp x16"}
    for i, key in enumerate(["muon_d64_s400", "adam_d64_s400"]):
        if key not in S:
            continue
        ent = S[key]
        for a, c in (("const", "grey"), ("decay_0", "#1f5fa8"), ("decay_0.0625", "#5fa8d3"), ("inv_4", "#e9a03b"),
                     ("inv_16", "#c8553d")):
            if a in ent["arms"]:
                sw = ent["arms"][a]["sweep"]
                ax[i].plot([p[0] for p in sw], [p[1] for p in sw], marker="o", ms=3, color=c, label=nice2[a])
        ax[i].set_xscale("log", base=2)
        ax[i].set_xlabel("peak learning rate"); ax[i].set_ylabel("validation loss")
        ax[i].set_title(names[key]); ax[i].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figs", "fig2_lr_sweeps.png"), dpi=150)




def write_grid(n=12):
    """grid.jsonl: the best-lr run of key arms (10 s or less each) with its expected loss, for reproduce.sh."""
    grid = {json.loads(l)["tag"]: json.loads(l) for name in os.listdir(os.path.join(ROOT, "runs", "grids"))
            if name.endswith(".jsonl") for l in open(os.path.join(ROOT, "runs", "grids", name))}
    S = json.load(open(os.path.join(ROOT, "runs", "summary.json")))["settings"]
    rows = {r["tag"]: r for r in load()}
    want = [("muon_d64_s400", a) for a in ("const", "decay_0.125", "decay_0", "inv_2", "inv_8", "inv_16", "lin_16",
                                           "both_4_0.5")] + \
           [("adam_d64_s400", a) for a in ("const", "decay_0.25", "inv_16")] + [("muon_d32_s400", a) for a in ("const", "inv_16")]
    out = []
    for key, arm in want:
        v = S.get(key, {}).get("arms", {}).get(arm)
        if not v:
            continue
        opt, d, s = key.split("_")
        tag = f"{opt}_{d}{'' if s == 's400' else s}_{arm}_lr{v['lr']:g}"
        if tag in grid and tag in rows and rows[tag]["seconds"] <= 10:
            out.append(dict(tag=tag, args=grid[tag]["args"], expected_val_loss=rows[tag]["val_loss"],
                            wall_s=rows[tag]["seconds"]))
    with open(os.path.join(ROOT, "grid.jsonl"), "w") as f:
        for r in out[:n]:
            f.write(json.dumps(r) + "\n")
    print("grid.jsonl", len(out[:n]), "rows")


if __name__ == "__main__":
    main()
    if "--write-grid" in sys.argv:
        write_grid()
