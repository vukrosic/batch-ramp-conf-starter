<!-- starter-top:start -->
# Under Muon, a Batch Ramp Matches Only a Shallow Learning-Rate Decay

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** At equal training tokens, does growing the batch during a run at a constant learning rate match a learning-rate decay when the hidden matrices use Muon?

**Result:** Under Muon a constant-rate batch ramp of 2x-16x matches only a shallow decay (to about 0.7 of peak at width 64 and 205k tokens) and recovers 23-32% of the best decay's gain, while an Adam-only control tracks the plain-SGD rule of a decay to 1/K.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/batch-ramp-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/batch-ramp-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/batch-ramp-conf-starter
cd batch-ramp-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each one starts from this pack's code. Runs use the main setting unless stated: 2 layers, width 64, 64-token sequences, starting batch 8, 204,800 tokens, ramp and decay over the last half of the tokens. Commands run from the pack folder.

**Does the ramp's benefit come from fewer steps or from less noise?** Hold the step count at 400 and let the ramp add tokens instead (no token budget). If the ramp then matches a deep decay, the equal-token ramp loses because it takes fewer steps.
   `python3 testbed/train.py --d 64 --layers 2 --heads 2 --seq 64 --batch 8 --steps 400 --sched const --batch_ramp 8 --decay 0.5 --lr 0.005` (needs a fixed-steps switch in the ramp loop).

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Under Muon, a Batch Ramp Matches Only a Shallow Learning-Rate Decay".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter with environment, code, experiments and direction by Vuk Rosić.

At equal training tokens, growing the batch at a constant learning rate recovers only 23-32% of a learning-rate decay's gain under Muon (width 64, 238k parameters, 205k tokens), and every ramp from 2x to 16x matches the same shallow decay, to about 0.7 of the peak rate. An Adam-only control follows the plain-SGD rule (ramp K equals decay to 1/K). 240 runs on a laptop CPU. Closest paper: Meterez et al. 2025, Seesaw (arXiv 2510.14717).

The paper is PAPER.pdf, built from PAPER.md.

## What is inside

| Path | What it is |
|---|---|
| testbed | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices and Adam on embeddings, norms and head. Added here: a batch ramp (final batch over starting batch, three ramp shapes, same token budget, schedule follows tokens seen) and an Adam-only switch. |
| data | FineWeb-Edu tokens with a 1,024-token BPE vocabulary (see data/README.md). |
| analysis | The grid writer for every run grid of the study, the grid runner (at most 2 trainers at once), and the ramp analysis: best loss per arm, matched decay floor of each ramp, Figures 1 and 2, the reproduce grid. |
| runs | Every run row of the study, and the summary of best loss and learning rate per setting and arm with matched floors. |
| baselines/README.md | The 5 published schedule rules and their scores here. |
| direction | DIRECTION.md (question and result), IDEAS.md (open questions with commands), LITERATURE.md (verdict). |
| reproduce.sh | Reruns 12 runs and checks each loss against the expected value. |

## How to run

Install the packages in the training requirements file, build the data with the prepare script in the testbed, then run reproduce.sh: it trains 12 runs of 3-5 s each on one CPU thread and checks every loss. The ramp analysis script in the analysis folder rebuilds the summary and both figures from the run rows. The paper build script in the paper folder turns PAPER.md into PAPER.pdf. Single-run commands for each arm are in direction/IDEAS.md.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
