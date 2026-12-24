---
name: dev-run
description: "Runs an lpcstudy preset on a registered development seed with provenance and the compute limits of LPC.AUTH.3. Use for smoke checks, pilot-size rehearsals, and precision estimates. Never for confirmatory runs."
argument-hint: "[preset: smoke|pilot|full] [seed id: DEV-n]"
arguments: preset seed
---

Run preset **$preset** on development seed **$seed**.

Registered development seeds:
!`python3 -c "import json; [print(s['id'], s['status'], '-', s['use']) for s in json.load(open('seeds/development_seeds.json'))['seeds']]"`

Running presets:
!`pgrep -fa "lpcstudy --preset" || echo "no preset running"`

GPU:
!`nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "no NVIDIA GPU visible"`

## Steps

1. **Seed.** `$seed` must be in the list above.
2. **Start:** `tools/run_preset.sh $preset $seed runs/dev/$seed`. The script checks the seed, takes the GPU lock, checks the weekly GPU hours and writes `run.meta.json`. Presets larger than `smoke` start in the background.
   - Exit code 75: the GPU is busy. Do other work, or use the second development slot (`LPC_GPU_LOCK=/tmp/lpcstudy-gpu-2.lock`).
   - Exit code 65: the weekly GPU budget (60 h) is used. Tell the owner.
3. **Follow** the run with `tail -n 5` on the log that the script prints, every few minutes at most.
4. **Check the output.** The header reads `DEVELOPMENT ($seed): not a hypothesis test`. Report a failed validation gate.
5. **Report** the key numbers, the output path and the wall-clock time in at most 10 lines.
