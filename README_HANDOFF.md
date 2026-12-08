# Unicycle PPO handoff

Source snapshot: branch unicycle-ppo-fix, commit 8ff41c88d5a9cf341da9f059840be411fb944783. This folder is a source snapshot with selected weights and experiment evidence. Run commands from this folder. The original README describes upstream projects and their separate requirements.

## Setup

Use 64-bit Python 3.12. Reproduction below runs on CPU. The archived benchmarks ran with PyTorch 2.5.1+cu121 using its CPU path. Install PyTorch 2.5.1 and the pinned native-unicycle requirements into a fresh environment.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
    .\.venv\Scripts\python.exe -m pip install -r requirements-unicycle-handoff.txt
    $py = '.\.venv\Scripts\python.exe'
    $platlib = & $py -c "import sysconfig; print(sysconfig.get_path('platlib'))"
    Copy-Item vendor/win_amd64_cp312/rvo2.cp312-win_amd64.pyd -Destination $platlib
    & $py -c "import torch, gym, numpy, rvo2; print(torch.__version__, gym.__version__, numpy.__version__, rvo2.__file__)"

The bundled RVO2 module matches the Windows CPython 3.12 x64 reference environment. On another platform, install the requirements and a compatible PyTorch build, then build the bundled Apache-2.0 RVO2 sources with a C++ compiler using `python -m pip install --no-build-isolation ./vendor/Python-RVO2`. Upstream Python-RVO2 revision: c2c46ba8d59556aa10faf03479293236efea154d. External Python and PyTorch packages are installed separately. The original upstream requirements files are also preserved.

## Reproduce the 61.1% held-out result

The adaptive variant reached 44 successes, 28 collisions and zero timeouts on 72 non-yielding seeds 1600–1671. The original shield reached 32 successes, 39 collisions and one timeout on the same seeds. The default all-around recommendation is still the original shield with the empty-replay checkpoint. Neither controller requires retraining.

    & $py scripts/unicycle/predictive_bench.py adaptive --tag handoff_repro_adaptive --phase test --seed-offset 600 --episodes 72 --num-envs 12 --horizon 2.5
    & $py scripts/unicycle/predictive_bench.py shield --tag handoff_repro_shield --phase test --seed-offset 600 --episodes 72 --num-envs 12 --horizon 2
    & $py scripts/unicycle/predictive_summary.py unicycle_results/handoff_repro_shield unicycle_results/handoff_repro_adaptive

The raw archived outcomes are in `unicycle_results/predict_20261130_transfer_adaptive/oblivious.json` and the matching `predict_20261130_transfer_shield/oblivious.json`. The paired summary is `unicycle_results/predict_20261130_summary/transfer.jsonl`. Other scenarios, clean and stressed panels, failure replays, plots, and research reports are included under `unicycle_results/` and `docs/`.

## Train and test

The empty-replay checkpoint was fine-tuned from the bundled Dstat seed-2 policy. The original configuration and training curves accompany the checkpoint. To train a new run without overwriting the archived weights:

    & $py scripts/unicycle/train.py --stage E --set unicycle.empty_episode_prob=0.25 --seed 11 --steps 12480 --paired-val --normalize-returns --eval-interval 25 --init trained_models/unicycle_waffle/Dstat_s2/checkpoints/best_val.pt --out unicycle_runs/handoff_empty_replay --cpu

Omit `--cpu` with a compatible CUDA-enabled PyTorch installation to match the original training backend. A new training run is separate from the deterministic checkpoint benchmark.

    & $py -m unittest tests.test_unicycle_predictive tests.test_unicycle_deployment tests.test_unicycle_shield tests.test_unicycle_dynamics tests.test_unicycle_env tests.test_unicycle_learning

The broader Waffle/Gazebo suite has additional optional dependencies and Linux-only CPU-affinity coverage. Its existing Windows discovery errors are documented in the reports.

## Included weights and evidence

- Empty replay and the best Stage E standing-obstacle run, plus Stage A, moving-crowd and static PPO reference checkpoints. The clearance challenger and small selective residual are included to reproduce their documented comparisons.
- Original randomized and non-randomized GST PPO policies, both pretrained GST predictor weights and their configs.
- Research results, original per-episode outcomes, trajectory audits, plots and shipped training curves. Other historical runs retain configuration and metrics without intermediate weights. Unused duplicate ORCA/SF starting weights, scratch weights, console logs and the separate empty upstream source submodule were omitted.
- `SHA256SUMS.txt` records every payload member with its hash. The easiest entry point for model choices and results is `docs/PPO_PREDICTIVE_NAVIGATION_REPORT.md`.
