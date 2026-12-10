# Unicycle PPO handoff

> Continued in [docs/HANDOFF_UNICYCLE_DEMO.md](docs/HANDOFF_UNICYCLE_DEMO.md): reproduction checks, forecasting and perception studies, the laptop controller for the lab robot's PV relay, demo predictions and next steps.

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

## Reproduce the ICRA 2023 paper results

The original GST policies (Liu et al., "Intention Aware Robot Crowd Navigation with Attention-Based Interaction Graph", arXiv 2203.01821) run in the paper's holonomic 20-human simulator, not the native Waffle unicycle one. That code targets gym 0.15 and OpenAI Baselines, so use a separate environment. The commit and Python version below are the ones verified on Windows.

    py -3.12 -m venv .venv-paper
    $pp = '.\.venv-paper\Scripts\python.exe'
    & $pp -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
    & $pp -m pip install "numpy==1.26.4" "scipy<1.15" "matplotlib<3.10" "pandas<2.3" cloudpickle joblib opencv-python-headless tqdm click six
    & $pp -m pip install --no-deps gym==0.15.7
    git clone https://github.com/openai/baselines.git ../openai-baselines
    git -C ../openai-baselines checkout ea25b9e8b234e6ee1bca43083f8f3cf974143998
    $pl = & $pp -c "import sysconfig; print(sysconfig.get_path('platlib'))"
    Copy-Item vendor/win_amd64_cp312/rvo2.cp312-win_amd64.pyd -Destination $pl
    Set-Content -Encoding ascii "$pl\openai_baselines.pth" (Resolve-Path ../openai-baselines).Path
    & $pp -u scripts/run_paper_test.py --model_dir trained_models/GST_predictor_rand --test_model 41665.pt
    & $pp -u scripts/run_paper_test.py --model_dir trained_models/GST_predictor_non_rand --test_model 41200.pt

Baselines is put on the path rather than pip-installed because its `setup.py` requires TensorFlow, which none of the imported modules use. `scripts/run_paper_test.py` explains why `test.py` is not called directly.

`trained_models/GST_predictor_non_rand/configs/config.py` shipped with `sim.predict_method = 'none'` (and env `CrowdSimVarNum-v0`), which cannot load `41200.pt`: that checkpoint expects GST-predicted 12-dimensional spatial edges. It now uses `'inferred'` with `CrowdSimPredRealGST-v0`, so those two files no longer match `SHA256SUMS.txt`.

Results on the 500 test cases, 2026-12-09, against "Ours (GST, HH attn)" in the paper's Tables I and II:

| Humans | Source | SR | NT (s) | PL (m) | ITR (%) | SD (m) |
|---|---|---:|---:|---:|---:|---:|
| Randomized | Paper | 89.0 | 15.03 | 21.31 | 4.18 | 0.44 |
| Randomized | Rerun | 88.0 | 14.20 | 20.10 | 8.34 | 0.41 |
| Not randomized | Paper | 94.0 | 17.64 | 22.51 | 3.06 | 0.43 |
| Not randomized | Rerun | 92.0 | 15.42 | 20.96 | 4.23 | 0.44 |

Success rates agree within the 500-episode sampling error. The released randomized-human checkpoint intrudes on predicted human paths about twice as often as reported, with shorter and faster paths; the cause has not been investigated.
