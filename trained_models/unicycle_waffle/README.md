# Native-unicycle (TurtleBot3 Waffle Pi) PPO checkpoints — branch unicycle-ppo-fix

Copies of the best-validation checkpoints (`best_val.pt`, state_dict of `rl.networks.model.Policy`) with the
exact run configuration (`run.json`), training/validation curves and stop reason (`done.json`). Existing
holonomic models in `trained_models/` are untouched. Evaluate with, e.g.:

    python scripts/unicycle/evaluate.py --run trained_models/unicycle_waffle/Dmixrn_s1 --ckpt best_val.pt --episodes 500

| run | stage / setting |
|---|---|
| A_corr_s* | stage A, no pedestrians (final, 100 % held-out success) |
| B_s*, C_s* | stages B/C, oblivious pedestrians (upstream protocol) |
| Cmixrn_s*, Dmixrn_s* | stages C/D, mixed-awareness pedestrians, return normalisation (final configuration) |
| Dmixgst_s* | stage D mixed, return normalisation, GST predictor |
| D_s* | stage D oblivious (curriculum) |
| legD_s* | previous (committed) legacy unicycle path retrained under the same protocol |
| Dstat_s* | stage D mixed + 40 % static pedestrians, fine-tuned 300k steps from Dmixrn (best static-obstacle performance) |
