# Looping and Large Additive Signals Delay the Onset of Induction Heads in Attention-Only Transformers

Code and training logs for studying how weight tying (looping), sinusoidal step signals, and input injection affect induction-head formation in 2-layer attention-only transformers on the Omniglot 2-way 1-shot task.

## Setup

Tested with Python 3.11.16 and CUDA 13.2.

```bash
pip install -r requirements.txt
```

For CUDA 13.2 PyTorch wheels matching the tested environment:

```bash
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu132
```

## Usage

1. Extract ResNet-18 Omniglot features (writes `omniglot_features.pt`, ~39 MB):

```bash
python prepare_omniglot.py
```

2. Train a condition (saves checkpoints and `log.jsonl` under `checkpoints/<run>/seed_<seed>/`):

```bash
python train.py --run looped --tie-weights
python train.py --run looped_step_sign_flip --tie-weights --step-signal --step-mode sign_flip --seeds 0 1 2 3 4 5 6 7 8 9
```

Pass `--no-compile` to disable `torch.compile`, and `--overwrite` to replace an existing `log.jsonl`.

3. Run mechanistic analysis over saved checkpoints (requires `.pt` checkpoints from step 2):

```bash
python patch_training.py --run looped_inject --seeds 0 1 2 3 4
python probe_pt_copy.py --run looped_inject --seeds 0 1 2 3 4
python path_patch.py --ckpt checkpoints/looped_step_sign_flip/seed_1/final.pt
```

4. Generate per-seed diagnostic plots (writes to `graphs/<run>/seed_<seed>/`):

```bash
python plot.py --run looped_inject --seed 4
python plot.py --run looped --seed 0 --phase 100000 300000 --heatmap-steps 3000 6000 10000
```

## Experiment Conditions

All runs use `train.py` defaults (`d_model=128`, `n_heads=4`, `d_head=32`, `n_layers=2`, `lr=1e-5`, `batch=32`, 1M sequences) unless overridden below.

| Run (`--run`) | Extra `train.py` flags | Seeds |
| --- | --- | --- |
| `Non_looped_baseline` | *(none)* | 0-4 |
| `1_layer_baseline` | `--n-layers 1` | 0-4 |
| `d_head_16_model` | `--d-head 16` | 0-4 |
| `baseline_step` | `--step-signal` | 0-4 |
| `baseline_step_norm_only` | `--step-signal --step-mode norm_only` | 0-4 |
| `baseline_step_signal_only` | `--step-signal --step-mode signal_only` | 0-4 |
| `baseline_step_sign_flip` | `--step-signal --step-mode sign_flip` | 0-4 |
| `baseline_inject` | `--input-injection` | 0-4 |
| `baseline_inject_norm_only` | `--input-injection --inject-mode norm_only` | 0-4 |
| `baseline_inject_input_only` | `--input-injection --inject-mode input_only` | 0-4 |
| `looped` | `--tie-weights` | 0-4 |
| `looped_step` | `--tie-weights --step-signal` | 0-4 |
| `looped_step_norm_only` | `--tie-weights --step-signal --step-mode norm_only` | 0-9 |
| `looped_step_signal_only` | `--tie-weights --step-signal --step-mode signal_only` | 0-4 |
| `looped_step_sign_flip` | `--tie-weights --step-signal --step-mode sign_flip` | 0-9 |
| `looped_step_negative_shared` | `--tie-weights --step-signal --step-mode shared --norm-r -5.334` | 0-9 |
| `looped_step_shared_rand` | `--tie-weights --step-signal --step-mode shared_rand` | 0-4 |
| `looped_step_shared_r0.95` | `--tie-weights --step-signal --step-mode shared --norm-r 0.95` | 0-4 |
| `looped_step_shared_r2.25` | `--tie-weights --step-signal --step-mode shared --norm-r 2.25` | 0-4 |
| `looped_inject` | `--tie-weights --input-injection` | 0-4 |
| `looped_inject_norm_only` | `--tie-weights --input-injection --inject-mode norm_only` | 0-4 |
| `looped_inject_input_only` | `--tie-weights --input-injection --inject-mode input_only` | 0-4 |

## Tracked Logs & Notes

Model weights (`*.pt`) and generated plots (`graphs/`) are gitignored; `checkpoints/` tracks `log.jsonl` for all 22 conditions plus `probe_results.json` and path-patching logs for the four main architectures (`Non_looped_baseline`, `looped`, `looped_step`, `looped_inject`).

- **`Non_looped_baseline/` patching filenames:** Seeds 0-4 use `patching_over_steps_allL0.jsonl` (all four L0 heads patched jointly, matching `patching_over_steps.jsonl` in the looped runs). `seed_0` also contains an earlier `patching_over_steps.jsonl`, and `seed_1` contains `patching_over_steps_allL0_IH_pos4.jsonl` for the elimination-mechanism seed.
- **Minor log schema differences:** Older `log.jsonl` files (such as `Non_looped_baseline`) omit the `"seed"` field (inferable from the directory name). `patch_training.py` writes the sequence count under `"sequence"` (singular), whereas `train.py` and `probe_pt_copy.py` use `"sequences"` (plural).

## Citation

```bibtex
@misc{chirag2026looping,
  title  = {Looping and Large Additive Signals Delay the Onset of Induction Heads in Attention-Only Transformers},
  author = {R Sai Chirag},
  year   = {2026},
  eprint = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

## License

MIT. See [LICENSE](LICENSE).
