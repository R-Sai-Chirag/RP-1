import argparse
import torch
import json
from model import AOT, Config
from pathlib import Path
from data import FSLSampler, label_pair_split, class_split
from path_patch import path_patch, baseline, logit_diff_per_seq, noising_metric


FEATURES = "omniglot_features.pt"
PATCH_SEED = 123
N_TRAIN_CLASSES, N_TEST_CLASSES = 50, 100
BATCH=32
SPLIT_SEED=0
SEEDS = [0, 1, 2, 3, 4]
ALL_L0 = [0, 1, 2, 3]  

def load_model(checkpoint, device):
    ckpt=torch.load(checkpoint, map_location=device, weights_only=True)
    model=AOT(Config(**ckpt["cfg"])).to(device=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["step"]


@torch.no_grad()
def pos4_content(model, ex, labels, q, heads):
    """Attention from position 4 to the two context exemplars, summed, for each PT head."""
    _, cache = model.run_with_cache(ex, labels, names_filter="hook_pattern.1")
    p = cache["hook_pattern.1"][:, :, 4, :]                  # (B, H, T)
    rows = torch.arange(len(q), device=p.device)
    match = p[rows, :, 2 * q].mean(0)                         # (H,)
    other = p[rows, :, 2 * (1 - q)].mean(0)                   # (H,)
    return {"pos4_ex_mix": [(match + other)[h].item() for h in heads]}

@torch.no_grad()
def l1_head_patch(model, base, head):
    def patch(act, hook):
        act[:,head, -1]=base["corr_z1"][:, head, -1]
        return act

    logits=model.run_with_hooks(base["clean_ex"], base["labels"], fwd_hooks=[("hook_z.1", patch)])
    return logit_diff_per_seq(logits, base["labels"], base["q"]).mean().item()

def measure(model, base, pt_heads):
    H = model.cfg.n_heads
    all_l1 = list(range(H))
    row = {k: base[k] for k in ("ld_clean", "ld_corr", "acc_clean", "acc_corr")}
    row.update(pos4_content(model, base["clean_ex"], base["labels"], base["q"], pt_heads))
    row["ld_q_path"] = path_patch(model, base, base["corr_z"], pt_heads, all_l1, "q")
    row["ld_k_path"] = path_patch(model, base, base["corr_z"], pt_heads, all_l1, "k")
    row["ld_qk_path"] = path_patch(model, base, base["corr_z"], pt_heads, all_l1, "qk")
    row["ld_l1_head_patched"] = [l1_head_patch(model, base, h) for h in range(H)]

    row["gap_se"] = base["gap_se"]
    gap = row["ld_clean"] - row["ld_corr"]
    metric = lambda ld: noising_metric(ld, row["ld_clean"], row["ld_corr"]) if gap > 10 * base["gap_se"] else None
    for name in ("q_path", "k_path", "qk_path"):
        row[f"metric_{name}"] = metric(row[f"ld_{name}"])
    row["metric_l1_head_patched"] = [metric(ld) for ld in row["ld_l1_head_patched"]]
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="looped_inject")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    args = p.parse_args()

    device="cuda" if torch.cuda.is_available() else "cpu"
    features = torch.load(FEATURES, weights_only=True)
    _, test_cls = class_split(len(features), N_TRAIN_CLASSES, N_TEST_CLASSES, SPLIT_SEED)
    train_pairs, _ = label_pair_split(Config().d_vocab, 0.8, SPLIT_SEED)

    for seed in args.seeds:
        ckpt_dir = args.ckpt_dir / args.run / f"seed_{seed}"
        paths = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        if not paths:
            raise FileNotFoundError(f"no step_*.pt checkpoints found in {ckpt_dir}")


        with open(ckpt_dir / "patching_over_steps.jsonl", "w") as f:
            for path in paths:
                model, step=load_model(path, device=device)
                sampler=FSLSampler(features, test_cls, train_pairs, device, seed=PATCH_SEED + 1)
                base=baseline(model, sampler, "held-out")
                rec={"seed":seed, "step": step, "sequence": step*BATCH, **measure(model, base, ALL_L0)}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"seed {seed} | step {step:6d} | Q-path {rec['metric_q_path']}  K-path {rec['metric_k_path']}  "
                f"QK-path {rec['metric_qk_path']}  pos4 mix {rec['pos4_ex_mix']}")


if __name__ == "__main__":
    main()