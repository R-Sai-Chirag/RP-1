import matplotlib.pyplot as plt
import numpy as np 
import pandas as pd
import json
import torch
from model import AOT, Config
from data import FSLSampler, label_pair_split, class_split

from pathlib import Path

SEED = 4
PHASE = {0: (395_512, 760_646), 1: (430_677, 790_462), 2: (344_733, 729_097), 3: (281_789, 640_551), 4: (229_849, 558_539)}
HEATMAP_STEPS = {0: (12254, 18577, 24094), 1: (13597, 19569, 24094), 2: (11043, 16742, 22873), 3: (8969, 12908, 19569), 4: (7285, 11633, 17636)}

PC_START, PC_END = PHASE[SEED]
CKPT_DIR = Path(f"checkpoints/looped_inject/seed_{SEED}")
OUT_DIR = Path(rf"C:\Users\saich\OneDrive\Desktop\RP-1\Graphs\looped_inject\seed_{SEED}")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEQUENCES=1_000_000

with open(CKPT_DIR / "log.jsonl") as f:
    log=[json.loads(line) for line in f]

train_loss= np.array([line["train"]["loss"] for line in log])   # was line["train_loss"]
test_exemplar_loss= np.array([line["test_exemplars"]["loss"] for line in log])
test_relabel_loss= np.array([line["test_relabel"]["loss"] for line in log])
seq= np.array([line["sequences"] for line in log])

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(seq, train_loss,         "r-", label="Train")
ax.plot(seq, test_exemplar_loss, "b-", label="Held-out classes")
ax.plot(seq, test_relabel_loss,  "g-", label="Held-out label pairs")
ax.axhline(np.log(2), color="gray", linestyle="--", linewidth=1,
           label="Chance between 2 labels (ln 2)")
ax.axvspan(PC_START, PC_END, color="tab:blue", alpha=0.12, zorder=0, label="Phase change")
ax.set_xscale("log")
ax.set_xlabel("Sequences")
ax.set_ylabel("Loss (nats)")
ax.legend()

fig.savefig(OUT_DIR /"loss.png", dpi=200, bbox_inches="tight")
plt.close(fig)


@torch.no_grad()
def PT_Pattern(ckpt_path, sampler, device, layer, n_batches):
    ckpt=torch.load(ckpt_path)
    model = AOT(Config(**ckpt["cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    total = 0
    for _ in range(n_batches):
        ex, lb, _, _ = sampler.batch(32)
        _, cache = model.run_with_cache(ex, lb, names_filter=f"hook_pattern.{layer}")
        total = total + cache[f"hook_pattern.{layer}"].mean(0)    # (B,4,5,5) → (4,5,5)
    return (total / n_batches).cpu()

features = torch.load("omniglot_features.pt")
train_cls, _ = class_split(len(features), 50, 100, 0)
train_pairs, _ = label_pair_split(5, 0.8, 0)

def make_sampler():
    return FSLSampler(features, train_cls, train_pairs, "cuda", seed=123)

before, during, after = HEATMAP_STEPS[SEED]
pre_pt_pattern    = PT_Pattern(CKPT_DIR / f"step_{before:06d}.pt", make_sampler(), "cuda", 0, 8)
during_pt_pattern = PT_Pattern(CKPT_DIR / f"step_{during:06d}.pt", make_sampler(), "cuda", 0, 8)
post_pt_pattern   = PT_Pattern(CKPT_DIR / f"step_{after:06d}.pt", make_sampler(), "cuda", 0, 8)

pt_stack=torch.stack([pre_pt_pattern,during_pt_pattern,post_pt_pattern]).numpy()

names=["before", "during", "after"]
fig, axes=plt.subplots(3, 4, figsize=(12,9), layout="constrained")

for r in range(3):
    for h in range(4):
        ax=axes[r, h]
        im=ax.imshow(pt_stack[r, h], cmap="Reds", vmin=0, vmax=1)

        for i in range(5):
            for j in range(i + 1):
                v = pt_stack[r, h, i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.5 else "black")
                
        ax.set_title(f"L0H{h} {names[r]}")
        ax.set_xticks(range(5), ["exA", "labA", "exB", "labB", "query"])
        ax.set_yticks(range(5), ["exA", "labA", "exB", "labB", "query"])

fig.colorbar(im, ax=ax, label="attention")
fig.savefig(OUT_DIR /"pt_heatmap.png", dpi=200, bbox_inches="tight")
plt.close(fig)

train_ind_scores_0=np.array([line["train"]["induction"][0] for line in log])
train_ind_scores_1=np.array([line["train"]["induction"][1] for line in log])
train_ind_scores_2=np.array([line["train"]["induction"][2] for line in log])
train_ind_scores_3=np.array([line["train"]["induction"][3] for line in log])

fig, ax=plt.subplots(figsize=(7,4))
ax.plot(seq, train_ind_scores_0, "r", label="Iteration 2, H0")
ax.plot(seq, train_ind_scores_1, "b", label="Iteration 2, H1")
ax.plot(seq, train_ind_scores_2, "g", label="Iteration 2, H2")
ax.plot(seq, train_ind_scores_3, "y", label="Iteration 2, H3")
ax.set_title("Induction strenght for different heads")
ax.set_xlabel("Sequences")
ax.axvspan(PC_START, PC_END, color="tab:blue", alpha=0.12, zorder=0, label="Phase change")
ax.set_xscale('log')
ax.set_ylabel("Induction Score")
ax.legend()

fig.savefig(OUT_DIR /"Induction_Strength.png", dpi=200, bbox_inches="tight")
plt.close(fig)


pt_score_0=np.array([line["train"]["pt_pos1"][0] for line in log])
pt_score_1=np.array([line["train"]["pt_pos1"][1] for line in log])
pt_score_2=np.array([line["train"]["pt_pos1"][2] for line in log])
pt_score_3=np.array([line["train"]["pt_pos1"][3] for line in log])

pt_score_0_pos3=np.array([line["train"]["pt_pos3"][0] for line in log])
pt_score_1_pos3=np.array([line["train"]["pt_pos3"][1] for line in log])
pt_score_2_pos3=np.array([line["train"]["pt_pos3"][2] for line in log])
pt_score_3_pos3=np.array([line["train"]["pt_pos3"][3] for line in log])

fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(seq, pt_score_0, "r", label="Iteration 1, H0")
ax1.plot(seq, pt_score_1, "b", label="Iteration 1, H1")
ax1.plot(seq, pt_score_2, "g", label="Iteration 1, H2")
ax1.plot(seq, pt_score_3, "y", label="Iteration 1, H3")
ax1.axhline(0.5, color="grey", linestyle="--", label="Uniform attention")
ax1.set_title("PT score at position 1 (labA → exA)")

ax3.plot(seq, pt_score_0_pos3, "r", label="Iteration 1, H0")
ax3.plot(seq, pt_score_1_pos3, "b", label="Iteration 1, H1")
ax3.plot(seq, pt_score_2_pos3, "g", label="Iteration 1, H2")
ax3.plot(seq, pt_score_3_pos3, "y", label="Iteration 1, H3")
ax3.axhline(0.25, color="grey", linestyle="--", label="Uniform attention")
ax3.set_title("PT score at position 3 (labB → exB)")

for ax in (ax1, ax3):
    ax.axvspan(PC_START, PC_END, color="tab:blue", alpha=0.12, zorder=0, label="Phase change")
    ax.set_xscale("log")
    ax.set_xlabel("Sequences")
    ax.set_ylabel("PT (previous-token) score")
    ax.legend()

fig.savefig(OUT_DIR /"PT_Score.png", dpi=200, bbox_inches="tight")
plt.close(fig)



test_acc=np.array([line["test_exemplars"]["acc"] for line in log])

fig, ax=plt.subplots(figsize=(7,4))
ax.plot(seq, test_acc, "orange")
ax.set_xscale("log")
ax.axvspan(PC_START, PC_END, color="tab:blue", alpha=0.12, zorder=0, label="Phase change")
ax.axhline(0.51+-0.005, color="gray", linestyle="--", linewidth=1,
           label="Two-label plateau")
ax.set_xlabel("Sequences")
ax.set_ylabel("Test Accuracy")
ax.legend()
fig.savefig(OUT_DIR /"test_acc.png", dpi=200, bbox_inches="tight")
plt.close(fig)

results = json.load(open(CKPT_DIR / "probe_results.json"))
seq_prob=[r["sequences"] for r in results]

colors = ["r", "b", "g", "y"]

fig, ax = plt.subplots(figsize=(7, 4))
for h, c in enumerate(colors):
    ax.plot(seq_prob, [r[f"L0H{h}_out"]["held_out"] for r in results], c, label=f"Iteration 1, H{h}")
ax.set_xscale("log"); ax.set_xlabel("Sequences"); ax.set_ylabel("Retrieval accuracy")
ax.set_title("Retrieval accuracy of exB at labB over training")
ax.axvspan(PC_START, PC_END, color="tab:blue", alpha=0.12, zorder=0, label="Phase change")
ax.legend()
fig.savefig(OUT_DIR / "probe_train_acc.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
for h, c in enumerate(colors):
    ax.plot(seq_prob, [r[f"L0H{h}_out"]["held_out"] for r in results], c, label=f"Iteration 1, H{h} attend + copy")
    ax.plot(seq_prob, [r[f"L0H{h}_ideal"]["held_out"] for r in results], c + "--", label=f"Iteration 1, H{h} perfect attention")
ax.set_xscale("log"); ax.set_xlabel("Sequences"); ax.set_ylabel("Retrieval accuracy")
ax.set_title("Copy circuit formation time")
ax.axvspan(PC_START, PC_END, color="tab:blue", alpha=0.12, zorder=0, label="Phase change")
ax.legend(fontsize=7)
fig.savefig(OUT_DIR / "out_ideal_acc.png", dpi=200, bbox_inches="tight")
plt.close(fig)



with open(CKPT_DIR / "patching_over_steps.jsonl") as f:
    patch_logs=[json.loads(line) for line in f]

k_patch_metric=[log["metric_k_path"] for log in patch_logs if log["metric_k_path"] is not None]
q_patch_metric=[log["metric_q_path"] for log in patch_logs if log["metric_q_path"] is not None]
qk_patch_metric=[log["metric_qk_path"] for log in patch_logs if log["metric_qk_path"] is not None]

import json
import matplotlib.pyplot as plt

with open(CKPT_DIR / "patching_over_steps.jsonl") as f:
    logs = [json.loads(line) for line in f]
logs = [log for log in logs if log["sequence"] > 0]        # a log axis cannot show 0
seq = [log["sequence"] for log in logs]

def series(key):
    """Values of one field, with NaN where the metric was not computed (matplotlib leaves a gap)."""
    return [log[key] if log[key] is not None else float("nan") for log in logs]

paths = [("k_path", "g", "K-path"), ("q_path", "b", "Q-path"), ("qk_path", "y", "Q+K")]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

for name, color, label in paths:
    ax1.plot(seq, series(f"metric_{name}"), color, label=label)
ax1.axhline(0, color="gray", lw=0.8)
ax1.set_ylim(-1.05, 0.05)
ax1.set_ylabel("Noising metric")
ax1.set_title("Normalized effect (where gap > 10 SE)")

for name, color, label in paths:
    ax2.plot(seq, [log[f"ld_{name}"] - log["ld_clean"] for log in logs], color, label=label)
ax2.plot(seq, [log["ld_corr"] - log["ld_clean"] for log in logs], "k--", label="Full corruption")
ax2.axhline(0, color="gray", lw=0.8)
ax2.set_ylabel("LD change (logits)")
ax2.set_title("Raw effect: LD patched − LD clean")
ax2.set_xlim(left=5e4)

for ax in (ax1, ax2):
    ax.set_xscale("log")
    ax.set_xlabel("Sequences")
    ax.axvspan(PC_START, PC_END, color="tab:blue", alpha=0.12, zorder=0, label="Phase change")
    ax.legend(fontsize=8)

fig.savefig(OUT_DIR /"patch_noising_metric.png", dpi=200, bbox_inches="tight")
plt.close(fig)

import json
import matplotlib.pyplot as plt

with open(CKPT_DIR / "patching_over_steps.jsonl") as f:
    logs = [json.loads(line) for line in f]
logs = [log for log in logs if log["sequence"] > 0]        # a log axis cannot show 0
seq = [log["sequence"] for log in logs]
nan = float("nan")

colors = ["r", "b", "g", "y"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

for h, color in enumerate(colors):
    metric = [log["metric_l1_head_patched"][h] for log in logs]
    ax1.plot(seq, [m if m is not None else nan for m in metric], color, label=f"Iteration 2, H{h}")
ax1.axhline(0, color="gray", lw=0.8)
ax1.set_ylim(-1.05, 0.05)
ax1.set_ylabel("Noising metric")
ax1.set_title("Layer-1 head output patched (where gap > 10 SE)")

for h, color in enumerate(colors):
    ax2.plot(seq, [log["ld_l1_head_patched"][h] - log["ld_clean"] for log in logs], color, label=f"Iteration 2, H{h}")
ax2.plot(seq, [log["ld_corr"] - log["ld_clean"] for log in logs], "k--", label="Full corruption")
ax2.axhline(0, color="gray", lw=0.8)
ax2.set_xlim(left=5e4)
ax2.set_ylabel("LD change (logits)")
ax2.set_title("Raw effect: LD patched − LD clean")

for ax in (ax1, ax2):
    ax.set_xscale("log")
    ax.set_xlabel("Sequences")
    ax.axvspan(PC_START, PC_END, color="tab:blue", alpha=0.12, zorder=0, label="Phase change")
    ax.legend(fontsize=8)

fig.savefig(OUT_DIR /"l1_head_patching.png", dpi=200, bbox_inches="tight")
plt.close(fig)