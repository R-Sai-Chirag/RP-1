import torch
import torch.nn.functional as F
from data import FSLSampler, label_pair_split, class_split
from model import AOT, Config
import json
from pathlib import Path

FEATURES = "omniglot_features.pt"
SEEDS = [0, 1, 2, 3, 4]          # one training run per seed, in checkpoints/seed_{s}
SPLIT_SEED = 0                # must match SPLIT_SEED in train.py
N_HEADS = 4
D_HEAD = 32
EXB, LABB = 2, 3
LAMBDA = 100.0
N_TRAIN_CLASSES, N_TEST_CLASSES = 50, 100
N_FIT, N_TEST = 4096, 4096
BATCH = 32
RUN = "looped_step"  

def load_model(checkpoint, device):
    ckpt=torch.load(checkpoint, map_location=device)
    model=AOT(Config(**ckpt["cfg"])).to(device=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["step"]

def fit_probe(X, y, lam):
    x_mean, x_std, y_mean=X.mean(0), X.std(0)+1e-6, y.mean(0)
    Xs=(X-x_mean)/x_std
    A = Xs.T @ Xs + lam * torch.eye(X.shape[1], device=X.device)
    W = torch.linalg.solve(A, Xs.T @ (y - y_mean))            # (d, 512)
    return {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "W": W}

def retrieval_accuracy(probe, X, ex):
    pred=((X-probe["x_mean"])/probe["x_std"]) @ probe["W"]
    f_true=ex[:, 1]-probe["y_mean"]
    f_false=ex[:, 0]-probe["y_mean"]
    correct=F.cosine_similarity(pred, f_true)>F.cosine_similarity(pred,f_false)
    return correct.float().mean().item()

@torch.no_grad()
def get_activations(model, exemplars, labels):
    _, cache=model.run_with_cache(exemplars, labels)
    resid0=cache["hook_resid.0"]
    pattern=cache["hook_pattern.0"]
    B,T,D =resid0.shape
    resid1=cache["hook_resid.1"]
    
    sites={"resid1_ln": model.layers[-1].ln(resid1)[:, LABB]}
    v=model.layers[0].W_V(model.layers[0].ln(resid0)).view(B, T, N_HEADS, D_HEAD)

    total = resid0[:, LABB].clone()       # to check the rebuild: skip connection + all 4 heads
    if model.cfg.step_signal:              # iteration 2 adds step_signal[1] on top of resid0 (which already holds step_signal[0])
        total += model.step_signal[1]
        
    for h in range(N_HEADS):
        W_O_h = model.layers[0].W_O.weight[:, h * D_HEAD:(h + 1) * D_HEAD]   # (128, 32)  head h's slice of W_O
        v_h = v[:, :, h]                                            # (B, 5, 32) head h's values
        attn_h = pattern[:, h, LABB]                                # (B, 5)     head h's attention from labB

        z_h = (attn_h[:, :, None] * v_h).sum(dim=1)   # (B, 32)  attention-weighted sum of values
        out_h = z_h @ W_O_h.T                         # (B, 128) what head h wrote at labB
        total += out_h

        sites[f"L0H{h}_out"] = out_h
        sites[f"L0H{h}_ideal"] = v_h[:, EXB] @ W_O_h.T

    assert torch.allclose(total, resid1[:, LABB], atol=1e-4), "head outputs were rebuilt wrongly"
    return sites  

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    features = torch.load(FEATURES)
    train_cls, test_cls = class_split(len(features), N_TRAIN_CLASSES, N_TEST_CLASSES, SPLIT_SEED)
    train_pairs, _ = label_pair_split(Config().d_vocab, 0.8, SPLIT_SEED)
 
    # Drawn once, reused at every checkpoint, so changes across the curve come from the weights only.
    fit_ex, fit_lb, _, _ = FSLSampler(features, train_cls, train_pairs, device, seed=100).batch(N_FIT)
    iid_ex, iid_lb, _, _ = FSLSampler(features, train_cls, train_pairs, device, seed=101).batch(N_TEST)
    held_ex, held_lb, _, _ = FSLSampler(features, test_cls, train_pairs, device, seed=102).batch(N_TEST)
 
    for seed in SEEDS:
        ckpt_dir = Path("checkpoints") / RUN / f"seed_{seed}"
        paths = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        results = []

        for path in paths:
            model, step = load_model(path, device)
            X_fit = get_activations(model, fit_ex, fit_lb)
            X_iid = get_activations(model, iid_ex, iid_lb)
            X_held = get_activations(model, held_ex, held_lb)

            rec = {"seed": seed, "step": step, "sequences": step * BATCH}
            for site in X_fit:
                probe = fit_probe(X_fit[site], fit_ex[:, 1], LAMBDA)
                rec[site] = {
                    "train_classes": retrieval_accuracy(probe, X_iid[site], iid_ex),
                    "held_out": retrieval_accuracy(probe, X_held[site], held_ex),
                }
            results.append(rec)
            summary = "  ".join(f"H{h} {rec[f'L0H{h}_out']['held_out']:.2f}" for h in range(N_HEADS))
            print(f"seed {seed} | step {step:6d} | held-out out-probe  {summary}")

        with open(ckpt_dir / "probe_results.json", "w") as f:
            json.dump(results, f)
 
 
if __name__ == "__main__":
    main()