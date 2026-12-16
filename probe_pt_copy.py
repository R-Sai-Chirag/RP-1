import argparse
import torch
import torch.nn.functional as F
from data import FSLSampler, label_pair_split, class_split
from model import AOT, Config
import json
from pathlib import Path

FEATURES = "omniglot_features.pt"
SEEDS = [0, 1, 2, 3, 4]
SPLIT_SEED = 0
EXB, LABB = 2, 3
LAMBDA = 100.0
N_TRAIN_CLASSES, N_TEST_CLASSES = 50, 100
N_FIT, N_TEST = 4096, 4096
BATCH = 32
RUN = "looped_inject"  

def load_model(checkpoint, device):
    ckpt=torch.load(checkpoint, map_location=device, weights_only=True)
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

    H=model.cfg.n_heads
    D=model.cfg.d_head
    sites={"resid1_ln": model.layers[-1].ln(resid1)[:, LABB]}
    v=model.layers[0].W_V(model.layers[0].ln(resid0)).view(B, T, H, D)

    total = resid0[:, LABB].clone()
    if model.cfg.input_injection:
      total += resid0[:, LABB]
    if model.cfg.step_signal:
      total += model.step_signal[1]
        
    for h in range(H):
        W_O_h = model.layers[0].W_O.weight[:, h * D:(h + 1) * D]   # (128, 32)
        v_h = v[:, :, h]                                            # (B, 5, 32)
        attn_h = pattern[:, h, LABB]                                # (B, 5)

        z_h = (attn_h[:, :, None] * v_h).sum(dim=1)   # (B, 32)
        out_h = z_h @ W_O_h.T                         # (B, 128)
        total += out_h

        sites[f"L0H{h}_out"] = out_h
        sites[f"L0H{h}_ideal"] = v_h[:, EXB] @ W_O_h.T

    assert torch.allclose(total, resid1[:, LABB], atol=1e-4), "head outputs were rebuilt wrongly"
    return sites  

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=RUN)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    features = torch.load(FEATURES, weights_only=True)
    train_cls, test_cls = class_split(len(features), N_TRAIN_CLASSES, N_TEST_CLASSES, SPLIT_SEED)
    train_pairs, _ = label_pair_split(Config().d_vocab, 0.8, SPLIT_SEED)
 
    fit_ex, fit_lb, _, _ = FSLSampler(features, train_cls, train_pairs, device, seed=100).batch(N_FIT)
    iid_ex, iid_lb, _, _ = FSLSampler(features, train_cls, train_pairs, device, seed=101).batch(N_TEST)
    held_ex, held_lb, _, _ = FSLSampler(features, test_cls, train_pairs, device, seed=102).batch(N_TEST)
 
    for seed in args.seeds:
        ckpt_dir = args.ckpt_dir / args.run / f"seed_{seed}"
        paths = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        if not paths:
            raise FileNotFoundError(f"no step_*.pt checkpoints found in {ckpt_dir}")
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
            summary = "  ".join(f"H{h} {rec[f'L0H{h}_out']['held_out']:.2f}" for h in range(model.cfg.n_heads))
            print(f"seed {seed} | step {step:6d} | held-out out-probe  {summary}")

        with open(ckpt_dir / "probe_results.json", "w") as f:
            json.dump(results, f)
 
 
if __name__ == "__main__":
    main()