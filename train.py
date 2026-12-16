import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
import time
from dataclasses import asdict
from data import FSLSampler, class_split, label_pair_split
from model import AOT, Config
from tqdm import tqdm
import json

FEATURES="omniglot_features.pt"
SEQUENCES=1_000_000
BATCH=32
LR=1e-5       
N_TRAIN_CLASSES = 50       
N_TEST_CLASSES  = 100      
SPLIT_SEED=0
N_EVALS = 200

COMPILE   = True           
FULLGRAPH = True 


def induction_strength(pattern, q):
    p=pattern[:,:,-1,:]

    H = p.shape[1]
    idx_ok = (1 + 2 * q).view(-1, 1, 1).expand(-1, H, 1)
    idx_no = (3 - 2 * q).view(-1, 1, 1).expand(-1, H, 1)
    return (p.gather(2, idx_ok) - p.gather(2, idx_no)).squeeze(2).mean(0)

def label_pt_score(pattern):
    pos1 = pattern[:, :, 1, 0].mean(0)
    pos3 = pattern[:, :, 3, 2].mean(0)
    return pos1, pos3


@torch.no_grad()
def evaluate(model, sampler, cfg, n_batches=8):
    model.eval()
    loss_sum = acc_sum = 0
    ind = pt1 = pt3 = None

    for _ in range(n_batches):
        ex, lb, tgt, q = sampler.batch(BATCH)
        logits, cache = model.run_with_cache(ex, lb)

        last = logits[:, -1]

        loss_sum += F.cross_entropy(last, tgt).item()
        acc_sum += (last.argmax(-1) == tgt).float().mean().item()

        i = induction_strength(cache[f"hook_pattern.{cfg.n_layers - 1}"], q)
        a, b = label_pt_score(cache["hook_pattern.0"])

        ind = i if ind is None else ind + i
        pt1 = a if pt1 is None else pt1 + a
        pt3 = b if pt3 is None else pt3 + b

    model.train()
    return {
        "loss": loss_sum / n_batches,
        "acc": acc_sum / n_batches,
        "induction": (ind / n_batches).tolist(),
        "pt_pos1": (pt1 / n_batches).tolist(),
        "pt_pos3": (pt3 / n_batches).tolist(),
    }


def save_checkpoint(model, cfg, step, path):
    torch.save({"step": step, "cfg": asdict(cfg), "model": model.state_dict()}, path)


def main(cfg, seed, ckpt_dir, compile_model=COMPILE, overwrite=False):
    torch._dynamo.reset()
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
 
    features = torch.load(FEATURES, weights_only=True)                            # (n_classes, n_exemplars, 512)
    train_cls, test_cls = class_split(len(features), N_TRAIN_CLASSES, N_TEST_CLASSES, SPLIT_SEED)
    train_pairs, test_pairs = label_pair_split(cfg.d_vocab, 0.8, SPLIT_SEED)
 
    mk = lambda cls, pairs, s: FSLSampler(features, cls, pairs, device, seed=s)
    train_s     = mk(train_cls, train_pairs, seed)
    test_exempl = mk(test_cls,  train_pairs, SPLIT_SEED + 1)
    test_relbl  = mk(train_cls, test_pairs,  SPLIT_SEED + 2)
 
    model = AOT(cfg).to(device)
 
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.999),
                           fused=(device == "cuda"))
 
    def loss_fn(ex, lb, tgt):
        logits = model(ex, lb)
        return F.cross_entropy(logits[:, -1], tgt)   
 
    use_compile = compile_model and device == "cuda"       
    if use_compile:
        train_step = torch.compile(loss_fn, mode="reduce-overhead",
                                   dynamic=False, fullgraph=FULLGRAPH)
    else:
        train_step = loss_fn
 
    n_steps = SEQUENCES // BATCH
    eval_steps = {round(n_steps ** (i / (N_EVALS - 1))) for i in range(N_EVALS)}
    ckpt_dir.mkdir(exist_ok=True, parents=True)
    log_path = ckpt_dir / "log.jsonl"
    if log_path.exists() and not overwrite:
        raise FileExistsError(f"{log_path} already exists; pass --overwrite to replace it")
    log_path.unlink(missing_ok=True)
 
    print(f"device={device}  steps={n_steps}  tie_weights={cfg.tie_weights}  step_signal={cfg.step_signal}  input_injection={cfg.input_injection}"
          f" compile={use_compile}  params={sum(p.numel() for p in model.parameters()):,}")
    if use_compile:
        print("compiling... first few steps are slow while the graph is traced and captured")
 
    t0 = time.time()
    t_window, steps_in_window = time.time(), 0
 
    save_checkpoint(model, cfg, 0, ckpt_dir / "step_000000.pt")
    pbar = tqdm(range(1, n_steps + 1), desc="train", dynamic_ncols=True)
 
    for step in pbar:
        if use_compile:
            torch.compiler.cudagraph_mark_step_begin()
 
        ex, lb, tgt, _ = train_s.batch(BATCH)
        loss = train_step(ex, lb, tgt)
 
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        steps_in_window += 1
 
        if step in eval_steps:
            train_loss = loss.item()
            ms_per_step = 1000 * (time.time() - t_window) / steps_in_window
 
            rec = {
                "seed": seed,
                "step": step,
                "sequences": step * BATCH,
                "train_loss": train_loss,
                "ms_per_step": round(ms_per_step, 3),
                "train": evaluate(model, train_s, cfg),
                "test_exemplars": evaluate(model, test_exempl, cfg),
                "test_relabel": evaluate(model, test_relbl, cfg),
                "minutes": round((time.time() - t0) / 60, 2),
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
 
            ind = " ".join(f"{v:+.2f}" for v in rec["train"]["induction"])

            tqdm.write(f"step {step:6d} | loss {rec['train']['loss']:.4f} "
                       f"| acc {rec['train']['acc']:.3f} "
                       f"| ex {rec['test_exemplars']['acc']:.3f} "
                       f"| rl {rec['test_relabel']['acc']:.3f} "
                       f"| induction {ind} "
                       f"| {ms_per_step:.2f} ms/step")
 

            pbar.set_postfix(loss=f"{rec['train']['loss']:.3f}",
                             acc=f"{rec['train']['acc']:.2f}", refresh=False)
 

            t_window, steps_in_window = time.time(), 0
 
            save_checkpoint(model, cfg, step, ckpt_dir / f"step_{step:06d}.pt")
 
    save_checkpoint(model, cfg, n_steps, ckpt_dir / "final.pt")
    print(f"done in {(time.time() - t0) / 60:.1f} min")
 
 
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--d-head", type=int, default=32)
    p.add_argument("--tie-weights", action="store_true")
    p.add_argument("--step-signal", action="store_true")
    p.add_argument("--step-mode", default="full")
    p.add_argument("--norm-r", type=float, default=5.334)
    p.add_argument("--input-injection", action="store_true")
    p.add_argument("--inject-mode", default="full")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    for seed in args.seeds:
        cfg = Config(
            n_layers=args.n_layers,
            d_head=args.d_head,
            tie_weights=args.tie_weights,
            step_signal=args.step_signal,
            step_mode=args.step_mode,
            norm_r=args.norm_r,
            input_injection=args.input_injection,
            inject_mode=args.inject_mode,
            dir_seed=1000 + seed,
        )
        ckpt_dir = args.out_dir / args.run / f"seed_{seed}"
        main(cfg, seed, ckpt_dir, compile_model=not args.no_compile, overwrite=args.overwrite)