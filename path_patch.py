import torch
from model import AOT, Config
from data import FSLSampler, label_pair_split, class_split


FEATURES = "omniglot_features.pt"
N_TRAIN_CLASSES = 50
N_TEST_CLASSES = 100
SEED = 0
PATCH_SEED = 123
N_SEQ = 1024

def noising_metric(ld_patched, ld_clean, ld_corr):
    """0 means no effect. -1 means the patched run equals the corrupted run."""
    return (ld_patched - ld_clean) / (ld_clean - ld_corr)

def logit_diff_per_seq(logits, labels, q):
    """logit(correct label) - logit(other context label) at the last position, one value per sequence."""
    last = logits[:, -1]                                  # (B, d_vocab)
    rows = torch.arange(len(q), device=logits.device)
    correct = last[rows, labels[rows, q]]                 # (B,)
    wrong = last[rows, labels[rows, 1 - q]]               # (B,)
    return correct - wrong                                # (B,)


def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    cfg = Config(**ckpt["cfg"])
    model = AOT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@torch.no_grad()
def baseline(model, sampler, name):
    clean_ex, corr_ex, labels, target, q_t = sampler.paired_batch(N_SEQ)

    # The clean and corrupted passes also cache the activations that every path patch needs.
    clean_logits, clean_cache = model.run_with_cache(clean_ex, labels, names_filter=["hook_resid.1", "hook_z.0"])
    corr_logits, corr_cache = model.run_with_cache(corr_ex, labels, names_filter=["hook_z.0", "hook_z.1"])

    ld_clean_seq = logit_diff_per_seq(clean_logits, labels, q_t)   # (N_SEQ,)
    ld_corr_seq = logit_diff_per_seq(corr_logits, labels, q_t)     # (N_SEQ,)

    ld_clean = ld_clean_seq.mean().item()
    ld_corr = ld_corr_seq.mean().item()

    # 2-way accuracy: the correct label beats the other context label.
    acc_clean = (ld_clean_seq > 0).float().mean().item()
    acc_corr = (ld_corr_seq > 0).float().mean().item()

    #print(f"--- {name} ---")
    #print(f"LD clean     {ld_clean:+.3f}   2-way acc {acc_clean:.3f}")
    #print(f"LD corrupted {ld_corr:+.3f}   2-way acc {acc_corr:.3f}")

    return {"clean_ex": clean_ex, "labels": labels, "q": q_t,
            "ld_clean": ld_clean, "ld_corr": ld_corr,
            "resid1": clean_cache["hook_resid.1"],    # (N_SEQ, T, d_model), clean input to layer 1
            "clean_z": clean_cache["hook_z.0"],       # (N_SEQ, H, T, d_head)
            "corr_z": corr_cache["hook_z.0"],
            "corr_z1":corr_cache["hook_z.1"],
            "corr_ex": corr_ex,
            "gap_se": (ld_clean_seq - ld_corr_seq).std().item() / len(ld_clean_seq) ** 0.5,
            "acc_clean": acc_clean, "acc_corr": acc_corr}         # (N_SEQ, H, T, d_head)


def head_out(model, z, head):
    """Output of one layer-0 head in the residual stream: (B, H, T, d_head) -> (B, T, d_model)."""
    d = model.cfg.d_head
    W_O_h = model.layers[0].W_O.weight[:, head * d:(head + 1) * d]   # (d_model, d_head)
    return z[:, head] @ W_O_h.T


@torch.no_grad()
def path_patch(model, base, corr_z, senders, receivers, kinds, positions=None):
    """Mean LD of the clean run when the path (layer-0 heads `senders`) -> (`kind` input of
    layer-1 head `receiver`) carries its corrupted value. kind is "q", "k" or "v"."""
    fwd_hooks=[]
    layer1 = model.layers[1]
    B, T, _ = base["resid1"].shape


    for kind in kinds:
        pos=list(positions) if positions is not None else ([4] if kind =="q" else [1,3])
        
        
        # 1. Clean input to layer 1, with each sender's output swapped for its corrupted output.
        x = base["resid1"].clone()
        for s in senders:
            x[:, pos] += head_out(model, corr_z, s)[:, pos] - head_out(model, base["clean_z"], s)[:, pos]

        # 2. The q, k or v vectors that layer 1 computes from this input.
        W = getattr(layer1, "W_" + kind.upper())
        new = W(layer1.ln(x)).view(B, T, model.cfg.n_heads, model.cfg.d_head).transpose(1, 2)  # (B, H, T, d_head)
        if kind != "v":
            new = layer1.rope(new)

        fwd_hooks.append((f"hook_{kind}.1", make_patch(new, receivers, pos)))

    logits = model.run_with_hooks(base["clean_ex"], base["labels"], fwd_hooks=fwd_hooks)
    return logit_diff_per_seq(logits, base["labels"], base["q"]).mean().item()

def make_patch(new, receivers, pos):
    """Hook function that copies the receiver heads' vectors at `pos` from `new` into the activation."""
    def patch(act, hook):
        for r in receivers:
            act[:, r, pos] = new[:, r, pos]
        return act
    return patch

def path_grid(model, base):
    """Print the metric for every (layer-0 sender, layer-1 receiver) pair: one table each for q, k and v."""
    H = model.cfg.n_heads
    for kind in "qkv":
        print(f"\n{kind.upper()}-path   rows = L0 sender, cols = L1H0..L1H{H - 1}")
        for s in range(H):
            row = [path_patch(model, base, base["corr_z"], [s], [r], kind) for r in range(H)]
            print(f"  L0H{s} " + "".join(f"{noising_metric(ld, base['ld_clean'], base['ld_corr']):+8.3f}" for ld in row))

def joint_k_table(model, base, kinds):
    H = model.cfg.n_heads

    metric = lambda ld: noising_metric(ld, base["ld_clean"], base["ld_corr"])
    print(f"\n{kinds}-path, sender groups   cols = L1H0..L1H{H - 1}, all L1 heads")

    for senders in (range(H),):
        row = [path_patch(model, base, base["corr_z"], senders, [r], kinds) for r in range(H)]
        row.append(path_patch(model, base, base["corr_z"], senders, list(range(H)), kinds))
        print(f"  L0{str(senders):<13}" + "".join(f"{metric(ld):+8.3f}" for ld in row))

@torch.no_grad()
def IH_patching(model, base):
    H=model.cfg.n_heads

    def run(heads):
        def patch(act, hook):
            for h in heads:
                act[:, h, -1] = base["corr_z1"][:, h, -1]
            return act

        logits=model.run_with_hooks(base["clean_ex"], base["labels"], fwd_hooks=[("hook_z.1", patch)])
        ld=logit_diff_per_seq(logits, base["labels"], base["q"])
        acc_corr = (ld > 0).float().mean().item()
        ld=logit_diff_per_seq(logits, base["labels"], base["q"]).mean().item()
        return noising_metric(ld, base["ld_clean"], base["ld_corr"]), acc_corr

    print("\nLayer-1 head z at position 4   cols = L1H0..L1H3, all")

    for h in ([0,1,2,3 , [0,1,2,3]]):
        ld, acc=run([h])
        print(f"Accuracy with head {h} in layer 1 patched is:{acc}")
        #print(f"LD with head {h} in layer 1 patched is:{ld:+8.3f}")

@torch.no_grad()
def IH_clamping(model, ex, labels, q, head):
    sequences=torch.arange(len(q), device=ex.device)

    def clamp(pattern, hook):
        pattern[:, head, 4, :]=0.0
        pattern[sequences, head, 4, 1+2*q]=1.0
        return pattern

    logits=model.run_with_hooks(ex, labels, fwd_hooks=[("hook_pattern.1", clamp)])
    ld=logit_diff_per_seq(logits,labels,q)
    print(f"Clamping head {head} to perfect attention gives ld:{ld.mean().item()} and accuracy:{(ld > 0).float().mean().item()}")
    return ld.mean().item(), (ld > 0).float().mean().item()

@torch.no_grad()
def pos4_content(model, ex, labels, q, layer=1):

    _, cache = model.run_with_cache(ex, labels, names_filter=f"hook_pattern.{layer}")
    p = cache[f"hook_pattern.{layer}"][:, :, 4, :]         
    #rows = torch.arange(len(q), device=p.device)
    print(cache["hook_pattern.1"][:, :, 4, :].mean(0))

    #return {
        #"matching exemplar": p[rows, :, 2 * q].mean(0),          
        #"other exemplar":    p[rows, :, 2 * (1 - q)].mean(0),
        #"matching label":    p[rows, :, 2 * q + 1].mean(0),
        #"other label":       p[rows, :, 3 - 2 * q].mean(0),
        #"query (self)":      p[:, :, 4].mean(0),
    #}


@torch.no_grad()
def mean_ablate_head_by_q(model, base, layer=1, head=2):
    """Accuracy, split by q, when one head's output at pos4 is replaced by its batch mean.
    Inputs: base from baseline(). Output: dict q value -> accuracy (float)."""
    def mean_ablate(act, hook):
        act[:, head, -1] = act[:, head, -1].mean(0)      # (B, d_head) ← (d_head,): the same vector for every sequence
        return act

    logits = model.run_with_hooks(base["clean_ex"], base["labels"],
                                  fwd_hooks=[(f"hook_z.{layer}", mean_ablate)])
    ld = logit_diff_per_seq(logits, base["labels"], base["q"])     # (B,)

    result = {}
    for qv in (0, 1):
        m = base["q"] == qv
        result[qv] = (ld[m] > 0).float().mean().item()
        print(f"L{layer}H{head} mean-ablated, q={qv}: accuracy {result[qv]:.3f}")
    return result

CKPT = "checkpoints/seed_1/final.pt"
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(CKPT, device)

    features = torch.load(FEATURES)                       # (n_classes, n_exemplars, 512)
    train_cls, test_cls = class_split(len(features), N_TRAIN_CLASSES, N_TEST_CLASSES, SEED)
    train_pairs, test_pairs = label_pair_split(model.cfg.d_vocab, 0.8, SEED)

    train_s = FSLSampler(features, train_cls, train_pairs, device, seed=PATCH_SEED)
    heldout_s = FSLSampler(features, test_cls, train_pairs, device, seed=PATCH_SEED + 1)

    for sampler, name in [(train_s, "train classes"), (heldout_s, "held-out classes")]:
        base = baseline(model, sampler, name)

        ld = path_patch(model, base, base["clean_z"], [0, 1, 2, 3], [0, 1, 2, 3], "k", positions=range(5))
        print(f"sanity check {noising_metric(ld, base['ld_clean'], base['ld_corr']):+.2e}")

        #path_grid(model, base, kinds)
        #for kinds in ("q", "k", "qk"):
            #joint_k_table(model,base, kinds)

        #ld=path_patch(model, base, base["corr_z"], [0,1,2,3], [0,1,2,3], "qkv", positions=range(5))
        #print(f"\nall L0 -> all inputs of all L1 heads, all positions {noising_metric(ld, base['ld_clean'], base['ld_corr']):+.3f}")
        #IH_patching(model, base)
        #IH_clamping(model, base["corr_ex"], base["labels"], base["q"],head=1)
        #for qv in (0, 1):
            #m = base["q"] == qv
            #print(f"q={qv}", pos4_content(model, base["clean_ex"][m], base["labels"][m], base["q"][m], layer=1))
        
        #mean_ablate_head_by_q(model, base, layer=1, head=2)
        print(pos4_content(model, base["clean_ex"], base["labels"], base["q"]))

if __name__=="__main__":
    main()