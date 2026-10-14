import torch
import numpy as np

def class_split(n_total_classes, n_train=50, n_test=100, seed=0):
    perm=np.random.default_rng(seed).permutation(n_total_classes)
    return perm[:n_train], perm[n_train:n_train+n_test]

def label_pair_split(n_labels, frac_train=0.8, seed=0):
    """All unordered label pairs, split 80/20. Every label is seen in training,
    but not every PAIR is. Held-out pairs test the COPY operation."""
    pairs = np.array([(i, j) for i in range(n_labels) for j in range(i + 1, n_labels)])
    perm = np.random.default_rng(seed).permutation(len(pairs))
    n_train = int(round(frac_train * len(pairs)))
    return pairs[perm[:n_train]], pairs[perm[n_train:]]

class FSLSampler:
    """Generates batches on the fly. Everything is already a tensor in memory,
    so there is no DataLoader and no disk access during training."""
 
    def __init__(self, features, class_ids, label_pairs, device, exemplar_idx=0, seed=0):
        # features: (n_classes, n_exemplars, 512) from prepare_data.py.
        # E=1 in the paper's default setting, so we keep one exemplar per class.
        self.feat = features[:, exemplar_idx].to(device)   # (n_classes, 512)
        self.class_ids = np.asarray(class_ids)
        self.label_pairs = np.asarray(label_pairs)
        self.device = device
        self.rng = np.random.default_rng(seed)
 
    def batch(self, B):

        rng = self.rng
 
        # Two DIFFERENT classes per sequence. Sorting random keys per row is a
        # fast vectorised way to draw without replacement.
        order = rng.random((B, len(self.class_ids))).argsort(axis=1)[:, :2]
        cls = torch.as_tensor(self.class_ids[order])                    # (B, 2)
 
        # One allowed label pair per sequence, with the two labels in random order
        # so neither label is tied to a position.
        pair = self.label_pairs[rng.integers(len(self.label_pairs), size=B)]
        flip = rng.integers(2, size=B).astype(bool)
        lab = np.where(flip[:, None], pair[:, ::-1], pair)              # (B, 2)
 
        q = rng.integers(2, size=B)                                     # which slot is queried
 
        ctx = self.feat[cls]                                            # (B, 2, 512)
        qry = self.feat[cls[np.arange(B), q]]                           # (B, 512)
        exemplars = torch.cat([ctx, qry[:, None]], dim=1)               # (B, 3, 512)
 
        labels = torch.as_tensor(lab, dtype=torch.long, device=self.device)
        q_t = torch.as_tensor(q, dtype=torch.long, device=self.device)
        target = labels[torch.arange(B, device=self.device), q_t]       # (B,)
 
        return exemplars, labels, target, q_t

    def paired_batch(self, B):
        """Clean batch plus its corrupted pair for path patching.
        The corrupted sequence replaces both context exemplars with two new classes.
        The labels, the query exemplar, and q stay the same."""
        if len(self.class_ids) < 4:
            raise ValueError("paired_batch needs at least 4 classes")
        rng = self.rng

        # Four DIFFERENT classes per sequence:
        # columns 0, 1 are the clean context (A, B), columns 2, 3 are the corrupted context (D, E).
        order = rng.random((B, len(self.class_ids))).argsort(axis=1)[:, :4]
        cls = torch.as_tensor(self.class_ids[order])                    # (B, 4)

        # Same label logic as batch().
        pair = self.label_pairs[rng.integers(len(self.label_pairs), size=B)]
        flip = rng.integers(2, size=B).astype(bool)
        lab = np.where(flip[:, None], pair[:, ::-1], pair)              # (B, 2)

        q = rng.integers(2, size=B)                                     # which clean slot is queried

        qry = self.feat[cls[np.arange(B), q]]                           # (B, 512), class A or B
        clean_ex = torch.cat([self.feat[cls[:, :2]], qry[:, None]], dim=1)   # (B, 3, 512)
        corr_ex = torch.cat([self.feat[cls[:, 2:]], qry[:, None]], dim=1)    # (B, 3, 512)

        labels = torch.as_tensor(lab, dtype=torch.long, device=self.device)
        q_t = torch.as_tensor(q, dtype=torch.long, device=self.device)
        target = labels[torch.arange(B, device=self.device), q_t]       # (B,)

        return clean_ex, corr_ex, labels, target, q_t
 
 
def dataset_size(n_classes, n_labels, frac_train=0.8, n_exemplars=1):
    c2 = n_classes * (n_classes - 1) // 2
    l2 = n_labels * (n_labels - 1) // 2
    return int(c2 * frac_train * l2 * n_exemplars ** 3 * 8)
 
 
if __name__ == "__main__":
    print("unique training sequences (C=50, L=5, E=1):", dataset_size(50, 5))
    tr_p, te_p = label_pair_split(5)
    print("train label pairs:", tr_p.tolist())
    print("held-out pairs:   ", te_p.tolist())