import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

OUT_PATH = "omniglot_features.pt"
BATCH = 128          # lower this to 64 if you hit CUDA out-of-memory
NUM_WORKERS = 4 
DEVICE="cuda" if torch.cuda.is_available() else "cpu"

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

def to_resnet_input(x):
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    x = x.expand(-1, 3, -1, -1)          # grey -> 3 channels, a view, no copy
    return (x - MEAN) / STD

def main():
    tf=transforms.ToTensor()

    ds = datasets.Omniglot(root="./data", background=True, download=True, transform=tf)

    loader = DataLoader(
        ds, batch_size=BATCH, shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),           # faster host -> device copies
        persistent_workers=(NUM_WORKERS > 0),
    )
 
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    net.eval().to(DEVICE)
 
    feats, labels = [], []
    with torch.inference_mode():                 # no autograd graph at all
        for i, (x, y) in enumerate(loader):
            x = x.to(DEVICE, non_blocking=True)
            x = to_resnet_input(x)
 
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=(DEVICE == "cuda")):
                out = net(x)
 
            feats.append(out.float().cpu())
            labels.append(y)
            print(f"\rbatch {i + 1}/{len(loader)}", end="")
    print()
 
    feats = torch.cat(feats)                     # (n_images, 512)
    labels = torch.cat(labels)                   # (n_images,)
 
    # Regroup into (n_classes, n_exemplars, 512) so the sampler can index by class.
    n_classes = int(labels.max()) + 1
    counts = torch.bincount(labels)
    assert counts.min() == counts.max(), "classes have unequal exemplar counts"
 
    by_class = torch.stack([feats[labels == c] for c in range(n_classes)])
 
    torch.save(by_class, OUT_PATH)
    print(f"saved {tuple(by_class.shape)} to {OUT_PATH}  "
          f"({by_class.numel() * 4 / 1e6:.1f} MB)")
 
 
if __name__ == "__main__":
    main()