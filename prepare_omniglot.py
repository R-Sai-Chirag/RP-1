import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

OUT_PATH = "omniglot_features.pt"
BATCH = 128
NUM_WORKERS = 4 

def to_resnet_input(x, mean=None, std=None):
    if mean is None:
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    if std is None:
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    x = x.expand(-1, 3, -1, -1)
    return (x - mean) / std

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    tf=transforms.ToTensor()

    ds = datasets.Omniglot(root="./data", background=True, download=True, transform=tf)

    loader = DataLoader(
        ds, batch_size=BATCH, shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )
 
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    net.eval().to(device)
 
    feats, labels = [], []
    with torch.inference_mode():
        for i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            x = to_resnet_input(x, mean, std)
 
            with torch.autocast(device, dtype=torch.float16, enabled=(device == "cuda")):
                out = net(x)
 
            feats.append(out.float().cpu())
            labels.append(y)
            print(f"\rbatch {i + 1}/{len(loader)}", end="")
    print()
 
    feats = torch.cat(feats)                     # (n_images, 512)
    labels = torch.cat(labels)                   # (n_images,)
 
    n_classes = int(labels.max()) + 1
    counts = torch.bincount(labels)
    assert counts.min() == counts.max(), "classes have unequal exemplar counts"
 
    by_class = torch.stack([feats[labels == c] for c in range(n_classes)])
 
    torch.save(by_class, OUT_PATH)
    print(f"saved {tuple(by_class.shape)} to {OUT_PATH}  "
          f"({by_class.numel() * 4 / 1e6:.1f} MB)")
 
 
if __name__ == "__main__":
    main()