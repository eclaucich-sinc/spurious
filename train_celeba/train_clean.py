import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
# torch.backends.cudnn.deterministic = True
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from config_celeba import (
    BATCH_SIZE, LR, CELEBA_ROOT, IMG_SIZE,
    BLOND_HAIR_IDX, MALE_IDX, MAX_PER_GROUP,
)
from dataset_celeba import SpuriousCelebA, get_viz_samples_celeba
from cnn_celeba import CelebACNN
from trainer_celeba import evaluate_four_groups, evaluate_binary
from visualization import save_gradcam_grid, plot_feature_space_celeba


DEVICE = "cuda"

LOAD_MODEL = False

# ── Training hyperparameters ───────────────────────────────────────────────────
PHASE_0_EPOCHS  = 50     # epochs for the full biased model
N_VIZ           = 4      # samples per group in the visualization grid

# Spatial sizes for ResNet-18 (64×64 input):
#   conv1+maxpool: 16×16, layer1: 16×16, layer2: 8×8, layer3: 4×4, layer4: 2×2
# GradCAM target: layer4[-1] (last residual block), spatial size = 2×2
FEATURE_MAP_SIZE = 2


# ── Clean training set: balanced distribution across all groups ───────────────
train_clean = SpuriousCelebA(
    split='train',
    blond_female_rate=.5,    # keep ALL (blond, female)
    blond_male_rate=0.5,      # drop ALL (blond, male)
    notblond_female_rate=.5, # drop ALL (notblond, female)
    notblond_male_rate=.5,   # keep ALL (notblond, male)
    max_per_group=MAX_PER_GROUP,
    balance=True,            # no need to balance: only two groups are kept
)

# ── Balanced test set: all four groups present in equal proportion ─────────────
test_clean = SpuriousCelebA(
    split='test',
    blond_female_rate=1.0,
    blond_male_rate=1.0,
    notblond_female_rate=1.0,
    notblond_male_rate=1.0,
    max_per_group=MAX_PER_GROUP,
    balance=True,             # truncate all groups to the smallest one
)


loader_clean = DataLoader(train_clean, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
loader_test     = DataLoader(test_clean,     batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

print(f"\nSizes  |  train_clean={len(train_clean):,}  "
      f"test_clean={len(test_clean):,}")


# -- Entrenamiento --
model_clean = CelebACNN(num_classes=2).to(DEVICE)
optimizer    = optim.Adam(model_clean.parameters(), lr=LR, weight_decay=1e-4)
criterion    = nn.CrossEntropyLoss()

if LOAD_MODEL:
    model_clean.load_state_dict(torch.load("model_clean_celeba.pth", map_location=DEVICE))
    print("Loaded: model_clean_celeba.pth")
else:

    print(f"\n{'='*60}")
    print(f"PHASE 0 — Clean training ({PHASE_0_EPOCHS} epochs, clean data)")
    print(f"{'='*60}")

    model_clean.train()
    for epoch in range(1, PHASE_0_EPOCHS + 1):
        for data, target, _ in loader_clean:
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            output = model_clean(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
        if loss.item() < 0.01:
            break
        print(f"  Epoch {epoch:2d}  loss: {loss.item():.4f}")

    torch.save(model_clean.state_dict(), "model_clean_celeba.pth")
    print("Saved: model_clean_celeba.pth")

    evaluate_four_groups(model_clean, test_clean, name="Clean model on balanced test set")

viz_images, viz_labels, viz_sublabels, viz_is_female = get_viz_samples_celeba(N_VIZ, split='test')

save_gradcam_grid(
    DEVICE,
    model_clean, model_clean.block5[0],
    viz_images, viz_labels, viz_sublabels,
    title="Clean model — GradCAM (may focus on face/gender cues instead of hair)",
    filename="celeba_00_clean_gradcam.png",
    group_size=N_VIZ,
    save=True,
)

plot_feature_space_celeba(DEVICE,model_clean, test_clean,
                   title="Feature space — Clean model",
                   filename="celeba_00_feature_space_clean.png", save=True)