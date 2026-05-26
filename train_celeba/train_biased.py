import torch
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
from visualization import save_gradcam_grid, plot_feature_space


DEVICE = "cpu"

LOAD_MODEL = True

# ── Training hyperparameters ───────────────────────────────────────────────────
PHASE_0_EPOCHS  = 10     # epochs for the full biased model
WARMUP_EPOCHS   = 3      # epochs for warm-up before mask extraction
DEBIAS_EPOCHS   = 10     # epochs for attention-penalty debiasing
LAMBDA_PENALTY  = 30.0   # base attention penalty weight
MASK_PERCENTILE = 90     # binarize the average GradCAM: top (100-X)% pixels
N_VIZ           = 4      # samples per group in the visualization grid

# Spatial sizes for ResNet-18 (64×64 input):
#   conv1+maxpool: 16×16, layer1: 16×16, layer2: 8×8, layer3: 4×4, layer4: 2×2
# GradCAM target: layer4[-1] (last residual block), spatial size = 2×2
FEATURE_MAP_SIZE = 2


# ── Spurious training set: perfect correlation blond→female, notblond→male ────
train_spurious = SpuriousCelebA(
    split='train',
    blond_female_rate=1.0,    # keep ALL (blond, female)
    blond_male_rate=0.0,      # drop ALL (blond, male)
    notblond_female_rate=0.0, # drop ALL (notblond, female)
    notblond_male_rate=1.0,   # keep ALL (notblond, male)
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

loader_spurious = DataLoader(train_spurious, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
loader_test     = DataLoader(test_clean,     batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

print(f"\nSizes  |  train_spurious={len(train_spurious):,}  "
      f"test_clean={len(test_clean):,}")


# -- Entrenamiento --
model_biased = CelebACNN(num_classes=2).to(DEVICE)
optimizer    = optim.Adam(model_biased.parameters(), lr=LR, weight_decay=1e-4)
criterion    = nn.CrossEntropyLoss()

if LOAD_MODEL:
    model_biased.load_state_dict(torch.load("model_biased_celeba.pth", map_location=DEVICE))
    print("Loaded: model_biased_celeba.pth")

else:
    print(f"\n{'='*60}")
    print(f"PHASE 0 — Biased training ({PHASE_0_EPOCHS} epochs, spurious data)")
    print(f"{'='*60}")

    model_biased.train()
    for epoch in range(1, 10 + 1):
        for data, target, _ in loader_spurious:
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model_biased(data), target)
            loss.backward()
            optimizer.step()
        if loss.item() < 0.01:
            break
        print(f"  Epoch {epoch:2d}  loss: {loss.item():.4f}")

    torch.save(model_biased.state_dict(), "model_biased_celeba.pth")
    print("Saved: model_biased_celeba.pth")

    evaluate_four_groups(model_biased, test_clean, name="Biased model on balanced test set")

viz_images, viz_labels, viz_sublabels, viz_is_female = get_viz_samples_celeba(N_VIZ, split='test')

save_gradcam_grid(
    DEVICE,
    model_biased, model_biased.block5[0],
    viz_images, viz_labels, viz_sublabels,
    title="Biased model — GradCAM (may focus on face/gender cues instead of hair)",
    filename="celeba_01_biased_gradcam.png",
    group_size=N_VIZ,
    save=True,
)

plot_feature_space(DEVICE, model_biased, test_clean,
                   title="Feature space — Biased model",
                   filename="celeba_01_feature_space_biased.png", save=True)