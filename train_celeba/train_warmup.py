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


# ── Training hyperparameters ───────────────────────────────────────────────────
WARMUP_EPOCHS   = 3      # epochs for warm-up before mask extraction
N_VIZ           = 4      # samples per group in the visualization grid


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

print(f"\n{'='*60}")
print(f"PHASE 1 — Warm-up training ({WARMUP_EPOCHS} epochs, spurious data)")
print(f"{'='*60}")

model_biased.train()
for epoch in range(1, WARMUP_EPOCHS + 1):
    for data, target, _ in loader_spurious:
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model_biased(data), target)
        loss.backward()
        optimizer.step()
    print(f"  Epoch {epoch:2d}  loss: {loss.item():.4f}")

torch.save(model_biased.state_dict(), "model_warmup_celeba.pth")
print("Saved: model_warmup_celeba.pth")

evaluate_four_groups(model_biased, test_clean, name="Warmup model on balanced test set")

viz_images, viz_labels, viz_sublabels, viz_is_female = get_viz_samples_celeba(N_VIZ, split='test')

save_gradcam_grid(
    model_biased, model_biased.block5[0],
    viz_images, viz_labels, viz_sublabels,
    title="Warmup model — GradCAM (may focus on face/gender cues instead of hair)",
    filename="celeba_02_warmup_gradcam.png",
    save=True,
)

plot_feature_space(model_biased, test_clean,
                   title="Feature space — Warmup model",
                   filename="celeba_02_feature_space_warmup.png", save=True)