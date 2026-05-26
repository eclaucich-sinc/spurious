"""
train_dynamic.py
================
A single-phase training scheme where warm-up classification AND
spurious-feature penalisation happen together, in an online / per-sample way.

Algorithm per batch
-------------------
1. Forward pass → softmax → get confidence and prediction for every sample.
2. Split the batch into two groups:
   - HIGH-CONFIDENCE  (max_prob > HIGH_CONF_THRESHOLD AND correct prediction):
       a. Compute a per-sample GradCAM heatmap w.r.t. the penalised layer.
       b. Binarise the heatmap into a mask  (top MASK_PERCENTILE percentile).
       c. Penalise the activation of that layer under that individual mask.
   - LOW-CONFIDENCE  (everything else):
       Standard cross-entropy only — the model is still learning, so we do
       not yet trust the GradCAM signal.
3. total_loss = CE(all samples) + λ · Σ_i  penalty(i)   [sum over HC samples]

Warmup phase
------------
Penalisation is active ONLY for the first WARMUP_EPOCHS epochs.  After that,
the model should have already unlearned the spurious shortcut, so we continue
training with pure cross-entropy — penalising correct attention would be
counterproductive.  A GradCAM + mask visualisation is saved at the end of the
last warmup epoch.

This avoids a fixed global mask: the spurious element can be at a different
position for each image, and the per-sample heatmap finds it automatically.
"""

import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pytorch_grad_cam import ScoreCAM, GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from config import (
    BATCH_SIZE, LR, IMG_SIZE, MAX_PER_GROUP,
)
from dataset import SpuriousCelebA, get_viz_samples_celeba
from cnn import CelebACNN
from trainer import evaluate_four_groups
from visualization import save_gradcam_grid, plot_feature_space_celeba


# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = "cuda"

# ── Hyper-parameters ──────────────────────────────────────────────────────────
TRAIN_EPOCHS        = 30       # total training epochs
WARMUP_EPOCHS       = 5        # epochs during which the GradCAM penalty is active
HIGH_CONF_THRESHOLD = 0.9      # confidence threshold to trigger penalty
MASK_PERCENTILE     = 80       # binarise top (100 - MASK_PERCENTILE) % of CAM
PENALTY_LAMBDA      = 10.0     # penalty weight (kept constant for simplicity)
N_VIZ               = 4        # samples per group for GradCAM visualisation
N_MASK_VIZ          = 6        # number of HC examples to visualise masks for


# ── Datasets ──────────────────────────────────────────────────────────────────
train_spurious = SpuriousCelebA(
    split='train',
    blond_female_rate=1.0,
    blond_male_rate=0.0,
    notblond_female_rate=0.0,
    notblond_male_rate=1.0,
    max_per_group=MAX_PER_GROUP,
    balance=True,
)

test_clean = SpuriousCelebA(
    split='test',
    blond_female_rate=.5,
    blond_male_rate=.5,
    notblond_female_rate=.5,
    notblond_male_rate=.5,
    max_per_group=MAX_PER_GROUP,
    balance=True,
)

loader_spurious = DataLoader(train_spurious, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
loader_test     = DataLoader(test_clean,     batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

print(f"\nSizes  |  train_spurious={len(train_spurious):,}  "
      f"test_clean={len(test_clean):,}")


# ── Model & optimizer ─────────────────────────────────────────────────────────
model = CelebACNN(num_classes=2).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()


# ── Penalised layers — same spec as train_debiased.py ────────────────────────
# ScoreCAM target layer (used to compute the per-sample mask)
CAM_LAYER = model.block5[0]

lambdas = [
    1.0,
    1.0,
    5.0,
    5.0,
    30.0,
    30.0,
    50.0,
    50.0,
    100.0,
]

penalized_layers = [
    # (model.block1[0], 64,  lambdas[0]),
    # (model.block1[3], 64,  lambdas[1]),
    # (model.block2[0], 32,  lambdas[2]),
    # (model.block2[3], 32,  lambdas[3]),
    (model.block3[0], 16,  lambdas[4]),
    (model.block3[3], 16,  lambdas[5]),
    (model.block4[0],  8,  lambdas[6]),
    (model.block4[3],  8,  lambdas[7]),
    (model.block5[0],  4,  lambdas[8]),
]


# ── Helper: per-sample CAM mask via pytorch_grad_cam ─────────────────────────
def per_sample_gradcam(model: nn.Module,
                       cam_layer: nn.Module,
                       images: torch.Tensor,        # [N, C, H, W]
                       target_class: torch.Tensor,  # [N]  long  (unused by ScoreCAM)
                       layer_sizes: list[int],       # spatial sizes for each penalised layer
                       ):
    """Compute per-sample ScoreCAM and binarise using np.percentile / np.where.

    Binarisation follows the same logic as train_debiased.py:
        threshold   = np.percentile(cam, MASK_PERCENTILE)
        binary_mask = np.where(cam > threshold, 1.0, 0.0)

    Returns
    -------
    masks_per_layer : dict[int -> torch.Tensor [N, 1, size, size]]  – one entry per penalised layer
    fullres_masks   : np.ndarray [N, H, W]                          – for display
    """
    N = images.size(0)
    if N == 0:
        empty_masks = {i: torch.zeros(0, 1, s, s, device=images.device)
                       for i, s in enumerate(layer_sizes)}
        return empty_masks, np.zeros((0, images.shape[2], images.shape[3]), dtype=np.float32)

    was_training = model.training
    model.eval()
    cam_extractor  = ScoreCAM(model=model, target_layers=[cam_layer])
    grayscale_cams = cam_extractor(input_tensor=images, targets=None)  # [N, H, W]  float32 in [0,1]
    if was_training:
        model.train()

    # Binarise at full image resolution — same formula as train_debiased.py
    fullres_masks = np.stack([
        np.where(cam > np.percentile(cam, MASK_PERCENTILE), 1.0, 0.0).astype(np.float32)
        for cam in grayscale_cams     # cam : [H, W]
    ])                                # [N, H, W]

    # Downsample the binary mask to each layer's spatial resolution
    mask_t = torch.tensor(fullres_masks, dtype=torch.float32, device=images.device)  # [N, H, W]
    mask_t = mask_t.unsqueeze(1)                                                       # [N, 1, H, W]
    masks_per_layer = {
        i: F.interpolate(mask_t, size=(s, s), mode='nearest')                          # [N, 1, s, s]
        for i, s in enumerate(layer_sizes)
    }

    return masks_per_layer, fullres_masks


# ── Register forward hooks for each penalised layer ───────────────────────────
activations_main: dict[int, torch.Tensor] = {}
hooks = []
for i, (layer, _, _) in enumerate(penalized_layers):
    hooks.append(
        layer.register_forward_hook(
            lambda m, inp, out, k=i: activations_main.update({k: out})
        )
    )

print(f"  Penalised layers:")
for layer, size, lam in penalized_layers:
    print(f"    spatial={size:2d}×{size}  λ={lam}")


# ── Helper: save a grid of images / GradCAM overlays / binary masks ──────────
def denorm(t: torch.Tensor) -> np.ndarray:
    """Normalised [-1,1] tensor [C,H,W] → HWC float32 [0,1]."""
    return (t.permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5).clip(0, 1)


def save_warmup_mask_examples(
        model: nn.Module,
        layer: nn.Module,
        images: torch.Tensor,      # [N, C, H, W]  already on DEVICE
        classes: torch.Tensor,     # [N]  predicted class
        fullres_masks: np.ndarray, # [N, H, W]  binary masks at image resolution
        filename: str,
):
    """Save a 3-row grid: original | GradCAM overlay | binary mask."""
    n = images.size(0)
    fig, axes = plt.subplots(3, n, figsize=(3 * n, 9))
    if n == 1:
        axes = axes[:, np.newaxis]

    fig.suptitle("Warmup phase — per-sample GradCAM & binary mask", fontsize=12, fontweight='bold')
    row_titles = ["Original", "GradCAM overlay", "Binary mask"]
    for r, title in enumerate(row_titles):
        axes[r, 0].set_ylabel(title, fontsize=10)

    pred_names = {0: "Not-Blond", 1: "Blond"}

    # Compute display GradCAMs via ScoreCAM — one per sample
    was_training = model.training
    model.eval()
    cam_extractor  = ScoreCAM(model=model, target_layers=[layer])
    grayscale_cams = cam_extractor(input_tensor=images, targets=None)  # [N, H, W]  float32 [0,1]
    if was_training:
        model.train()

    # fullres_masks is already [N, H, W] at image resolution — display directly

    for i in range(n):
        img_rgb = denorm(images[i].cpu())
        overlay  = show_cam_on_image(img_rgb.astype(np.float32), grayscale_cams[i], use_rgb=True)
        pred_name = pred_names.get(classes[i].item(), str(classes[i].item()))

        axes[0, i].imshow(img_rgb)
        axes[0, i].set_title(f"pred: {pred_name}", fontsize=8)
        axes[0, i].axis('off')

        axes[1, i].imshow(overlay)
        axes[1, i].axis('off')

        axes[2, i].imshow(fullres_masks[i], cmap='hot', vmin=0, vmax=1)
        axes[2, i].axis('off')

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


# ── Training loop ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Dynamic training ({TRAIN_EPOCHS} epochs, warmup penalty for first {WARMUP_EPOCHS})")
print(f"  High-conf threshold : {HIGH_CONF_THRESHOLD}")
print(f"  Mask percentile     : {MASK_PERCENTILE}")
print(f"{'='*60}")

# Buffers used to collect HC examples for the end-of-warmup visualisation
_viz_images:  list[torch.Tensor] = []
_viz_classes: list[torch.Tensor] = []
_viz_masks:   list[np.ndarray]   = []  # full-res binary masks [H, W] per sample

model.train()
for epoch in range(1, TRAIN_EPOCHS + 1):
    in_warmup  = (epoch <= WARMUP_EPOCHS)
    total_cls = total_pen = 0.0
    n_batches = n_hc_total = 0

    # Reset visualisation buffers at the start of the last warmup epoch
    if epoch == WARMUP_EPOCHS:
        _viz_images.clear(); _viz_classes.clear(); _viz_masks.clear()

    for data, target, _ in loader_spurious:
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()

        # ── Main forward pass (with grad) ──────────────────────────────────
        output = model(data)                                 # [B, num_classes]
        loss_cls = criterion(output, target)

        # Snapshot activations NOW — per_sample_gradcam runs ScoreCAM which
        # triggers the same hooks and would overwrite activations_main.
        act_snapshot = {k: v.detach() for k, v in activations_main.items()}  # {i -> [B,C,s,s]}

        # ── Identify high-confidence, correctly-classified samples ─────────
        with torch.no_grad():
            probs = torch.softmax(output.detach(), dim=1)   # [B, num_classes]
            confs, preds = probs.max(dim=1)                 # [B], [B]
            hc_mask = (confs > HIGH_CONF_THRESHOLD) & (preds == target)  # [B] bool

        n_hc = hc_mask.sum().item()
        n_hc_total += n_hc

        # ── Per-sample penalty for HC samples (warmup only) ────────────────
        penalty = torch.tensor(0.0, device=DEVICE)
        if in_warmup and n_hc > 0:
            hc_images  = data[hc_mask]                      # [n_hc, C, H, W]
            hc_classes = preds[hc_mask]                     # [n_hc]

            # Compute per-sample binary masks via ScoreCAM (one mask per layer size)
            layer_sizes = [size for _, size, _ in penalized_layers]
            masks_per_layer, fullres_masks_np = per_sample_gradcam(
                model, CAM_LAYER,
                hc_images, hc_classes,
                layer_sizes,
            )   # masks_per_layer: {i -> [n_hc,1,s,s]}  fullres_masks_np: [n_hc,H,W]

            # Penalise each layer's activation under its own per-sample mask
            for i, (layer, size, lam) in enumerate(penalized_layers):
                act_hc  = act_snapshot[i][hc_mask]              # [n_hc, C, s, s]
                attn    = act_hc.pow(2).mean(dim=1, keepdim=True)   # [n_hc, 1, s, s]
                penalty += lam * (attn * masks_per_layer[i]).mean()

            # Accumulate examples for end-of-warmup visualisation
            if epoch == WARMUP_EPOCHS and len(_viz_images) < N_MASK_VIZ:
                still_need = N_MASK_VIZ - len(_viz_images)
                _viz_images.append(hc_images[:still_need].detach().cpu())
                _viz_classes.append(hc_classes[:still_need].detach().cpu())
                _viz_masks.append(fullres_masks_np[:still_need])   # numpy [n, H, W]

        loss = loss_cls + penalty
        loss.backward()
        optimizer.step()

        total_cls += loss_cls.item()
        total_pen += penalty.item()
        n_batches += 1

    phase_tag = "[warmup+penalty]" if in_warmup else "[ce only]     "
    print(f"  Epoch {epoch:2d} {phase_tag}  "
          f"cls_loss: {total_cls/n_batches:.4f}  "
          f"penalty: {total_pen/n_batches:.6f}  "
          f"hc_samples/epoch: {n_hc_total:,}")

    # ── End of warmup: save mask + GradCAM examples ────────────────────────
    if epoch == WARMUP_EPOCHS and _viz_images:
        viz_imgs    = torch.cat(_viz_images,  dim=0)[:N_MASK_VIZ].to(DEVICE)
        viz_classes = torch.cat(_viz_classes, dim=0)[:N_MASK_VIZ].to(DEVICE)
        viz_masks   = np.concatenate(_viz_masks, axis=0)[:N_MASK_VIZ]   # [N, H, W]
        print(f"\n  Saving warmup mask visualisation ({len(viz_imgs)} examples)…")
        save_warmup_mask_examples(
            model, PENALISED_LAYER,
            viz_imgs, viz_classes, viz_masks,
            filename="celeba_dynamic_warmup_masks.png",
        )
        print(f"  Warmup finished — penalty disabled for remaining "
              f"{TRAIN_EPOCHS - WARMUP_EPOCHS} epochs.\n")

# ── Clean up hooks ────────────────────────────────────────────────────────────
for h in hooks:
    h.remove()

torch.save(model.state_dict(), "model_dynamic_celeba.pth")
print("\nSaved: model_dynamic_celeba.pth")

# ── Evaluation ────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("FINAL EVALUATION on balanced test set")
print(f"{'='*60}")
evaluate_four_groups(model, test_clean, name="Dynamic model")

N_VIZ = 4
viz_images, viz_labels, viz_sublabels, viz_is_female = get_viz_samples_celeba(N_VIZ, split='test')

save_gradcam_grid(
    DEVICE,
    model, model.block5[0],
    viz_images, viz_labels, viz_sublabels,
    title="GradCAM — Dynamic model",
    filename="celeba_dynamic_gradcam.png",
    group_size=N_VIZ, save=True,
)

plot_feature_space_celeba(DEVICE, model, test_clean,
                          title="Feature space — Dynamic model",
                          filename="celeba_dynamic_feature_space.png", save=True)
