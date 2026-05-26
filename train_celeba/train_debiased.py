import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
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
from trainer_celeba import evaluate_four_groups
from visualization import save_artifact_mask, save_gradcam_grid, plot_feature_space_celeba
from pytorch_grad_cam import ScoreCAM, GradCAM


DEVICE = "cuda"


print(f"\n{'='*60}")
print("PHASE 2 — Extracting spurious attention mask")
print(f"{'='*60}")

LOAD_MASK = True
LOAD_MODEL = True

train_spurious = SpuriousCelebA(
        split='train',
        blond_female_rate=1.0,    # keep ALL (blond, female)
        blond_male_rate=0.0,      # drop ALL (blond, male)
        notblond_female_rate=0.0, # drop ALL (notblond, female)
        notblond_male_rate=1.0,   # keep ALL (notblond, male)
        max_per_group=MAX_PER_GROUP,
        balance=True,            # no need to balance: only two groups are kept
    )

if LOAD_MASK:
    artifact_mask = np.load("celeba_good/celeba_artifact_mask.npy")
    print("Loaded: celeba_artifact_mask.npy")
else:
    model_warmup = CelebACNN(num_classes=2).to(DEVICE)
    model_warmup.load_state_dict(torch.load("model_warmup_celeba.pth", map_location=DEVICE))

    # ── Sample a large batch from the spurious training set ───────────────────────
    sample_loader = DataLoader(train_spurious, batch_size=256, shuffle=True, num_workers=2)
    images_batch, labels_batch, _ = next(iter(sample_loader))
    images_batch = images_batch.to(DEVICE)

    # Keep only high-confidence predictions
    model_warmup.eval()
    with torch.no_grad():
        probs = torch.softmax(model_warmup(images_batch), dim=1)
        confs, preds = probs.max(dim=1)
        mask_hc      = (confs > 0.9)
        selected      = images_batch[mask_hc]
        selected_labels = labels_batch[mask_hc]

    n_bf  = ((selected_labels == 1)).sum().item()
    n_nbm = ((selected_labels == 0)).sum().item()
    print(f"  High-confidence samples: {len(selected)}")
    print(f"    · true:     {n_bf}")
    print(f"    · spurious!:  {n_nbm}")


    MASK_PERCENTILE = 80

    # ── Compute average ScoreCAM and binarize ─────────────────────────────────────
    target_layer_for_mask = model_warmup.block5[0]

    cam_extractor    = ScoreCAM(model=model_warmup, target_layers=[target_layer_for_mask])
    grayscale_cams   = cam_extractor(input_tensor=selected, targets=None)  # [N, H, W]
    average_cam      = np.mean(grayscale_cams, axis=0)                     # [H, W]

    threshold     = np.percentile(average_cam, MASK_PERCENTILE)
    artifact_mask = np.where(average_cam > threshold, 1.0, 0.0)

    print(f"  Mask threshold (top {100 - MASK_PERCENTILE}%): {threshold:.4f}")
    print(f"  Mask shape: {artifact_mask.shape}  —  non-zero pixels: {int(artifact_mask.sum())}")

    save_artifact_mask(average_cam, artifact_mask, MASK_PERCENTILE,
                    filename="celeba_03_artifact_mask.png", save=True)

    # save artifact_mask as numpy for later use in the debiasing phase
    np.save("celeba_artifact_mask.npy", artifact_mask)
    print("\nSaved: celeba_artifact_mask.npy")



# ── Pre-compute masks at each penalized layer's spatial resolution ─────────────
#    ResNet-18 residual block output spatial sizes (64×64 input):
#      layer1[0/1] → 16×16  (stride-1, after conv1+maxpool)
#      layer2[0/1] →  8×8   (stride-2 downsampling)
#      layer3[0/1] →  4×4   (stride-2 downsampling)
#      layer4[-1]  →  2×2   (stride-2 downsampling)

mask_tensor_full = torch.tensor(artifact_mask, dtype=torch.float32).to(DEVICE)


lambdas = [
    1.0,
    1.0,

    5.0,
    5.0,

    30.0,
    30.0,

    50.0,
    50.0,

    100.0
]

penalized_layer_specs = [
    # ("block1[0]", 64,  lambdas[0]),
    # ("block1[3]", 64,  lambdas[1]),
    # ("block2[0]", 32,  lambdas[2]),
    # ("block2[3]", 32,  lambdas[3]),
    ("block3[0]", 16,  lambdas[4]),
    ("block3[3]", 16,  lambdas[5]),
    ("block4[0]",  8,  lambdas[6]),
    ("block4[3]",  8,  lambdas[7]),
    ("block5[0]",  4,  lambdas[8]),
]

masks_per_layer_np = {}
for i, (name, size, lam) in enumerate(penalized_layer_specs):
    resized = torch.nn.functional.interpolate(
        mask_tensor_full.unsqueeze(0).unsqueeze(0),
        size=(size, size),
        mode='nearest',
    ).squeeze()
    masks_per_layer_np[i] = resized
    print(f"  {name:15s} spatial={size:2d}×{size}  λ={lam:5.1f}  "
          f"mask active={int(resized.sum()):,}/{size*size}")


    
loader_spurious = DataLoader(train_spurious, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)

test_clean = SpuriousCelebA(
    split='test',
    blond_female_rate=.5,
    blond_male_rate=.5,
    notblond_female_rate=.5,
    notblond_male_rate=.5,
    max_per_group=MAX_PER_GROUP,
    balance=True,             # truncate all groups to the smallest one
)

model_debiased = CelebACNN(num_classes=2).to(DEVICE)
if LOAD_MODEL:
    model_debiased.load_state_dict(torch.load("model_debiased_celeba.pth", map_location=DEVICE))
    print("Loaded: model_debiased_celeba.pth")

optimizer    = optim.Adam(model_debiased.parameters(), lr=LR, weight_decay=1e-4)
criterion    = nn.CrossEntropyLoss()

# ── Build the list of (layer_module, spatial_size, lambda) tuples ─────────────
penalized_layers = [
    # (model_debiased.block1[0], 64,  lambdas[0]),
    # (model_debiased.block1[3], 64,  lambdas[1]),
    # (model_debiased.block2[0], 32,  lambdas[2]),
    # (model_debiased.block2[3], 32,  lambdas[3]),
    (model_debiased.block3[0], 16,  lambdas[4]),
    (model_debiased.block3[3], 16,  lambdas[5]),
    (model_debiased.block4[0],  8,  lambdas[6]),
    (model_debiased.block4[3],  8,  lambdas[7]),
    (model_debiased.block5[0],  4,  lambdas[8]),
]


DEBIAS_EPOCHS = 100

print(f"\n{'='*60}")
print(f"PHASE 3 — Debiasing ({DEBIAS_EPOCHS} epochs, multi-layer attention penalty)")
for _, size, lam in penalized_layers:
    print(f"  {size:2d}×{size}  λ={lam}")
print(f"{'='*60}")

# ── Register forward hooks ─────────────────────────────────────────────────────
activations: dict[int, torch.Tensor] = {}
hooks = []
for i, (layer, _, _) in enumerate(penalized_layers):
    hooks.append(
        layer.register_forward_hook(
            lambda m, inp, out, k=i: activations.update({k: out})
        )
    )



# ── Training loop ──────────────────────────────────────────────────────────────

model_debiased.train()
for epoch in range(1, DEBIAS_EPOCHS + 1):
    progress = epoch
    lam_scale = progress ** 2
    total_cls = total_pen = 0.0
    n_batches = 0
    for data, target, _ in loader_spurious:
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()

        output   = model_debiased(data)
        loss_cls = criterion(output, target)

        penalty = torch.tensor(0.0, device=DEVICE)
        for i, (layer, size, lam) in enumerate(penalized_layers):
            act  = activations[i]                         # [B, C, H, W]
            attn = act.pow(2).mean(dim=1)                 # [B, H, W]  — mean over channels
            msk  = masks_per_layer_np[i]                  # [H, W]
            effective_lam = lam * lam_scale
            penalty += effective_lam * (attn * msk).mean()

        # # set penalty to zero
        # if epoch>40:
        #     penalty *= 0.0
            
        loss = loss_cls + penalty
        loss.backward()
        optimizer.step()

        total_cls += loss_cls.item()
        total_pen += penalty.item()
        n_batches += 1

    # if loss_cls.item() < 0.1:
    #     break

    print(f"  Epoch {epoch:2d}  "
          f"cls_loss: {total_cls/n_batches:.4f}  "
          f"penalty: {total_pen/n_batches:.6f}")

# ── Clean up ───────────────────────────────────────────────────────────────────
for h in hooks:
    h.remove()

torch.save(model_debiased.state_dict(), "model_debiased_celeba.pth")
print("\nSaved: model_debiased_celeba.pth")

print(f"\n{'='*60}")
print("FINAL EVALUATION on balanced test set")
print(f"{'='*60}")
evaluate_four_groups(model_debiased, test_clean, name="Debiased model")

N_VIZ = 4
viz_images, viz_labels, viz_sublabels, viz_is_female = get_viz_samples_celeba(N_VIZ, split='test')

# Full GradCAM grid for all viz samples
save_gradcam_grid(
    DEVICE,
    model_debiased, model_debiased.block5[0],
    viz_images, viz_labels, viz_sublabels,
    title="GradCAM — Debiased model",
    filename="celeba_04_debiased_gradcam.png",
    group_size=N_VIZ, save=True,
)

plot_feature_space_celeba(DEVICE, model_debiased, test_clean,
                   title="Feature space — Debiased model",
                   filename="celeba_04_feature_space_debiased.png", save=True)