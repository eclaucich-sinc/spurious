"""
All GradCAM and plotting utilities.

Public API:
    get_gradcam_heatmap(model, img_tensor)
    save_gradcam_grid(model, images, labels, sublabels, title, filename, group_size)
    save_artifact_mask(average_cam, artifact_mask, percentile, filename)
    plot_model_comparison(models_dict, samples, filename)
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from pytorch_grad_cam.utils.image import show_cam_on_image

from pytorch_grad_cam import ScoreCAM, GradCAM
from sklearn.manifold import TSNE
from matplotlib.lines import Line2D


# ── Core GradCAM helper ────────────────────────────────────────────────────────

def denorm(t: torch.Tensor) -> np.ndarray:
    """Convert a normalized [-1, 1] CelebA tensor [C, H, W] to HWC np.float32 [0, 1]."""
    return (t.permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5).clip(0, 1)


def get_gradcam_heatmap(model, img_tensor: torch.Tensor, target_layer, DEVICE):
    """Returns (grayscale_cam [H,W], pred_idx, confidence) for a single image."""
    model.eval()
    cam_extractor = ScoreCAM(model=model, target_layers=[target_layer])
    input_tensor  = img_tensor.unsqueeze(0).to(DEVICE)
    grayscale_cam = cam_extractor(input_tensor=input_tensor, targets=None)[0]  # [H, W]

    with torch.no_grad():
        output = model(input_tensor)
        pred   = output.argmax().item()
        conf   = torch.softmax(output, dim=1)[0, pred].item()

    return grayscale_cam, pred, conf


def save_gradcam_grid(DEVICE, model, target_layer,
                      images: torch.Tensor, labels: list, sublabels: list,
                      title: str, filename: str, group_size: int = None, save: bool = False):
    """Grid of original images + ScoreCAM overlays, grouped in blocks of `group_size`.

    Layout: for each block of `group_size` samples:
        row 0 — original RGB images  (title = sublabel description)
        row 1 — ScoreCAM overlay      (title = Pred: X (conf), green=correct, red=wrong)
    """
    n = len(images)
    if group_size is None:
        group_size = n

    n_groups = max(1, n // group_size)
    n_cols   = group_size
    n_rows   = n_groups * 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 4 * n_groups))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]
    fig.suptitle(title, fontsize=13, fontweight='bold')

    pred_names = {0: "Not-Blond", 1: "Blond"}

    for i in range(n):
        group    = i // group_size
        col      = i  % group_size
        row_orig = group * 2
        row_cam  = group * 2 + 1

        cam, pred, conf = get_gradcam_heatmap(model, images[i], target_layer, DEVICE)
        img_rgb  = denorm(images[i])
        overlay  = show_cam_on_image(img_rgb.astype(np.float32), cam, use_rgb=True)
        color    = 'green' if pred == labels[i] else 'red'

        axes[row_orig, col].imshow(img_rgb)
        axes[row_orig, col].set_title(sublabels[i], fontsize=8)
        axes[row_orig, col].axis('off')

        axes[row_cam, col].imshow(overlay)
        axes[row_cam, col].set_title(f"Pred: {pred_names[pred]} ({conf:.2f})", fontsize=8, color=color)
        axes[row_cam, col].axis('off')

    plt.tight_layout()
    if save:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    else:
        plt.show()


def gradcam_compare(DEVICE, model_clean, model_biased, model_debiased, images: torch.Tensor, labels: list, sublabels: list, save_path: str):

    n = len(images)

    n_groups = 4
    n_cols   = 4 # Oringinal, Clean, Biased, Debiased
    n_rows   = n

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_groups))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    pred_names = {0: "Not-Blond", 1: "Blond"}

    fontsize=16

    fig.text(.375, 0.94, "Clean Dataset", ha="center", fontsize=fontsize+5)
    fig.text(.375+.25, 0.94, "Biased Model", ha="center", fontsize=fontsize+3)
    fig.text(.375+.5, 0.94, "Debiased Model", ha="center", fontsize=fontsize+3)
    fig.text(.375+.375, 0.96, "Spurious Dataset", ha="center", fontsize=fontsize+5)

    for i in range(n):

        img_rgb  = denorm(images[i])

        # Original
        axes[i, 0].imshow(img_rgb)
        axes[i, 0].set_title(sublabels[i], fontsize=fontsize)
        axes[i, 0].axis('off')

        # Clean model gradcam
        cam, pred, conf = get_gradcam_heatmap(model_clean, images[i], model_clean.block5[0], DEVICE)
        overlay  = show_cam_on_image(img_rgb.astype(np.float32), cam, use_rgb=True)
        color    = 'green' if pred == labels[i] else 'red'

        axes[i, 1].imshow(overlay)
        axes[i, 1].set_xticks([])
        axes[i, 1].set_yticks([])
        #axes[i, 1].set_title(f"Pred: {pred_names[pred]} ({conf:.2f})", fontsize=fontsize)
        for spine in axes[i, 1].spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(8)


        # Biased model gradcam
        cam, pred, conf = get_gradcam_heatmap(model_biased, images[i], model_biased.block5[0], DEVICE)
        overlay  = show_cam_on_image(img_rgb.astype(np.float32), cam, use_rgb=True)
        color    = 'green' if pred == labels[i] else 'red'

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_xticks([])
        axes[i, 2].set_yticks([])
        #axes[i, 2].set_title(f"Pred: {pred_names[pred]} ({conf:.2f})", fontsize=fontsize)
        for spine in axes[i, 2].spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(8)


        # Debiased model gradcam
        cam, pred, conf = get_gradcam_heatmap(model_debiased, images[i], model_debiased.block5[0], DEVICE)
        overlay  = show_cam_on_image(img_rgb.astype(np.float32), cam, use_rgb=True)
        color    = 'green' if pred == labels[i] else 'red'

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_xticks([])
        axes[i, 3].set_yticks([])
        #axes[i, 3].set_title(f"Pred: {pred_names[pred]} ({conf:.2f})", fontsize=fontsize)
        for spine in axes[i, 3].spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(8)


    plt.tight_layout(rect=[0,0,1,0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def gradcam_compare_mnist(DEVICE, model_clean, model_biased, model_debiased, images: torch.Tensor, labels: list, sublabels: list, save_path: str):

    n = len(images)

    n_groups = 4
    n_cols   = 4 # Oringinal, Clean, Biased, Debiased
    n_rows   = n

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 4 * n_groups))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    pred_names = {0: "0", 1: "2"}

    fontsize=16

    fig.text(.4, 0.94, "Clean Dataset", ha="center", fontsize=fontsize+5)
    fig.text(.7, 0.94, "Biased Model", ha="center", fontsize=fontsize+3)
    fig.text(.9, 0.94, "Debiased Model", ha="center", fontsize=fontsize+3)
    fig.text(.8, 0.96, "Spurious Dataset", ha="center", fontsize=fontsize+5)

    for i in range(n):

        img_rgb  = denorm(images[i])

        # Original
        axes[i, 0].imshow(img_rgb)
        axes[i, 0].set_title(sublabels[i], fontsize=fontsize)
        axes[i, 0].axis('off')

        # Clean model gradcam
        cam, pred, conf = get_gradcam_heatmap(model_clean, images[i], model_clean.block4[0], DEVICE)
        overlay  = show_cam_on_image(img_rgb.astype(np.float32), cam, use_rgb=True)
        color    = 'green' if pred == labels[i] else 'red'

        axes[i, 1].imshow(overlay)
        axes[i, 1].set_xticks([])
        axes[i, 1].set_yticks([])
        #axes[i, 1].set_title(f"Pred: {pred_names[pred]} ({conf:.2f})", fontsize=fontsize)
        for spine in axes[i, 1].spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(8)


        # Biased model gradcam
        cam, pred, conf = get_gradcam_heatmap(model_biased, images[i], model_biased.block4[0], DEVICE)
        overlay  = show_cam_on_image(img_rgb.astype(np.float32), cam, use_rgb=True)
        color    = 'green' if pred == labels[i] else 'red'

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_xticks([])
        axes[i, 2].set_yticks([])
        #axes[i, 2].set_title(f"Pred: {pred_names[pred]} ({conf:.2f})", fontsize=fontsize)
        for spine in axes[i, 2].spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(8)


        # Debiased model gradcam
        cam, pred, conf = get_gradcam_heatmap(model_debiased, images[i], model_debiased.block4[0], DEVICE)
        overlay  = show_cam_on_image(img_rgb.astype(np.float32), cam, use_rgb=True)
        color    = 'green' if pred == labels[i] else 'red'

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_xticks([])
        axes[i, 3].set_yticks([])
        #axes[i, 3].set_title(f"Pred: {pred_names[pred]} ({conf:.2f})", fontsize=fontsize)
        for spine in axes[i, 3].spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(8)


    plt.tight_layout(rect=[0,0,1,0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")



def save_gradcam_grid_simple(DEVICE, model, target_layer,
                              images: list, labels: list, sublabels: list,
                              title: str, filename: str, save: bool = False):
    """2×4 grid: top row = (blond+female, blond+male), bottom = (notblond+female, notblond+male)."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle(title, fontsize=16)

    pred_names = {0: "Not-Blond", 1: "Blond"}

    for i, (img, lbl, slbl) in enumerate(zip(images, labels, sublabels)):
        if i >= 4:
            break
        cam, pred, conf = get_gradcam_heatmap(model, img, target_layer, DEVICE)
        img_rgb  = denorm(img)
        overlay  = show_cam_on_image(img_rgb.astype(np.float32), cam, use_rgb=True)
        color    = 'green' if pred == lbl else 'red'

        row = i // 2
        col = (i % 2) * 2
        axes[row, col].imshow(img_rgb)
        axes[row, col].set_title(slbl, fontsize=11)
        axes[row, col].axis('off')
        axes[row, col + 1].imshow(overlay)
        axes[row, col + 1].set_title(f"Pred: {pred_names[pred]} ({conf:.2f})", fontsize=11, color=color)
        axes[row, col + 1].axis('off')

    plt.tight_layout()
    if save:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    else:
        plt.show()


def save_artifact_mask(average_cam: np.ndarray, artifact_mask: np.ndarray,
                       percentile: int, filename: str, save: bool = False):
    """Side-by-side view of the averaged GradCAM and the binarized mask."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(average_cam, cmap='hot')
    axes[0].set_title("Average ScoreCAM\n(high-confidence blond samples)", fontsize=11)
    axes[0].axis('off')

    axes[1].imshow(artifact_mask, cmap='hot')
    axes[1].set_title(f"Binarized mask (top {100 - percentile}%)", fontsize=11)
    axes[1].axis('off')

    plt.tight_layout()
    if save:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    else:
        plt.show()


def plot_feature_space_celeba(DEVICE, model, dataset, title: str, filename: str, n_samples: int = 150, save: bool = False):
    """Projects penultimate-layer features to 2-D with t-SNE (two-panel view).

    Left  — colour by label (blond / not-blond), shape by sex (female ▲ / male ●)
    Right — colour by sex (female red / male blue),  shape by label
    """
    from sklearn.manifold import TSNE
    from matplotlib.lines import Line2D

    label_palette = {1: "#d62728", 0: "#1f77b4"}   # blond=red, not-blond=blue
    sex_colors    = {True: "#e41a1c", False: "#377eb8"}  # female=red, male=blue
    sex_markers   = {True: "^", False: "o"}
    label_markers = {1: "^", 0: "o"}

    model.eval()

    groups = {(lbl, fem): [] for lbl in (0, 1) for fem in (True, False)}
    for idx, (lbl, fem) in enumerate(zip(dataset.targets, dataset.is_female)):
        groups[(lbl, fem)].append(idx)
    for k in groups:
        groups[k] = groups[k][:n_samples]

    features_store = {}
    handle = model.classifier[0].register_forward_hook(
        lambda m, inp, out: features_store.update({'feat': inp[0].detach().cpu()})
    )

    all_feats, all_keys = [], []
    with torch.no_grad():
        for key, indices in groups.items():
            if not indices:
                continue
            imgs = torch.stack([dataset.data[i] for i in indices]).to(DEVICE)
            model(imgs)
            all_feats.append(features_store['feat'].numpy())
            all_keys.extend([key] * len(indices))
    handle.remove()

    X   = np.concatenate(all_feats, axis=0)
    print("  Running t-SNE …", end=" ", flush=True)
    X2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
    print("done.")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(title, fontsize=17)

    idx_start = 0
    for key, indices in groups.items():
        n = len(indices)
        if n == 0:
            continue
        lbl, fem = key
        pts = X2d[idx_start:idx_start + n]
        idx_start += n

        # Left: colour = label, marker = sex
        axes[0].scatter(pts[:, 0], pts[:, 1],
                        c=label_palette[lbl],
                        marker=sex_markers[fem],
                        s=40, alpha=0.6, edgecolors='none')
        # Right: colour = sex, marker = label
        axes[1].scatter(pts[:, 0], pts[:, 1],
                        c=sex_colors[fem],
                        marker=label_markers[lbl],
                        s=40, alpha=0.6, edgecolors='none')

    # Left legend
    axes[0].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[1], markersize=9, label='Blond'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[0], markersize=9, label='Not-Blond'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='Female'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='Male'),
    ], fontsize=9, loc='best', ncol=2)
    axes[0].set_title("Colour = label  |  Shape = sex", fontsize=12)
    axes[0].set_xlabel("t-SNE 1");  axes[0].set_ylabel("t-SNE 2")

    # Right legend
    axes[1].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[True],  markersize=9, label='Female'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[False], markersize=9, label='Male'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='Blond'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='Not-Blond'),
    ], fontsize=9, loc='best', ncol=2)
    axes[1].set_title("Colour = sex  |  Shape = label", fontsize=12)
    axes[1].set_xlabel("t-SNE 1")

    plt.tight_layout()
    if save:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    else:
        plt.show()


def plot_feature_space_mnist(DEVICE, model, dataset, title: str, filename: str, n_samples: int = 150, save: bool = False):
    """Projects penultimate-layer features to 2-D with t-SNE (two-panel view).

    Left  — colour by label (digit_0 / digit_1), shape by artifact (has ▲ / hasnt ●)
    Right — colour by artifact (has red / hasnt blue),  shape by label
    """
    from sklearn.manifold import TSNE
    from matplotlib.lines import Line2D

    label_palette = {1: "#d62728", 0: "#1f77b4"}   # blond=red, not-blond=blue
    artifact_colors    = {True: "#e41a1c", False: "#377eb8"}  # female=red, male=blue
    artifact_markers   = {True: "^", False: "o"}
    label_markers = {1: "^", 0: "o"}

    model.eval()

    groups = {(lbl, fem): [] for lbl in (0, 1) for fem in (True, False)}
    for idx, (lbl, fem) in enumerate(zip(dataset.targets, dataset.has_artifact)):
        groups[(lbl, fem)].append(idx)
    for k in groups:
        groups[k] = groups[k][:n_samples]

    features_store = {}
    handle = model.classifier[0].register_forward_hook(
        lambda m, inp, out: features_store.update({'feat': inp[0].detach().cpu()})
    )

    all_feats, all_keys = [], []
    with torch.no_grad():
        for key, indices in groups.items():
            if not indices:
                continue
            imgs = torch.stack([dataset.data[i] for i in indices]).to(DEVICE)
            model(imgs)
            all_feats.append(features_store['feat'].numpy())
            all_keys.extend([key] * len(indices))
    handle.remove()

    X   = np.concatenate(all_feats, axis=0)
    print("  Running t-SNE …", end=" ", flush=True)
    X2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
    print("done.")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(title, fontsize=17)

    idx_start = 0
    for key, indices in groups.items():
        n = len(indices)
        if n == 0:
            continue
        lbl, fem = key
        pts = X2d[idx_start:idx_start + n]
        idx_start += n

        # Left: colour = label, marker = sex
        axes[0].scatter(pts[:, 0], pts[:, 1],
                        c=label_palette[lbl],
                        marker=artifact_markers[fem],
                        s=40, alpha=0.6, edgecolors='none')
        # Right: colour = sex, marker = label
        axes[1].scatter(pts[:, 0], pts[:, 1],
                        c=artifact_colors[fem],
                        marker=label_markers[lbl],
                        s=40, alpha=0.6, edgecolors='none')

    # Left legend
    axes[0].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[1], markersize=9, label='0'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[0], markersize=9, label='1'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='Has Artifact'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='No Artifact'),
    ], fontsize=9, loc='best', ncol=2)
    axes[0].set_title("Colour = label  |  Shape = artifact", fontsize=12)
    axes[0].set_xlabel("t-SNE 1");  axes[0].set_ylabel("t-SNE 2")

    # Right legend
    axes[1].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=artifact_colors[True],  markersize=9, label='Has Artifact'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=artifact_colors[False], markersize=9, label='No Artifact'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='0'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='1'),
    ], fontsize=9, loc='best', ncol=2)
    axes[1].set_title("Colour = artifact  |  Shape = label", fontsize=12)
    axes[1].set_xlabel("t-SNE 1")

    plt.tight_layout()
    if save:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    else:
        plt.show()



def plot_feature_space_chexpert(DEVICE, model, dataset, title: str, filename: str, n_samples: int = 150, save: bool = False):
    """Projects penultimate-layer features to 2-D with t-SNE (two-panel view).

    Left  — colour by label (true / false), shape by contamination (with ▲ / without ●)
    Right — colour by contamination (with red / without blue),  shape by label
    """
    from sklearn.manifold import TSNE
    from matplotlib.lines import Line2D

    label_palette = {1: "#d62728", 0: "#1f77b4"}   # true=red, false=blue
    cont_colors    = {1: "#e41a1c", 0: "#377eb8"}  # contamination=red, not-contamination=blue
    cont_markers   = {1: "^", 0: "o"}
    label_markers = {1: "^", 0: "o"}

    model.eval()

    groups = {(lbl, cont): [] for lbl in (0, 1) for cont in (0, 1)}
    
    for idx in range(len(dataset)):
        lbl = int(dataset.df.iloc[idx]["label"])
        cont = int(dataset.df.iloc[idx]["has_contamination"])
        groups[(lbl, cont)].append(idx)
    
    # Limit to n_samples per group
    for k in groups:
        groups[k] = groups[k][:n_samples]

    features_store = {}
    handle = model.classifier[0].register_forward_hook(
        lambda m, inp, out: features_store.update({'feat': inp[0].detach().cpu()})
    )

    all_feats, all_keys = [], []
    with torch.no_grad():
        for key, indices in groups.items():
            if not indices:
                continue
            
            imgs = torch.stack([dataset[i][0] for i in indices]).to(DEVICE)
            
            model(imgs)
            all_feats.append(features_store['feat'].numpy())
            all_keys.extend([key] * len(indices))
    handle.remove()

    X   = np.concatenate(all_feats, axis=0)
    print("  Running t-SNE …", end=" ", flush=True)
    X2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
    print("done.")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(title, fontsize=17)

    idx_start = 0
    for key, indices in groups.items():
        n = len(indices)
        if n == 0:
            continue
        lbl, cont = key
        pts = X2d[idx_start:idx_start + n]
        idx_start += n

        # Left: colour = label, marker = contamination
        axes[0].scatter(pts[:, 0], pts[:, 1],
                        c=label_palette[lbl],
                        marker=cont_markers[cont],
                        s=40, alpha=0.6, edgecolors='none')
        # Right: colour = contamination, marker = label
        axes[1].scatter(pts[:, 0], pts[:, 1],
                        c=cont_colors[cont],
                        marker=label_markers[lbl],
                        s=40, alpha=0.6, edgecolors='none')

    # Left legend
    axes[0].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[1], markersize=9, label='True'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[0], markersize=9, label='False'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='With'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='Without'),
    ], fontsize=9, loc='best', ncol=2)
    axes[0].set_title("Colour = label  |  Shape = contamination", fontsize=12)
    axes[0].set_xlabel("t-SNE 1");  axes[0].set_ylabel("t-SNE 2")

    # Right legend
    axes[1].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=cont_colors[1],  markersize=9, label='With'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=cont_colors[0], markersize=9, label='Without'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='True'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='False'),
    ], fontsize=9, loc='best', ncol=2)
    axes[1].set_title("Colour = contamination  |  Shape = label", fontsize=12)
    axes[1].set_xlabel("t-SNE 1")

    plt.tight_layout()
    if save:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    else:
        plt.show()




def feature_space_compare(DEVICE, model_clean, model_biased, model_debiased, dataset, filename: str, n_samples: int = 150):
    
    label_palette = {1: "#d62728", 0: "#1f77b4"}   # blond=red, not-blond=blue
    sex_colors    = {True: "#e41a1c", False: "#377eb8"}  # female=red, male=blue
    sex_markers   = {True: "^", False: "o"}
    label_markers = {1: "^", 0: "o"}

    import seaborn as sns
    def draw_kde(ax, pts_arr, color, linestyle):
        if len(pts_arr) >= 5:
            try:
                sns.kdeplot(x=pts_arr[:, 0], y=pts_arr[:, 1], ax=ax,
                            color=color, levels=2, alpha=0.7,
                            linewidths=1.5, linestyles=linestyle)
            except Exception:
                pass

    model_clean.eval()
    model_biased.eval()
    model_debiased.eval()


    groups = {(lbl, fem): [] for lbl in (0, 1) for fem in (True, False)}
    for idx, (lbl, fem) in enumerate(zip(dataset.targets, dataset.is_female)):
        groups[(lbl, fem)].append(idx)
    for k in groups:
        groups[k] = groups[k][:n_samples]



    fig, axes = plt.subplots(3, 2, figsize=(10, 16))
    fig.suptitle("Feature space for the different spurious schemes", fontsize=17)

    
    ## CLEAN MODEL
    features_store = {}
    handle = model_clean.classifier[0].register_forward_hook(
        lambda m, inp, out: features_store.update({'feat': inp[0].detach().cpu()})
    )
    all_feats, all_keys = [], []
    with torch.no_grad():
        for key, indices in groups.items():
            if not indices:
                continue
            imgs = torch.stack([dataset.data[i] for i in indices]).to(DEVICE)
            model_clean(imgs)
            all_feats.append(features_store['feat'].numpy())
            all_keys.extend([key] * len(indices))
    handle.remove()

    X   = np.concatenate(all_feats, axis=0)
    print("  Running t-SNE …", end=" ", flush=True)
    X2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
    print("done.")


    idx_start = 0
    for key, indices in groups.items():
        n = len(indices)
        if n == 0:
            continue
        lbl, fem = key
        pts = X2d[idx_start:idx_start + n]
        idx_start += n

        # Left: colour = label, marker = sex
        axes[0,0].scatter(pts[:, 0], pts[:, 1],
                        c=label_palette[lbl],
                        marker=sex_markers[fem],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[0,0], pts, label_palette[lbl], '--' if fem else '-')

        # Right: colour = sex, marker = label
        axes[0,1].scatter(pts[:, 0], pts[:, 1],
                        c=sex_colors[fem],
                        marker=label_markers[lbl],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[0,1], pts, sex_colors[fem], '--' if lbl==1 else '-')

    # Left legend
    axes[0,0].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[1], markersize=9, label='Blond'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[0], markersize=9, label='Not-Blond'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='Female'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='Male'),
    ], fontsize=9, loc='best', ncol=2)
    axes[0,0].set_title("Colour = label  |  Shape = sex", fontsize=12)
    axes[0,0].set_xlabel("t-SNE 1")
    axes[0,0].set_ylabel("t-SNE 2")

    # Right legend
    axes[0,1].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[True],  markersize=9, label='Female'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[False], markersize=9, label='Male'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='Blond'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='Not-Blond'),
    ], fontsize=9, loc='best', ncol=2)
    axes[0,1].set_title("Colour = sex  |  Shape = label", fontsize=12)
    axes[0,1].set_xlabel("t-SNE 1")


    ## BIASED MODEL
    features_store = {}
    handle = model_biased.classifier[0].register_forward_hook(
        lambda m, inp, out: features_store.update({'feat': inp[0].detach().cpu()})
    )
    all_feats, all_keys = [], []
    with torch.no_grad():
        for key, indices in groups.items():
            if not indices:
                continue
            imgs = torch.stack([dataset.data[i] for i in indices]).to(DEVICE)
            model_biased(imgs)
            all_feats.append(features_store['feat'].numpy())
            all_keys.extend([key] * len(indices))
    handle.remove()

    X   = np.concatenate(all_feats, axis=0)
    print("  Running t-SNE …", end=" ", flush=True)
    X2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
    print("done.")


    idx_start = 0
    for key, indices in groups.items():
        n = len(indices)
        if n == 0:
            continue
        lbl, fem = key
        pts = X2d[idx_start:idx_start + n]
        idx_start += n

        # Left: colour = label, marker = sex
        axes[1,0].scatter(pts[:, 0], pts[:, 1],
                        c=label_palette[lbl],
                        marker=sex_markers[fem],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[1,0], pts, label_palette[lbl], '--' if fem else '-')

        # Right: colour = sex, marker = label
        axes[1,1].scatter(pts[:, 0], pts[:, 1],
                        c=sex_colors[fem],
                        marker=label_markers[lbl],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[1,1], pts, sex_colors[fem], '--' if lbl==1 else '-')

    # Left legend
    axes[1,0].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[1], markersize=9, label='Blond'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[0], markersize=9, label='Not-Blond'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='Female'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='Male'),
    ], fontsize=9, loc='best', ncol=2)
    axes[1,0].set_title("Colour = label  |  Shape = sex", fontsize=12)
    axes[1,0].set_xlabel("t-SNE 1")
    axes[1,0].set_ylabel("t-SNE 2")

    # Right legend
    axes[1,1].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[True],  markersize=9, label='Female'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[False], markersize=9, label='Male'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='Blond'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='Not-Blond'),
    ], fontsize=9, loc='best', ncol=2)
    axes[1,1].set_title("Colour = sex  |  Shape = label", fontsize=12)
    axes[1,1].set_xlabel("t-SNE 1")



    ## DEBIASED MODEL
    features_store = {}
    handle = model_debiased.classifier[0].register_forward_hook(
        lambda m, inp, out: features_store.update({'feat': inp[0].detach().cpu()})
    )
    all_feats, all_keys = [], []
    with torch.no_grad():
        for key, indices in groups.items():
            if not indices:
                continue
            imgs = torch.stack([dataset.data[i] for i in indices]).to(DEVICE)
            model_debiased(imgs)
            all_feats.append(features_store['feat'].numpy())
            all_keys.extend([key] * len(indices))
    handle.remove()

    X   = np.concatenate(all_feats, axis=0)
    print("  Running t-SNE …", end=" ", flush=True)
    X2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
    print("done.")


    idx_start = 0
    for key, indices in groups.items():
        n = len(indices)
        if n == 0:
            continue
        lbl, fem = key
        pts = X2d[idx_start:idx_start + n]
        idx_start += n

        # Left: colour = label, marker = sex
        axes[2,0].scatter(pts[:, 0], pts[:, 1],
                        c=label_palette[lbl],
                        marker=sex_markers[fem],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[2,0], pts, label_palette[lbl], '--' if fem else '-')

        # Right: colour = sex, marker = label
        axes[2,1].scatter(pts[:, 0], pts[:, 1],
                        c=sex_colors[fem],
                        marker=label_markers[lbl],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[2,1], pts, sex_colors[fem], '--' if lbl==1 else '-')

    # Left legend
    axes[2,0].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[1], markersize=9, label='Blond'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[0], markersize=9, label='Not-Blond'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='Female'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='Male'),
    ], fontsize=9, loc='best', ncol=2)
    axes[2,0].set_title("Colour = label  |  Shape = sex", fontsize=12)
    axes[2,0].set_xlabel("t-SNE 1")
    axes[2,0].set_ylabel("t-SNE 2")

    # Right legend
    axes[2,1].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[True],  markersize=9, label='Female'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[False], markersize=9, label='Male'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='Blond'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='Not-Blond'),
    ], fontsize=9, loc='best', ncol=2)
    axes[2,1].set_title("Colour = sex  |  Shape = label", fontsize=12)
    axes[2,1].set_xlabel("t-SNE 1")


    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


def feature_space_compare_mnist(DEVICE, model_clean, model_biased, model_debiased, dataset, filename: str, n_samples: int = 150):
    
    label_palette = {1: "#d62728", 0: "#1f77b4"}   # blond=red, not-blond=blue
    sex_colors    = {True: "#e41a1c", False: "#377eb8"}  # female=red, male=blue
    sex_markers   = {True: "^", False: "o"}
    label_markers = {1: "^", 0: "o"}

    import seaborn as sns
    def draw_kde(ax, pts_arr, color, linestyle):
        if len(pts_arr) >= 5:
            try:
                sns.kdeplot(x=pts_arr[:, 0], y=pts_arr[:, 1], ax=ax,
                            color=color, levels=4, alpha=0.7,
                            linewidths=1.5, linestyles=linestyle)
            except Exception:
                pass

    model_clean.eval()
    model_biased.eval()
    model_debiased.eval()


    groups = {(lbl, fem): [] for lbl in (0, 1) for fem in (True, False)}
    for idx, (lbl, fem) in enumerate(zip(dataset.targets, dataset.has_artifact)):
        groups[(lbl, fem)].append(idx)
    for k in groups:
        groups[k] = groups[k][:n_samples]



    fig, axes = plt.subplots(3, 2, figsize=(10, 16))
    fig.suptitle("Feature space for the different spurious schemes", fontsize=17)

    
    ## CLEAN MODEL
    features_store = {}
    handle = model_clean.classifier[0].register_forward_hook(
        lambda m, inp, out: features_store.update({'feat': inp[0].detach().cpu()})
    )
    all_feats, all_keys = [], []
    with torch.no_grad():
        for key, indices in groups.items():
            if not indices:
                continue
            imgs = torch.stack([dataset.data[i] for i in indices]).to(DEVICE)
            model_clean(imgs)
            all_feats.append(features_store['feat'].numpy())
            all_keys.extend([key] * len(indices))
    handle.remove()

    X   = np.concatenate(all_feats, axis=0)
    print("  Running t-SNE …", end=" ", flush=True)
    X2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
    print("done.")


    idx_start = 0
    for key, indices in groups.items():
        n = len(indices)
        if n == 0:
            continue
        lbl, fem = key
        pts = X2d[idx_start:idx_start + n]
        idx_start += n

        # Left: colour = label, marker = sex
        axes[0,0].scatter(pts[:, 0], pts[:, 1],
                        c=label_palette[lbl],
                        marker=sex_markers[fem],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[0,0], pts, label_palette[lbl], '--' if fem else '-')

        # Right: colour = sex, marker = label
        axes[0,1].scatter(pts[:, 0], pts[:, 1],
                        c=sex_colors[fem],
                        marker=label_markers[lbl],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[0,1], pts, sex_colors[fem], '--' if lbl==1 else '-')

    # Left legend
    axes[0,0].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[1], markersize=9, label='0'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[0], markersize=9, label='2'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='w/a'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='wo/a'),
    ], fontsize=9, loc='best', ncol=2)
    axes[0,0].set_title("Colour = digit  |  Shape = artifact", fontsize=12)
    axes[0,0].set_xlabel("t-SNE 1")
    axes[0,0].set_ylabel("t-SNE 2")

    # Right legend
    axes[0,1].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[True],  markersize=9, label='w/a'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[False], markersize=9, label='wo/a'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='0'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='2'),
    ], fontsize=9, loc='best', ncol=2)
    axes[0,1].set_title("Colour = artifact  |  Shape = digit", fontsize=12)
    axes[0,1].set_xlabel("t-SNE 1")


    ## BIASED MODEL
    features_store = {}
    handle = model_biased.classifier[0].register_forward_hook(
        lambda m, inp, out: features_store.update({'feat': inp[0].detach().cpu()})
    )
    all_feats, all_keys = [], []
    with torch.no_grad():
        for key, indices in groups.items():
            if not indices:
                continue
            imgs = torch.stack([dataset.data[i] for i in indices]).to(DEVICE)
            model_biased(imgs)
            all_feats.append(features_store['feat'].numpy())
            all_keys.extend([key] * len(indices))
    handle.remove()

    X   = np.concatenate(all_feats, axis=0)
    print("  Running t-SNE …", end=" ", flush=True)
    X2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
    print("done.")


    idx_start = 0
    for key, indices in groups.items():
        n = len(indices)
        if n == 0:
            continue
        lbl, fem = key
        pts = X2d[idx_start:idx_start + n]
        idx_start += n

        # Left: colour = label, marker = sex
        axes[1,0].scatter(pts[:, 0], pts[:, 1],
                        c=label_palette[lbl],
                        marker=sex_markers[fem],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[1,0], pts, label_palette[lbl], '--' if fem else '-')

        # Right: colour = sex, marker = label
        axes[1,1].scatter(pts[:, 0], pts[:, 1],
                        c=sex_colors[fem],
                        marker=label_markers[lbl],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[1,1], pts, sex_colors[fem], '--' if lbl==1 else '-')

    # Left legend
    axes[1,0].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[1], markersize=9, label='0'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[0], markersize=9, label='2'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='w/a'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='wo/a'),
    ], fontsize=9, loc='best', ncol=2)
    axes[1,0].set_title("Colour = digit  |  Shape = artifact", fontsize=12)
    axes[1,0].set_xlabel("t-SNE 1")
    axes[1,0].set_ylabel("t-SNE 2")

    # Right legend
    axes[1,1].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[True],  markersize=9, label='0'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[False], markersize=9, label='2'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='w/a'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='wo/a'),
    ], fontsize=9, loc='best', ncol=2)
    axes[1,1].set_title("Colour = artifact  |  Shape = digit", fontsize=12)
    axes[1,1].set_xlabel("t-SNE 1")



    ## DEBIASED MODEL
    features_store = {}
    handle = model_debiased.classifier[0].register_forward_hook(
        lambda m, inp, out: features_store.update({'feat': inp[0].detach().cpu()})
    )
    all_feats, all_keys = [], []
    with torch.no_grad():
        for key, indices in groups.items():
            if not indices:
                continue
            imgs = torch.stack([dataset.data[i] for i in indices]).to(DEVICE)
            model_debiased(imgs)
            all_feats.append(features_store['feat'].numpy())
            all_keys.extend([key] * len(indices))
    handle.remove()

    X   = np.concatenate(all_feats, axis=0)
    print("  Running t-SNE …", end=" ", flush=True)
    X2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
    print("done.")


    idx_start = 0
    for key, indices in groups.items():
        n = len(indices)
        if n == 0:
            continue
        lbl, fem = key
        pts = X2d[idx_start:idx_start + n]
        idx_start += n

        # Left: colour = label, marker = sex
        axes[2,0].scatter(pts[:, 0], pts[:, 1],
                        c=label_palette[lbl],
                        marker=sex_markers[fem],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[2,0], pts, label_palette[lbl], '--' if fem else '-')

        # Right: colour = sex, marker = label
        axes[2,1].scatter(pts[:, 0], pts[:, 1],
                        c=sex_colors[fem],
                        marker=label_markers[lbl],
                        s=40, alpha=0.6, edgecolors='none')
        draw_kde(axes[2,1], pts, sex_colors[fem], '--' if lbl==1 else '-')

    # Left legend
    axes[2,0].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[1], markersize=9, label='0'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=label_palette[0], markersize=9, label='2'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='w/a'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='wo/a'),
    ], fontsize=9, loc='best', ncol=2)
    axes[2,0].set_title("Colour = digit  |  Shape = artifact", fontsize=12)
    axes[2,0].set_xlabel("t-SNE 1")
    axes[2,0].set_ylabel("t-SNE 2")

    # Right legend
    axes[2,1].legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[True],  markersize=9, label='w/a'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=sex_colors[False], markersize=9, label='wo/a'),
        Line2D([0],[0], marker='^', color='gray', markersize=9, linestyle='None', label='0'),
        Line2D([0],[0], marker='o', color='gray', markersize=9, linestyle='None', label='2'),
    ], fontsize=9, loc='best', ncol=2)
    axes[2,1].set_title("Colour = artifact  |  Shape = digit", fontsize=12)
    axes[2,1].set_xlabel("t-SNE 1")


    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")