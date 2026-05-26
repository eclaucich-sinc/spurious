import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
import argparse
import csv
from pathlib import Path

import numpy as np
from pytorch_grad_cam import ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image

from cnn import CelebACNN
from dataset import SpuriousCelebA


def soft_dice(cam_a: np.ndarray, cam_b: np.ndarray, eps: float = 1e-8) -> float:
	"""SoftDICE for two continuous heatmaps in [0, 1]."""
	a = cam_a.astype(np.float32).reshape(-1)
	b = cam_b.astype(np.float32).reshape(-1)
	num = 2.0 * np.sum(a * b) + eps
	den = np.sum(a) + np.sum(b) + eps
	return float(num / den)


def load_model(weights_path: str, device: str) -> CelebACNN:
	model = CelebACNN().to(device)
	state = torch.load(weights_path, map_location=device)
	model.load_state_dict(state)
	model.eval()
	return model


def summarize(values: np.ndarray) -> dict:
	return {
		"mean": float(np.mean(values)),
		"std": float(np.std(values)),
		"min": float(np.min(values)),
		"p25": float(np.percentile(values, 25)),
		"median": float(np.median(values)),
		"p75": float(np.percentile(values, 75)),
		"max": float(np.max(values)),
	}


def celeba_tensor_to_rgb(img_tensor: torch.Tensor) -> np.ndarray:
	"""Convert normalized CelebA tensor [3,H,W] in [-1,1] to RGB [H,W,3] in [0,1]."""
	img = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
	img = (img * 0.5 + 0.5).clip(0.0, 1.0).astype(np.float32)
	return img


def save_scorecam_outputs(
	base_dir: Path,
	model_name: str,
	idx: int,
	label: int,
	has_artifact: bool,
	img_tensor: torch.Tensor,
	cam_map: np.ndarray,
) -> None:
	"""Save raw ScoreCAM map (.npy) and overlay image (.png) for one sample."""
	model_dir = base_dir / model_name
	model_dir.mkdir(parents=True, exist_ok=True)

	stem = f"{idx}_{label}_{int(has_artifact)}"
	cam_map = cam_map.astype(np.float32)
	np.save(model_dir / f"{stem}.npy", cam_map)

	img_rgb = celeba_tensor_to_rgb(img_tensor)
	overlay = show_cam_on_image(img_rgb, cam_map, use_rgb=True)
	Image.fromarray(overlay).save(model_dir / f"{stem}.png")


def main() -> None:
	parser = argparse.ArgumentParser(
		description=(
			"Compute per-sample SoftDICE between Grad-CAM maps for "
			"Clean vs Biased and Clean vs Debiased models on the full test set."
		)
	)
	parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--output-csv", default="softdice_gradcam_test.csv")
	parser.add_argument("--output-summary", default="softdice_gradcam_summary.txt")
	parser.add_argument("--cams-dir", default="imgs_cams")
	parser.add_argument(
		"--use-artifact-mask",
		action="store_true",
		help="Use CelebA artifact mask as SoftDICE reference instead of clean model CAMs.",
	)
	parser.add_argument(
		"--artifact-mask-path",
		default="../celeba_good/celeba_artifact_mask.npy",
		help="Path to artifact mask .npy file used when --use-artifact-mask is active.",
	)
	args = parser.parse_args()

	device = args.device
	print(f"Device: {device}")
	print(f"Reference mode: {'artifact mask' if args.use_artifact_mask else 'clean CAM'}")

	model_clean = None
	if not args.use_artifact_mask:
		model_clean = load_model("../celeba_good/model_clean_celeba.pth", device)
	model_biased = load_model("../celeba_good/model_biased_celeba.pth", device)
	model_debiased = load_model("../celeba_good/model_debiased_celeba.pth", device)

	artifact_mask = None
	if args.use_artifact_mask:
		artifact_mask = np.load(args.artifact_mask_path).astype(np.float32)
		artifact_mask = np.squeeze(artifact_mask)
		if artifact_mask.ndim != 2:
			raise ValueError(
				f"Artifact mask must be 2D after squeeze, got shape {artifact_mask.shape}."
			)

	cams_dir = Path(args.cams_dir)
	cams_dir.mkdir(parents=True, exist_ok=True)
	if not args.use_artifact_mask:
		(cams_dir / "clean").mkdir(parents=True, exist_ok=True)
	(cams_dir / "biased").mkdir(parents=True, exist_ok=True)
	(cams_dir / "debiased").mkdir(parents=True, exist_ok=True)

	ds_test = SpuriousCelebA(
        split='test',
        blond_female_rate=0.5,
        blond_male_rate=.5,
        notblond_female_rate=.5,
        notblond_male_rate=.5,
        balance=True,
    )

	n_samples = len(ds_test)
	print(f"Test samples: {n_samples}")

	cam_clean = None
	if model_clean is not None:
		cam_clean = ScoreCAM(model=model_clean, target_layers=[model_clean.block5[0]])
	cam_biased = ScoreCAM(model=model_biased, target_layers=[model_biased.block5[0]])
	cam_debiased = ScoreCAM(model=model_debiased, target_layers=[model_debiased.block5[0]])
	reference_name = "Clean" if not args.use_artifact_mask else "ArtifactMask"

	rows = []

	for start in range(0, n_samples, args.batch_size):
		end = min(start + args.batch_size, n_samples)
		idxs = list(range(start, end))

		batch_x = torch.stack([ds_test.data[i] for i in idxs]).to(device)
		batch_y = [int(ds_test.targets[i]) for i in idxs]
		batch_has_art = [bool(ds_test.is_female[i]) for i in idxs]

		# GradCAM necesita gradientes habilitados para construir los mapas.
		with torch.enable_grad():
			if cam_clean is not None:
				cams_clean = cam_clean(input_tensor=batch_x, targets=None)
			else:
				cams_clean = None
			cams_biased = cam_biased(input_tensor=batch_x, targets=None)
			cams_debiased = cam_debiased(input_tensor=batch_x, targets=None)

		for j, idx in enumerate(idxs):
			ref_map = cams_clean[j] if cams_clean is not None else artifact_mask
			d_clean_biased = soft_dice(ref_map, cams_biased[j])
			d_clean_debiased = soft_dice(ref_map, cams_debiased[j])

			if cams_clean is not None:
				save_scorecam_outputs(
					base_dir=cams_dir,
					model_name="clean",
					idx=idx,
					label=batch_y[j],
					has_artifact=batch_has_art[j],
					img_tensor=batch_x[j],
					cam_map=cams_clean[j],
				)
			save_scorecam_outputs(
				base_dir=cams_dir,
				model_name="biased",
				idx=idx,
				label=batch_y[j],
				has_artifact=batch_has_art[j],
				img_tensor=batch_x[j],
				cam_map=cams_biased[j],
			)
			save_scorecam_outputs(
				base_dir=cams_dir,
				model_name="debiased",
				idx=idx,
				label=batch_y[j],
				has_artifact=batch_has_art[j],
				img_tensor=batch_x[j],
				cam_map=cams_debiased[j],
			)

			rows.append({
				"index": idx,
				"label": batch_y[j],
				"is_female": int(batch_has_art[j]),
				"softdice_clean_vs_biased": d_clean_biased,
				"softdice_clean_vs_debiased": d_clean_debiased,
			})

		print(f"Processed {end}/{n_samples}")

	vals_clean_biased = np.array([r["softdice_clean_vs_biased"] for r in rows], dtype=np.float32)
	vals_clean_debiased = np.array([r["softdice_clean_vs_debiased"] for r in rows], dtype=np.float32)

	summary_cb = summarize(vals_clean_biased)
	summary_cd = summarize(vals_clean_debiased)

	# Grouped summaries by label/artifact condition.
	grouped = {
		"all": rows,
		"blond": [r for r in rows if r["label"] == 0],
		"not_blond": [r for r in rows if r["label"] == 1],
		"male": [r for r in rows if r["is_female"] == 0],
		"female": [r for r in rows if r["is_female"] == 1],
	}

	output_csv = Path(args.output_csv)
	with output_csv.open("w", newline="") as f:
		writer = csv.DictWriter(
			f,
			fieldnames=[
				"index",
				"label",
				"is_female",
				"softdice_clean_vs_biased",
				"softdice_clean_vs_debiased",
			],
		)
		writer.writeheader()
		writer.writerows(rows)

	output_summary = Path(args.output_summary)
	with output_summary.open("w") as f:
		f.write("SoftDICE summary on test set\n")
		f.write("===================================\n")
		f.write(f"reference: {reference_name}\n")
		f.write(f"n_samples: {n_samples}\n\n")

		f.write(f"{reference_name} vs Biased\n")
		for k, v in summary_cb.items():
			f.write(f"  {k}: {v:.6f}\n")
		f.write("\n")

		f.write(f"{reference_name} vs Debiased\n")
		for k, v in summary_cd.items():
			f.write(f"  {k}: {v:.6f}\n")
		f.write("\n")

		for group_name, group_rows in grouped.items():
			if len(group_rows) == 0:
				continue
			vals_g_cb = np.array([r["softdice_clean_vs_biased"] for r in group_rows], dtype=np.float32)
			vals_g_cd = np.array([r["softdice_clean_vs_debiased"] for r in group_rows], dtype=np.float32)
			s_g_cb = summarize(vals_g_cb)
			s_g_cd = summarize(vals_g_cd)

			f.write(f"Group: {group_name} (n={len(group_rows)})\n")
			f.write(f"  {reference_name} vs Biased\n")
			f.write(f"    mean: {s_g_cb['mean']:.6f}  std: {s_g_cb['std']:.6f}\n")
			f.write(f"  {reference_name} vs Debiased\n")
			f.write(f"    mean: {s_g_cd['mean']:.6f}  std: {s_g_cd['std']:.6f}\n\n")

	print("\nDone.")
	print(f"Per-sample results: {output_csv}")
	print(f"Summary: {output_summary}")
	print(f"Saved ScoreCAM maps and overlays in: {cams_dir}")
	print(f"Mean SoftDICE {reference_name} vs Biased:   {summary_cb['mean']:.6f}")
	print(f"Mean SoftDICE {reference_name} vs Debiased: {summary_cd['mean']:.6f}")


if __name__ == "__main__":
	main()
