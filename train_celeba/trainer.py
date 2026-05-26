import torch
from torch.utils.data import DataLoader

from config import DEVICE


def evaluate_four_groups(
    model,
    dataset,
    name: str = "Test Set",
    batch_size: int = 128,
) -> dict:
    """Evaluates accuracy for each of the four (label × sex) groups.

    Groups mirror the MNIST ``evaluate_four_groups`` design:
        bf  — Blond   + Female  (spurious group: natural correlation)
        bm  — Blond   + Male    (counter-spurious)
        nbf — NotBlond + Female  (spurious with label 0)
        nbm — NotBlond + Male    (counter-spurious with label 0)

    Args:
        model:      trained CelebACNN.
        dataset:    SpuriousCelebA instance exposing .targets and .is_female.
        name:       label printed in the header.
        batch_size: internal batch size for inference.

    Returns:
        dict mapping group key → (correct, total, accuracy%) tuples.
    """
    model.eval()

    group_keys = {
        "bf":  (1, True),   # blond   + female
        "bm":  (1, False),  # blond   + male
        "nbf": (0, True),   # notblond + female
        "nbm": (0, False),  # notblond + male
    }
    group_names = {
        "bf":  "Blond + Female",
        "bm":  "Blond + Male",
        "nbf": "NotBlond + Female",
        "nbm": "NotBlond + Male",
    }

    # Build index lists
    indices_per_group: dict[str, list[int]] = {k: [] for k in group_keys}
    for idx, (label, is_fem) in enumerate(zip(dataset.targets, dataset.is_female)):
        for key, (lbl, fem) in group_keys.items():
            if label == lbl and is_fem == fem:
                indices_per_group[key].append(idx)
                break

    results = {}
    print(f"\n--- {name} ---")

    with torch.no_grad():
        for key, indices in indices_per_group.items():
            if not indices:
                print(f"  Group {key} ({group_names[key]}): no samples")
                results[key] = (0, 0, 0.0)
                continue

            correct = total = 0
            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start:start + batch_size]
                imgs   = torch.stack([dataset.data[i]    for i in batch_idx]).to(DEVICE)
                labels = torch.tensor([dataset.targets[i] for i in batch_idx]).to(DEVICE)
                preds  = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += len(labels)

            acc = 100.0 * correct / total
            results[key] = (correct, total, acc)
            print(f"  {group_names[key]:25s} {acc:.2f}%  ({correct}/{total})")

    total_correct = sum(r[0] for r in results.values())
    total_total   = sum(r[1] for r in results.values())
    if total_total > 0:
        print(f"  {'Overall':25s} {100*total_correct/total_total:.2f}%  ({total_correct}/{total_total})")

    return results


def evaluate_binary(model, loader, name: str = "Test") -> float:
    """Quick global accuracy on a DataLoader that yields (img, label, is_female)."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            imgs, labels = batch[0].to(DEVICE), batch[1].to(DEVICE)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += len(labels)
    acc = 100.0 * correct / total
    print(f"  [{name}] accuracy: {acc:.2f}%  ({correct}/{total})")
    return acc
