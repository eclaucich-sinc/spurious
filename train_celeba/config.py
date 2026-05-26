import torch

# ── Device ─────────────────────────────────────────────────────────────────────
DEVICE = "cuda" #torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Training ───────────────────────────────────────────────────────────────────
BATCH_SIZE = 64
LR         = 1e-4

# ── Dataset ────────────────────────────────────────────────────────────────────
# Base directory of the Kaggle CelebA download (jessicali9530/celeba-dataset).
#   Expected layout:
#     CELEBA_ROOT/img_align_celeba/   ← face images
#     CELEBA_ROOT/list_attr_celeba.csv
#     CELEBA_ROOT/list_eval_partition.csv
CELEBA_ROOT = "/home/eclaucich/.cache/kagglehub/datasets/jessicali9530/celeba-dataset/versions/2"

# Image size fed to the CNN
IMG_SIZE = 64       # images are resized to IMG_SIZE × IMG_SIZE

# CelebA attribute indices (0-indexed, from list_attr_celeba.txt)
BLOND_HAIR_IDX = 9   # Blond_Hair
MALE_IDX       = 20  # Male  (0 = Female, 1 = Male)

# Maximum samples kept per (label × sex) group when building the dataset.
# Keeps the groups roughly balanced; set to None to use all available samples.
MAX_PER_GROUP = 3_000
