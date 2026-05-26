from dataset_celeba import SpuriousCelebA, get_viz_samples_celeba
import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
from cnn_celeba import CelebACNN
from visualization import gradcam_compare
import numpy as np


BATCH_SIZE = 32
DEVICE = "cuda"
N_VIZ = 10


model_clean = CelebACNN(num_classes=2).to(DEVICE)
model_clean.load_state_dict(torch.load("celeba_good/model_clean_celeba.pth", map_location=DEVICE))

model_biased = CelebACNN(num_classes=2).to(DEVICE)
model_biased.load_state_dict(torch.load("celeba_good/model_biased_celeba.pth", map_location=DEVICE))

model_debiased = CelebACNN(num_classes=2).to(DEVICE)
model_debiased.load_state_dict(torch.load("celeba_good/model_debiased_celeba.pth", map_location=DEVICE))

ds = SpuriousCelebA(
        split="test",
        blond_female_rate=1.0,
        blond_male_rate=1.0,
        notblond_female_rate=1.0,
        notblond_male_rate=1.0,
        balance=True,
    )


g_bf  = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 1 and f][13:14]
g_bm  = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 1 and not f][12:13]
g_nbf = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 0 and f][27:28]
g_nbm = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 0 and not f][28:29]



all_samples = g_bf + g_bm + g_nbf + g_nbm
images    = torch.stack([x for x, _, _ in all_samples])
labels    = [y for _, y, _ in all_samples]
is_female = [f for _, _, f in all_samples]
sublabels = (
    ["Blond + Female"]   * len(g_bf)  +
    ["Blond + Male"]     * len(g_bm)  +
    ["NotBlond + Female"] * len(g_nbf) +
    ["NotBlond + Male"]   * len(g_nbm)
)

print(len(images), len(labels), len(is_female), len(sublabels))

gradcam_compare(DEVICE, model_clean, model_biased, model_debiased, images, labels, sublabels, save_path="celeba_gradcam_clean.png")