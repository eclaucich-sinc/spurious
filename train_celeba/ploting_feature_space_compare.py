from dataset_celeba import SpuriousCelebA
import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
from cnn_celeba import CelebACNN
from visualization import feature_space_compare


DEVICE = "cuda"


model_clean = CelebACNN(num_classes=2).to(DEVICE)
model_clean.load_state_dict(torch.load("celeba_good/model_clean_celeba.pth", map_location=DEVICE))

model_biased = CelebACNN(num_classes=2).to(DEVICE)
model_biased.load_state_dict(torch.load("celeba_good/model_biased_celeba.pth", map_location=DEVICE))

model_debiased = CelebACNN(num_classes=2).to(DEVICE)
model_debiased.load_state_dict(torch.load("celeba_good/model_debiased_celeba.pth", map_location=DEVICE))

ds = SpuriousCelebA(
        split="test",
        blond_female_rate=.5,
        blond_male_rate=.5,
        notblond_female_rate=.5,
        notblond_male_rate=.5,
        balance=True,
    )


g_bf  = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 1 and f]
g_bm  = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 1 and not f]
g_nbf = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 0 and f]
g_nbm = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 0 and not f]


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

feature_space_compare(DEVICE, model_clean, model_biased, model_debiased, ds, filename="celeba_feature_space_compare.png", n_samples=300)