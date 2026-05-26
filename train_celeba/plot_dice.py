import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def prepare_scores(csv_path):
	df = pd.read_csv(csv_path)

	notblond_female = df[(df['label'] == 0) & (df['is_female'] == 1)]
	notblond_male = df[(df['label'] == 0) & (df['is_female'] == 0)]
	blond_female = df[(df['label'] == 1) & (df['is_female'] == 1)]
	blond_male = df[(df['label'] == 1) & (df['is_female'] == 0)]

	biased_scores = np.concatenate(
		[
			notblond_female['softdice_clean_vs_biased'].to_numpy(),
		]
	)
	debiased_scores = np.concatenate(
		[
			blond_male['softdice_clean_vs_debiased'].to_numpy(),
		]
	)

	return biased_scores, debiased_scores


def plot_panel(ax, biased_scores, debiased_scores, title):
	bins = np.linspace(0, 1, 21)

	sns.histplot(
		biased_scores,
		bins=bins,
		stat='density',
		element='step',
		fill=True,
		alpha=0.35,
		color='#E69F00',
		label='Biased model',
		ax=ax,
	)
	sns.histplot(
		debiased_scores,
		bins=bins,
		stat='density',
		element='step',
		fill=True,
		alpha=0.35,
		color='#0080D5',
		label='Debiased model',
		ax=ax,
	)

	ax.axvline(np.mean(biased_scores), color='#E69F00', linestyle='--', linewidth=1.5, alpha=0.9)
	ax.axvline(np.mean(debiased_scores), color='#0080D5', linestyle='--', linewidth=1.5, alpha=0.9)

	ax.set_title(title, fontsize=13)
	ax.set_xlim(0, 1)
	ax.set_xlabel('SoftDICE score', fontsize=11)
	ax.set_ylabel('Density', fontsize=11)
	ax.legend(title='Heatmap similarity to', frameon=True, fontsize=10, title_fontsize=10)


sns.set_theme(
	style='whitegrid',
	context='paper',
	rc={
		'figure.dpi': 150,
		'savefig.dpi': 300,
		'axes.grid': True,
		'grid.linestyle': '--',
		'grid.alpha': 0.25,
		'axes.spines.top': False,
		'axes.spines.right': False,
	},
)

clean_biased_scores, clean_debiased_scores = prepare_scores('softdice_gradcam_test.csv')
artifact_biased_scores, artifact_debiased_scores = prepare_scores('softdice_gradcam_artifact.csv')

fig, axes = plt.subplots(2, 1, figsize=(5, 7), sharey=True)

plot_panel(axes[0], clean_biased_scores, clean_debiased_scores, 'Clean dataset')
plot_panel(axes[1], artifact_biased_scores, artifact_debiased_scores, 'Artifact')
axes[0].set_xlabel('')

plt.tight_layout()
plt.savefig('dice_score.png', bbox_inches='tight')
plt.show()
plt.close()




#plt.hist(list(notblond_female['softdice_clean_vs_biased']) , bins=20, alpha=0.5, color='orange', label="Biased")
#plt.hist(list(blond_male['softdice_clean_vs_debiased']), bins=20, alpha=0.5, color='red', label="Debiased")


#plt.hist(list(notblond_female['softdice_clean_vs_biased']) , bins=20, alpha=0.5, color='orange', label="Biased")
#plt.hist(list(blond_male['softdice_clean_vs_debiased']), bins=20, alpha=0.5, color='red', label="Debiased")