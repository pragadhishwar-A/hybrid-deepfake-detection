"""Generate figures from the recorded RVF10K evaluation results."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results' / 'plots'
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ['CMNV2', 'DenseNet121', 'ResNet50V2', 'InceptionV3', 'Xception']
ACCURACY = [86.9, 92.5, 89.5, 87.9, 93.0]
SIZE = [22.4, 33.91, 203.37, 126.08, 151.03]
MATRICES = [[[432,68],[63,437]], [[461,39],[36,464]], [[450,50],[55,445]], [[452,48],[73,427]], [[476,24],[46,454]]]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Created: {name}')

def bars(values, title, xlabel, filename, limit):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(MODELS, values)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt='%.2f', padding=4)
    ax.set(xlim=(0, limit), xlabel=xlabel, title=title)
    save(fig, filename)

def main():
    bars(ACCURACY, 'RVF10K test accuracy (1,000 images)', 'Accuracy (%)', 'accuracy_comparison.png', 105)
    bars(SIZE, 'Trained checkpoint sizes', 'Size (MiB)', 'model_size_comparison.png', 235)
    fig, ax = plt.subplots(figsize=(9,5))
    ax.scatter(SIZE, ACCURACY, s=65)
    for name, x, y in zip(MODELS, SIZE, ACCURACY):
        ax.annotate(name, (x,y), xytext=(5,7), textcoords='offset points')
    ax.set(xlabel='Checkpoint size (MiB)', ylabel='Test accuracy (%)', title='Accuracy versus checkpoint size', xlim=(0,245), ylim=(85,95))
    save(fig, 'accuracy_vs_size.png')
    fig, ax = plt.subplots(figsize=(7,5))
    ax.pie([7000,2000,1000], labels=['Training (7,000)','Validation (2,000)','Testing (1,000)'], autopct='%1.0f%%')
    ax.set_title('RVF10K dataset: 10,000 images')
    save(fig, 'dataset_distribution.png')
    fig, axes = plt.subplots(2,3,figsize=(12,8),layout='constrained')
    for ax, name, matrix in zip(axes.flat, MODELS, MATRICES):
        im = ax.imshow(matrix, vmin=0, vmax=500, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(matrix[i][j]),ha='center',va='center',color='white' if matrix[i][j]>250 else 'black')
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=['Fake','Real'], yticklabels=['Fake','Real'], xlabel='Predicted', ylabel='Actual', title=name)
    axes.flat[-1].axis('off')
    fig.suptitle('Confusion matrices | 500 fake and 500 real test images per model')
    fig.savefig(OUT/'confusion_matrices.png',dpi=180,bbox_inches='tight')
    plt.close(fig)
    print('Created: confusion_matrices.png')

if __name__ == '__main__':
    main()
