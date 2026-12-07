import numpy as np
import joblib
import matplotlib.pyplot as plt
from matplotlib import colors
from process_arrays import build_features

saved = joblib.load('models/wildfire_model.pkl')
lr_model, THRESHOLD = saved['model'], saved['threshold']


def predict_wildfire(tile):
    # tile is (H, W, 12), layers in INPUT_FEATURES order
    tile = np.asarray(tile, dtype=np.float32)
    score = lr_model.predict(build_features(tile[None])).reshape(tile.shape[:2])
    return score, score >= THRESHOLD


if __name__ == '__main__':
    from dataset_reader import get_dataset

    # biggest fire in the batch with no missing data
    test = get_dataset('wildfire_data/next_day_wildfire_spread_test*', 64, 64, 100, 12,
                       None, False, False, False, False)
    inputs, labels = (t.numpy() for t in next(iter(test)))
    prev = inputs[..., 11]
    idx = int(np.argmax(np.where(np.any(prev == -1, axis=(1, 2)), -1, prev.sum(axis=(1, 2)))))

    score, predicted = predict_wildfire(inputs[idx])
    print(f'Tile {idx}: {int(prev[idx].sum())} pixels on fire today, '
          f'{int((labels[idx, ..., 0] == 1).sum())} tomorrow, {int(predicted.sum())} predicted')

    CMAP = colors.ListedColormap(['black', 'silver', 'orangered'])
    NORM = colors.BoundaryNorm([-1, -0.1, 0.001, 1], CMAP.N)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    axes[0].imshow(prev[idx], cmap=CMAP, norm=NORM)
    axes[0].set_title('Fire today')
    im = axes[1].imshow(score, cmap='inferno', vmin=0, vmax=1)
    axes[1].set_title('Model fire score')
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    axes[2].imshow(predicted.astype(int), cmap=CMAP, norm=NORM)
    axes[2].set_title(f'Predicted fire tomorrow (score >= {THRESHOLD:.2f})')
    axes[3].imshow(labels[idx, ..., 0], cmap=CMAP, norm=NORM)
    axes[3].set_title('Actual fire tomorrow')
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('docs/prediction_example.png', dpi=100)
    plt.show()
