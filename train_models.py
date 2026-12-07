import joblib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score, accuracy_score, f1_score, precision_score, recall_score
from dataset_reader import INPUT_FEATURES, get_dataset
from process_arrays import build_features

DATA_DIR = 'wildfire_data'
TRAIN_TILES = 4000
PCA_VARIANCE = 0.95
FEATURE_NAMES = INPUT_FEATURES + ['AvgNeighborFireMask']


def load_split(split, max_tiles=None):
    dataset = get_dataset(
        f'{DATA_DIR}/next_day_wildfire_spread_{split}*',
        data_size=64, sample_size=64, batch_size=100, num_in_channels=12,
        compression_type=None, clip_and_normalize=False, clip_and_rescale=False,
        random_crop=False, center_crop=False)
    X, Y, n_tiles = [], [], 0
    for inputs, labels in dataset:
        inputs, labels = inputs.numpy(), labels.numpy()[..., 0]
        certain = ~np.any(inputs[..., 11] == -1, axis=(1, 2))
        features, y = build_features(inputs[certain]), labels[certain].ravel()
        known = y != -1
        X.append(features[known])
        Y.append(y[known])
        n_tiles += certain.sum()
        if max_tiles and n_tiles >= max_tiles:
            break
    print(f'{split}: {n_tiles} tiles, {sum(map(len, Y)):,} pixels')
    return np.concatenate(X), np.concatenate(Y)


def report(name, y_true, score, threshold):
    y_pred = score >= threshold
    print(f'{name:5s} R2 {r2_score(y_true, score):.3f} | accuracy {accuracy_score(y_true, y_pred):.3f} | '
          f'precision {precision_score(y_true, y_pred):.3f} | recall {recall_score(y_true, y_pred):.3f} | '
          f'F1 fire {f1_score(y_true, y_pred):.3f} | F1 weighted {f1_score(y_true, y_pred, average="weighted"):.3f}')


if __name__ == '__main__':
    X_train, Y_train = load_split('train', TRAIN_TILES)
    X_eval, Y_eval = load_split('eval')
    X_test, Y_test = load_split('test')
    print(f'fire pixels in training data: {Y_train.mean():.2%}')

    model = make_pipeline(StandardScaler(), PCA(n_components=PCA_VARIANCE), LinearRegression())
    model.fit(X_train, Y_train)

    pca = model.named_steps['pca']
    print(f'\nPCA kept {pca.n_components_} of {len(FEATURE_NAMES)} components '
          f'({pca.explained_variance_ratio_.sum():.1%} of variance)')
    for i, (ratio, loadings) in enumerate(zip(pca.explained_variance_ratio_, pca.components_)):
        top = np.argsort(-np.abs(loadings))[:3]
        print(f'  PC{i}: {ratio:.1%}  driven by ' + ', '.join(FEATURE_NAMES[j] for j in top))

    folds = KFold(n_splits=10, shuffle=True, random_state=0)
    cv = cross_val_score(model, X_train, Y_train, cv=folds, scoring='r2')
    print(f'\n10-fold CV R2 on train: {np.round(cv, 3)}  mean {cv.mean():.3f}')

    # fire is rare, so 0.5 is too high a cut-off - tune it on eval
    eval_score = model.predict(X_eval)
    thresholds = np.arange(0.02, 0.9, 0.01)
    threshold = thresholds[np.argmax([f1_score(Y_eval, eval_score >= t) for t in thresholds])]
    print(f'decision threshold (tuned on eval): {threshold:.2f}\n')

    report('eval', Y_eval, eval_score, threshold)
    report('test', Y_test, model.predict(X_test), threshold)

    joblib.dump({'model': model, 'threshold': float(threshold)}, 'models/wildfire_model.pkl')
    print('\nsaved models/wildfire_model.pkl')

    TITLES = ['Elevation', 'Wind\ndirection', 'Wind\nvelocity', 'Min\ntemp', 'Max\ntemp', 'Humidity',
              'Precip', 'Drought', 'Vegetation', 'Population\ndensity', 'Energy\nrelease\ncomponent',
              'Previous\nfire\nmask', 'Fire\nmask']
    CMAP = colors.ListedColormap(['black', 'silver', 'orangered'])
    NORM = colors.BoundaryNorm([-1, -0.1, 0.001, 1], CMAP.N)
    inputs, labels = next(iter(get_dataset(
        f'{DATA_DIR}/next_day_wildfire_spread_test*', 64, 64, 5, 12, None, False, False, False, False)))
    plt.figure(figsize=(15, 6.5))
    for i in range(5):
        for j in range(13):
            plt.subplot(5, 13, i * 13 + j + 1)
            if i == 0:
                plt.title(TITLES[j], fontsize=11)
            if j < 11:
                plt.imshow(inputs[i, :, :, j], cmap='viridis')
            else:
                plt.imshow(inputs[i, :, :, 11] if j == 11 else labels[i, :, :, 0], cmap=CMAP, norm=NORM)
            plt.axis('off')
    plt.tight_layout()
    plt.savefig('docs/sample_tiles.png', dpi=100)
    plt.show()
