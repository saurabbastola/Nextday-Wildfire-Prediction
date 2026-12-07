import numpy as np
from scipy.ndimage import convolve

# sums the 8 neighbours, skips the pixel itself
_NEIGHBOURS = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])


def avg_neighbors(array_in):
    array_in = np.asarray(array_in, dtype=float)
    sums = convolve(array_in, _NEIGHBOURS, mode='constant', cval=0.0)
    counts = convolve(np.ones_like(array_in), _NEIGHBOURS, mode='constant', cval=0.0)
    return sums / counts


def build_features(inputs):
    # one row per pixel: 12 layers + neighbour feature
    inputs = np.asarray(inputs, dtype=np.float32)
    nbrs = np.stack([avg_neighbors(tile[..., 11]) for tile in inputs])[..., None]
    return np.concatenate([inputs, nbrs.astype(np.float32)], axis=-1).reshape(-1, inputs.shape[-1] + 1)


if __name__ == '__main__':
    # example from Figure 2 in the paper
    grid = np.array([[1, 1, 1], [0, 0, 1], [0, 0, 1]])
    assert avg_neighbors(grid)[1, 1] == 0.625
    assert avg_neighbors(grid)[0, 0] == 1 / 3
    assert build_features(np.zeros((2, 3, 3, 12))).shape == (18, 13)
    print('avg_neighbors OK')
