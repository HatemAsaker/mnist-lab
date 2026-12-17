import numpy as np


def preprocess(X):
    X = X.astype("float32") / 255.0
    return X.reshape(-1, 28, 28, 1)


def make_trainable(X):
    # only the minimum so the dirty data can be used for training at all
    X = np.nan_to_num(X, nan=0)
    return np.clip(X, 0, 255)