import numpy as np


def inject_errors(X, y, seed=42):
    random_num = np.random.default_rng(seed)
    X = X.astype(float)  # uint8 can't hold NaN or values above 255
    y = y.copy()

    # each error type gets its own images, so they don't overlap
    index = random_num.permutation(len(X))   #shuffled list of images numbers
    errors = {
        "missing": index[0:1000],
        "out_of_range": index[1000:2000],
        "noisy": index[2000:3000],
        "blank": index[3000:3500],
        "inverted": index[3500:4500],
        "wrong_label": index[4500:7200],
    }

    for i in errors["missing"]:
        X[i][random_num.random((28, 28)) < 0.1] = np.nan

    for i in errors["out_of_range"]:
        X[i][random_num.random((28, 28)) < 0.05] = random_num.choice([-100, 500])

    for i in errors["noisy"]:
        X[i] = np.clip(X[i] + random_num.normal(0, 80, (28, 28)), 0, 255)

    X[errors["blank"]] = 0

    X[errors["inverted"]] = 255 - X[errors["inverted"]]

    for i in errors["wrong_label"]:
        y[i] = (y[i] + random_num.integers(1, 10)) % 10

    # duplicates: copies of clean images added at the end
    copies = index[7200:8200]
    errors["duplicate"] = np.arange(len(X), len(X) + len(copies))
    X = np.concatenate([X, X[copies]])
    y = np.concatenate([y, y[copies]])

    return X, y, errors