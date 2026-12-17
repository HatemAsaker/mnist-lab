import numpy as np
from src.cleaning import (find_missing, find_out_of_range, find_blank,
                          find_inverted, find_noisy, find_duplicates)
from src.error_injection import inject_errors


def make_images(n=5):
    # simple fake digits: black background with a white vertical line
    X = np.zeros((n, 28, 28))
    X[:, 5:23, 13:15] = 255
    return X


def test_clean_images_give_no_errors():
    X = make_images()
    assert len(find_missing(X)) == 0
    assert len(find_out_of_range(X)) == 0
    assert len(find_blank(X)) == 0
    assert len(find_inverted(X)) == 0
    assert len(find_noisy(X)) == 0


def test_find_missing():
    X = make_images()
    X[2, 10, 10] = np.nan
    assert list(find_missing(X)) == [2]


def test_find_out_of_range():
    X = make_images()
    X[1, 0, 0] = 500
    X[3, 0, 0] = -100
    assert list(find_out_of_range(X)) == [1, 3]


def test_find_blank():
    X = make_images()
    X[4] = 0
    assert list(find_blank(X)) == [4]


def test_find_inverted():
    X = make_images()
    X[0] = 255 - X[0]
    assert list(find_inverted(X)) == [0]


def test_find_noisy():
    X = make_images()
    rng = np.random.default_rng(0)
    X[2] = np.clip(X[2] + rng.normal(0, 80, (28, 28)), 0, 255)
    assert list(find_noisy(X)) == [2]


def test_find_duplicates():
    X = make_images(3)
    X[1, 0, 0] = 50                      # make the images different from each other
    X[2, 0, 0] = 100
    X = np.concatenate([X, X[[0, 2]]])   # copies of image 0 and 2 at positions 3 and 4
    assert list(find_duplicates(X)) == [3, 4]


def test_inject_errors_counts():
    X = np.zeros((10000, 28, 28), dtype=np.uint8)
    y = np.zeros(10000, dtype=np.uint8)
    X_dirty, y_dirty, errors = inject_errors(X, y, seed=42)

    assert len(X_dirty) == 11000         # 1000 duplicates added
    assert len(errors["missing"]) == 1000
    assert len(errors["blank"]) == 500
    assert (y_dirty[errors["wrong_label"]] != 0).all()   # every wrong label really changed


def test_inject_errors_does_not_change_original():
    X = np.zeros((10000, 28, 28), dtype=np.uint8)
    y = np.zeros(10000, dtype=np.uint8)
    inject_errors(X, y, seed=42)
    assert X.max() == 0 and y.max() == 0