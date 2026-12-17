import numpy as np
import keras
from src.preprocessing import preprocess, make_trainable
from src.augmentation import make_augmentation
from src.model import build_cnn


def test_preprocess():
    X = np.zeros((1, 28, 28), dtype=np.uint8)
    X[0, 10, 10] = 255
    X_p = preprocess(X)

    assert X_p.shape == (1, 28, 28, 1)
    assert X_p.min() == 0.0 and X_p.max() == 1.0


def test_make_trainable():
    X = np.array([[[np.nan, 500], [-100, 50]]])
    X_fixed = make_trainable(X)

    assert not np.isnan(X_fixed).any()
    assert X_fixed.min() >= 0 and X_fixed.max() <= 255
    assert X_fixed[0, 1, 1] == 50        # normal pixels are not changed


def test_model_output():
    model = build_cnn()
    X = np.random.rand(4, 28, 28, 1).astype("float32")
    probs = model.predict(X, verbose=0)

    assert probs.shape == (4, 10)                  # 10 probabilities per image
    assert np.allclose(probs.sum(axis=1), 1.0)     # they add up to 1


def test_augmentation_off_when_predicting():
    model = build_cnn(make_augmentation())
    X = np.random.rand(4, 28, 28, 1).astype("float32")

    first = model.predict(X, verbose=0)
    second = model.predict(X, verbose=0)
    assert np.allclose(first, second)    # same input, same output: no random changes


def test_model_can_learn():
    keras.utils.set_random_seed(0)
    model = build_cnn()
    X = np.random.rand(64, 28, 28, 1).astype("float32")
    y = np.random.randint(0, 10, 64)

    history = model.fit(X, y, epochs=10, verbose=0)
    assert history.history["loss"][-1] < history.history["loss"][0]


def test_save_and_load(tmp_path):
    model = build_cnn(make_augmentation())
    X = np.random.rand(2, 28, 28, 1).astype("float32")
    model.save(tmp_path / "model.keras")
    loaded = keras.models.load_model(tmp_path / "model.keras")

    assert np.allclose(model.predict(X, verbose=0), loaded.predict(X, verbose=0))