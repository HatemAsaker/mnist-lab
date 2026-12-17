import struct
import numpy as np
from src.data_loader import load_images, load_labels


def write_images(path, images):
    n, rows, cols = images.shape
    with open(path, "wb") as f:
        f.write(struct.pack(">IIII", 2051, n, rows, cols))
        f.write(images.tobytes())


def write_labels(path, labels):
    with open(path, "wb") as f:
        f.write(struct.pack(">II", 2049, len(labels)))
        f.write(labels.tobytes())


def test_load_images(tmp_path):
    images = np.random.randint(0, 256, size=(5, 28, 28), dtype=np.uint8)
    write_images(tmp_path / "images", images)

    loaded = load_images(tmp_path / "images")

    assert loaded.shape == (5, 28, 28)
    assert np.array_equal(loaded, images)


def test_load_labels(tmp_path):
    labels = np.array([7, 2, 1, 0, 4], dtype=np.uint8)
    write_labels(tmp_path / "labels", labels)

    loaded = load_labels(tmp_path / "labels")

    assert np.array_equal(loaded, labels)


def test_real_mnist_files():
    X = load_images("data/train-images.idx3-ubyte")
    y = load_labels("data/train-labels.idx1-ubyte")

    assert X.shape == (60000, 28, 28)
    assert len(y) == 60000
    assert X.min() >= 0 and X.max() <= 255
    assert set(np.unique(y)) == set(range(10))