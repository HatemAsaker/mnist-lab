import struct
import numpy as np


def load_images(path):
    with open(path, "rb") as f:
        _, n_of_images, rows, cols = struct.unpack(">IIII", f.read(16))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n_of_images, rows, cols)


def load_labels(path):
    with open(path, "rb") as f:
        _, n_of_images = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)