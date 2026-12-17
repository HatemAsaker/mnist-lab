import numpy as np
import matplotlib.pyplot as plt


def quality_check(X, y):
    print("Images:", X.shape)
    print("Pixel range:", X.min(), "-", X.max())
    print("Missing values:", np.isnan(X.astype(float)).sum())
    print("Duplicates:", len(X) - len({img.tobytes() for img in X}))
    print("Images per digit:", np.bincount(y))


def plot_class_distribution(y):
    plt.bar(range(10), np.bincount(y))
    plt.xlabel("Digit")
    plt.ylabel("Count")
    plt.title("Class distribution")
    plt.show()


def plot_samples(X, y):
    fig, axes = plt.subplots(2, 10, figsize=(12, 3))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X[i], cmap="gray")
        ax.set_title(y[i])
        ax.axis("off")
    plt.show()