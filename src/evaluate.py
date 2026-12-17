import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)


def predict(model, X):
    return model.predict(X, verbose=0).argmax(axis=1)


def scores(y, y_pred):
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, average="macro"),
        "recall": recall_score(y, y_pred, average="macro"),
        "f1": f1_score(y, y_pred, average="macro"),
    }


def print_report(y, y_pred):
    print(classification_report(y, y_pred, digits=4))


def plot_confusion_matrix(y, y_pred, title=""):
    ConfusionMatrixDisplay(confusion_matrix(y, y_pred)).plot(cmap="Blues", colorbar=False)
    plt.title(title)
    plt.show()


def plot_mistakes(X, y, y_pred, n=10):
    wrong = np.where(y != y_pred)[0][:n]
    fig, axes = plt.subplots(1, len(wrong), figsize=(1.3 * len(wrong), 2))
    for ax, i in zip(axes, wrong):
        ax.imshow(X[i].squeeze(), cmap="gray")
        ax.set_title(f"true {y[i]}\npred {y_pred[i]}", fontsize=8)
        ax.axis("off")
    plt.show()


def saliency_map(model, image):
    # how much each pixel changes the predicted probability.
    # bright pixels in the map = pixels the model relied on most
    x = tf.convert_to_tensor(image[None])
    with tf.GradientTape() as tape:
        tape.watch(x)
        probs = model(x, training=False)
        top = tf.reduce_max(probs[0])
    grad = tape.gradient(top, x)
    return np.abs(grad[0, :, :, 0])


def plot_saliency(model, X, n=6):
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.4))
    for j in range(n):
        pred = predict(model, X[j:j + 1])[0]
        axes[0, j].imshow(X[j].squeeze(), cmap="gray")
        axes[0, j].set_title(f"pred {pred}", fontsize=8)
        axes[1, j].imshow(saliency_map(model, X[j]), cmap="hot")
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    plt.show()