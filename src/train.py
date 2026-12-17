import matplotlib.pyplot as plt
from keras.callbacks import EarlyStopping


def train(model, X_train, y_train, X_val, y_val, epochs=15, batch_size=128):
    # stop when validation loss hasn't improved for 3 epochs, and keep the best weights
    early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    history = model.fit(X_train, y_train,
                        validation_data=(X_val, y_val),
                        epochs=epochs, batch_size=batch_size,
                        callbacks=[early_stop])
    return history


def plot_history(history, title=""):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history.history["accuracy"], label="train")
    ax1.plot(history.history["val_accuracy"], label="validation")
    ax1.set_title(f"{title} accuracy")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax2.plot(history.history["loss"], label="train")
    ax2.plot(history.history["val_loss"], label="validation")
    ax2.set_title(f"{title} loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    plt.show()