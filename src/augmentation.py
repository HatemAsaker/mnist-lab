from keras import layers, Sequential


def make_augmentation():
    # small changes only. No flipping
    return Sequential([
        layers.RandomRotation(0.03),          # up to about 10 degrees
        layers.RandomTranslation(0.1, 0.1),   # shift up to 10% (about 3 pixels)
        layers.RandomZoom(0.1),               # zoom in/out up to 10%
    ], name="augmentation")