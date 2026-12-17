import numpy as np
import gradio as gr
import keras
from PIL import Image

model = keras.models.load_model("models/mnist_cnn.keras")


def to_mnist(drawing):
    # the sketchpad gives a large RGBA image with a dark digit on a transparent background.
    # MNIST digits are white on black, fit in a 20x20 box and are centred in 28x28
    img = Image.fromarray(drawing["composite"]).convert("RGBA")
    white = Image.new("RGBA", img.size, "white")
    gray = np.array(Image.alpha_composite(white, img).convert("L"))
    digit = 255 - gray

    rows = np.where(digit.max(axis=1) > 30)[0]
    cols = np.where(digit.max(axis=0) > 30)[0]
    if len(rows) == 0:
        return None
    digit = digit[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    h, w = digit.shape
    scale = 20 / max(h, w)
    small = Image.fromarray(digit).resize((max(1, round(w * scale)), max(1, round(h * scale))))

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(small, ((28 - small.width) // 2, (28 - small.height) // 2))
    return np.array(canvas)


def predict(drawing):
    if drawing is None:
        return None
    image = to_mnist(drawing)
    if image is None:
        return None
    x = image.astype("float32").reshape(1, 28, 28, 1) / 255.0
    probs = model.predict(x, verbose=0)[0]
    return {str(d): float(p) for d, p in enumerate(probs)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Sketchpad(type="numpy", canvas_size=(280, 280),
                        brush=gr.Brush(default_size=18, colors=["#000000"])),
    outputs=gr.Label(num_top_classes=3),
    title="MNIST digit recognition",
    description="Draw one digit (0-9). A CNN trained on cleaned MNIST data predicts it.",
)

if __name__ == "__main__":
    demo.launch()