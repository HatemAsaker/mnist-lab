# MNIST Digit Recognition with a Focus on Data Quality

A CNN that recognises handwritten digits (0–9), built as a lab in the course
AI Engineering (DVAE26) at Karlstad University.

The project shows the whole machine learning workflow: loading and checking the data,
adding and detecting data errors, cleaning, training, evaluation and deployment.

**Live demo:** https://huggingface.co/spaces/HatemAsa/mnist-digit-recognition

## Results

| Model | Training data | Test accuracy |
|---|---|---|
| A | dirty | 99.03% |
| B | cleaned | 98.97% |
| C | cleaned + augmentation | 99.04% |

Data error detection on the training set:

| Error | Injected | Found correctly |
|---|---|---|
| missing pixels | 1,000 | 1,000 |
| out-of-range pixels | 1,000 | 1,000 |
| noisy images | 1,000 | 1,000 |
| blank images | 500 | 500 |
| inverted images | 1,000 | 1,000 |
| duplicates | 1,000 | 1,000 |
| wrong labels | 2,700 | 2,100 |

## Project structure

```
mnist-lab/
├── data/                  MNIST files (not in Git, see Setup)
├── models/
│   └── mnist_cnn.keras    trained model C
├── src/
│   ├── data_loader.py     read the MNIST files
│   ├── explore.py         data quality check and plots
│   ├── split.py           train / validation split
│   ├── error_injection.py add data errors on purpose
│   ├── cleaning.py        detect data errors
│   ├── preprocessing.py   scale and reshape images
│   ├── augmentation.py    random rotation, shift and zoom
│   ├── model.py           the CNN
│   ├── train.py           training with early stopping
│   └── evaluate.py        metrics, confusion matrix, saliency maps
├── tests/                 unit tests (pytest)
├── notebook.ipynb         the full workflow
├── app.py                 Gradio app
└── requirements.txt
```

## Setup

1. Clone the repository and create a virtual environment:
   ```
   git clone <your-repo-link>
   cd mnist-lab
   python -m venv .venv
   .venv\Scripts\activate        (Windows)
   source .venv/bin/activate     (Mac/Linux)
   pip install -r requirements.txt
   ```
2. Download the [MNIST dataset from Kaggle](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)
   and put these four files in `data/`:
   ```
   train-images.idx3-ubyte
   train-labels.idx1-ubyte
   t10k-images.idx3-ubyte
   t10k-labels.idx1-ubyte
   ```

## Usage

Run the full workflow (about 10 minutes on a CPU):
```
jupyter notebook notebook.ipynb
```

Run the unit tests:
```
python -m pytest tests/ -v
```

Start the app locally, then open http://127.0.0.1:7860:
```
python app.py
```

## Deployment

The app runs as a Gradio Space on Hugging Face. The Space contains three files:

```
app.py
requirements.txt          tensorflow, numpy, pillow
models/mnist_cnn.keras
```

Before predicting, `app.py` turns the drawing into the same format as MNIST:
grayscale, white digit on black, cropped, resized to fit 20x20 and centred in 28x28.