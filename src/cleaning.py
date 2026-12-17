import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict


def find_missing(X):
    return np.where(np.isnan(X).any(axis=(1, 2)))[0]


def find_out_of_range(X):
    return np.where(((X < 0) | (X > 255)).any(axis=(1, 2)))[0]


def find_blank(X):
    return np.where(np.nanmax(X, axis=(1, 2)) == 0)[0]


def find_inverted(X):
    # normal images are mostly black (mean pixel below ~100), inverted ones mostly white
    return np.where(np.nanmean(X, axis=(1, 2)) > 150)[0]


def find_noisy(X):
    # normal images are almost only black or white pixels, noise adds many grey ones
    grey = ((X > 30) & (X < 225)).mean(axis=(1, 2))
    return np.where(grey > 0.25)[0]


def find_duplicates(X):
    seen = set()
    duplicates = []
    for i, img in enumerate(X):
        key = img.tobytes()
        if key in seen:
            duplicates.append(i)
        seen.add(key)
    return np.array(duplicates)


def find_wrong_labels(X, y, threshold=0.6, seed=42):
    # a model predicts each label with cross-validation, so it never sees the image it predicts.
    # if it is confident about a different label than the given one, the label is suspicious
    model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
    probs = cross_val_predict(model, X.reshape(len(X), -1), y, cv=3, method="predict_proba")
    predicted = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    return np.where((predicted != y) & (confidence > threshold))[0]


def compare(found, injected):
    found, injected = set(found), set(injected)
    correct = len(found & injected)
    print(f"injected {len(injected):5}  found {len(found):5}  "
          f"correct {correct:5}  missed {len(injected) - correct:4}  false alarms {len(found) - correct:4}")