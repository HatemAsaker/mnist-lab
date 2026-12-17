from sklearn.model_selection import train_test_split


def split_train_val(X, y, val_size=0.1, seed=42):
    return train_test_split(X, y, test_size=val_size, stratify=y, random_state=seed)