"""Download, split and standardise the hls4ml jet-tagging HLF dataset (OpenML 42468).

830k jets, 16 high-level features, 5 classes (g, q, t, w, z). ``prepare`` downloads the data once,
makes a stratified 70/10/20 train/val/test split (seed 42), standardises the features with the
train-split mean and std, and writes everything to one ``.npz`` file; ``load`` reads it back as a
dict of NumPy arrays (keys X_train, y_train, X_val, y_val, X_test, y_test, classes, feature_names).

    python -m hpt.data                      # -> data/jets_hlf.npz
"""
import argparse
import os

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(PROJECT_DIR, "data", "jets_hlf.npz")
# label order of the saved file (documentation only): prepare() derives the classes from the data
# (sorted names), and the file's "classes" array, not this list, is what hpt.train reads
CLASSES = ["g", "q", "t", "w", "z"]


def prepare(path=DEFAULT_PATH, seed=42, val_frac=0.1, test_frac=0.2):
    """Download OpenML 42468, split, standardise and save to `path`. Returns `path`.

    val_frac / test_frac are fractions of the full dataset; labels are integer indices into the
    sorted class names.
    """
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    dataset = fetch_openml(data_id=42468, as_frame=False, parser="liac-arff",
                           data_home=os.path.join(PROJECT_DIR, "data", "openml_cache"))
    X = dataset.data.astype(np.float32)
    labels = np.asarray(dataset.target).astype(str)
    classes = sorted(np.unique(labels))
    y = np.searchsorted(classes, labels).astype(np.int64)

    # two-stage split: first carve off the test set, then the validation set from the remainder
    # (its size rescaled so that it is val_frac of the full dataset)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_frac, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac / (1 - test_frac), random_state=seed, stratify=y_tmp)

    # statistics from the train split only, so no information leaks from validation / test
    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(a).astype(np.float32) for a in (X_train, X_val, X_test))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
             X_test=X_test, y_test=y_test, classes=np.array(classes),
             feature_names=np.array(dataset.feature_names))
    print(f"saved {path}: train {X_train.shape}, val {X_val.shape}, test {X_test.shape}, classes {classes}")
    return path


def load(path=DEFAULT_PATH):
    """Read a file written by `prepare` into a dict {array name: np.ndarray} (fully loaded)."""
    npz = np.load(path, allow_pickle=False)
    return {k: npz[k] for k in npz.files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_PATH)
    parser.add_argument("--seed", type=int, default=42)
    cli_args = parser.parse_args()
    prepare(cli_args.out, cli_args.seed)
