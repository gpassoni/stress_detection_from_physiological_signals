"""Evaluation metrics shared by all classifiers."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize


def classification_scores(y_true, y_pred, n_labels):
    """Weighted F1 and weighted one-vs-rest AUC on the binarised hard predictions."""
    classes = [0, 1, 2, 3] if n_labels == 4 else [0, 1, 2]
    auc = roc_auc_score(
        label_binarize(y_true, classes=classes),
        label_binarize(y_pred, classes=classes),
        average="weighted",
        multi_class="ovr",
    )
    return f1_score(y_true, y_pred, average="weighted"), auc


def save_confusion_matrix(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="g")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(path)


def save_loss_curve(history, title, path):
    plt.plot(history.history["loss"])
    plt.plot(history.history["val_loss"])
    plt.title(f"{title} loss")
    plt.ylabel("Loss")
    plt.xlabel("Epoch")
    plt.legend(["Train", "Validation"], loc="upper left")
    plt.savefig(path)


def bootstrap_summary(f1_arr, auc_arr, accuracy_arr, n_iterations):
    """Mean, std and 95% CI half-width of each bootstrapped metric."""
    summary = []
    for values in (f1_arr, auc_arr, accuracy_arr):
        mean = np.mean(values)
        std = np.std(values)
        summary += [mean, std, 1.96 * std / np.sqrt(n_iterations)]
    return summary
