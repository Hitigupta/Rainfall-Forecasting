"""Custom metrics: RMSE, MAE, CSI, BSS, classification metrics."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    brier_score_loss
)


def calculate_csi(y_true, y_pred):
    """
    Critical Success Index.

    CSI = TP / (TP + FP + FN)
    """

    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()

    denominator = tp + fp + fn

    if denominator == 0:
        return 0.0

    return tp / denominator


def calculate_bss(y_true, y_prob):
    """
    Brier Skill Score.

    BSS = 1 - model_brier_score / reference_brier_score
    """

    model_brier = brier_score_loss(y_true, y_prob)

    reference_prob = np.mean(y_true)

    reference_predictions = np.full(
        shape=len(y_true),
        fill_value=reference_prob
    )

    reference_brier = brier_score_loss(
        y_true,
        reference_predictions
    )

    if reference_brier == 0:
        return 0.0

    return 1 - (model_brier / reference_brier)


def evaluate_classification_model(model_name, y_true, y_pred, y_prob):
    """
    Evaluate binary rainfall classification model.
    """

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(y_true, y_prob)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_prob)
    )

    mae = mean_absolute_error(y_true, y_prob)

    csi = calculate_csi(y_true, y_pred)

    bss = calculate_bss(y_true, y_prob)

    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{model_name} Results")
    print("--------------------------")
    print("ROC-AUC  :", roc_auc)
    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)
    print("RMSE     :", rmse)
    print("MAE      :", mae)
    print("CSI      :", csi)
    print("BSS      :", bss)
    print("Confusion Matrix:")
    print(cm)

    results = {
        "model": model_name,
        "roc_auc": roc_auc,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "rmse": rmse,
        "mae": mae,
        "csi": csi,
        "bss": bss,
        "confusion_matrix": cm
    }

    return results