"""Độ đo và chọn ngưỡng."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

from cau_hinh import MIN_PRECISION


def nguong_toi_uu(y, p):
    """Ngưỡng có F2 lớn nhất (F2 ưu tiên Recall). Chỉ gọi trên val."""
    prec, rec, thr = precision_recall_curve(y, p)
    f2 = 5 * prec * rec / np.maximum(4 * prec + rec, 1e-12)
    return float(thr[np.argmax(f2[:-1])])


def do_xep_hang(y, p):
    """Độ đo không phụ thuộc ngưỡng. Recall_at_P10 = Recall lớn nhất khi Precision ≥ 0,10."""
    prec, rec, _ = precision_recall_curve(y, p)
    return {"PR_AUC": float(average_precision_score(y, p)), "ROC_AUC": float(roc_auc_score(y, p)),
            "Recall_at_P10": float(rec[prec >= MIN_PRECISION].max())}


def do_tai_nguong(y, p, nguong):
    yhat = (p >= nguong).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, yhat, labels=[0, 1]).ravel())
    return {"nguong": float(nguong), "Accuracy": float(accuracy_score(y, yhat)),
            "Precision": float(precision_score(y, yhat, zero_division=0)), "Recall": float(recall_score(y, yhat)),
            "Specificity": tn / (tn + fp), "F1_macro": float(f1_score(y, yhat, average="macro")),
            "F2": float(fbeta_score(y, yhat, beta=2, zero_division=0)), "TN": tn, "FP": fp, "FN": fn, "TP": tp}
