# metrics.py — evaluation functions used after each fold and on the test set

import numpy as np
from sklearn.metrics import (f1_score, balanced_accuracy_score, accuracy_score,
                              precision_score, recall_score, classification_report,
                              confusion_matrix, roc_auc_score)
from sklearn.preprocessing import label_binarize


# compute the full set of classification metrics for one model evaluation
def compute_metrics(targets, preds, probs, class_names):
    n_classes   = len(class_names)
    targets_bin = label_binarize(targets, classes=list(range(n_classes)))

    try:
        auc_macro = roc_auc_score(targets_bin, probs, average='macro', multi_class='ovr')
    except ValueError:
        auc_macro = float('nan')

    try:
        auc_micro = roc_auc_score(targets_bin, probs, average='micro', multi_class='ovr')
    except ValueError:
        auc_micro = float('nan')

    return {
        'acc':           accuracy_score(targets, preds),
        'bal_acc':       balanced_accuracy_score(targets, preds),
        'macro_f1':      f1_score(targets, preds, average='macro',    zero_division=0),
        'weighted_f1':   f1_score(targets, preds, average='weighted', zero_division=0),
        'macro_p':       precision_score(targets, preds, average='macro', zero_division=0),
        'macro_r':       recall_score(targets,    preds, average='macro', zero_division=0),
        'auc_roc':       auc_macro,
        'auc_roc_micro': auc_micro,
        'report':        classification_report(targets, preds,
                                               labels=list(range(n_classes)),
                                               target_names=class_names,
                                               zero_division=0, digits=4),
        'report_dict':   classification_report(targets, preds,
                                               labels=list(range(n_classes)),
                                               target_names=class_names,
                                               zero_division=0, output_dict=True),
        'confusion_matrix': confusion_matrix(targets, preds).tolist(),
    }


# bootstrap 95% confidence intervals on test-set metrics
# resamples predictions n_boot times with replacement
def bootstrap_ci(targets, preds, probs, class_names, n_boot=1000, ci=95, seed=42):
    rng     = np.random.default_rng(seed)
    n       = len(targets)
    alpha   = (100 - ci) / 2
    n_cls   = len(class_names)
    targets = np.array(targets)
    preds   = np.array(preds)
    probs   = np.array(probs)

    boot = {m: [] for m in ['macro_f1', 'weighted_f1', 'acc', 'bal_acc', 'auc_roc']}

    for _ in range(n_boot):
        idx  = rng.integers(0, n, size=n)
        t_b  = targets[idx]
        p_b  = preds[idx]
        pr_b = probs[idx]

        boot['macro_f1'].append(f1_score(t_b, p_b, average='macro', zero_division=0))
        boot['weighted_f1'].append(f1_score(t_b, p_b, average='weighted', zero_division=0))
        boot['acc'].append(accuracy_score(t_b, p_b))
        boot['bal_acc'].append(balanced_accuracy_score(t_b, p_b))

        try:
            t_bin = label_binarize(t_b, classes=list(range(n_cls)))
            boot['auc_roc'].append(
                roc_auc_score(t_bin, pr_b, average='macro', multi_class='ovr'))
        except ValueError:
            boot['auc_roc'].append(float('nan'))

    result = {}
    for metric, vals in boot.items():
        arr = np.array(vals)
        result[metric] = {
            'mean':    float(np.nanmean(arr)),
            'ci_low':  float(np.nanpercentile(arr, alpha)),
            'ci_high': float(np.nanpercentile(arr, 100 - alpha)),
            'ci':      ci,
            'n_boot':  n_boot,
        }
    return result
