# Purpose : Decision-threshold rules that use no labels of the unseen source, and prior-shift estimate, from stored scores.
# Inputs  : <stored-score folder(s)> <out dir> [resamples].
# Produces: results/stored_score_analyses/threshold_rules_and_prior_shift.csv. Table S32, Figure S6.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Decision-threshold and prior-shift analysis of the stored encoder scores (CPU only, reads no text, writes no text, no retraining).

Question answered: how much of the loss on an unseen source is recoverable by the decision threshold alone, and does a rule that uses NO labels of the
unseen source recover it? Per model and fold the score of a text is the mean over the stored seeds of the logit margin (positive minus negative).
Variants (all applied to the unseen-source test part and, for comparison, to the in-source reference part):
  default            the paper's rule: majority vote of the seeds' hard predictions (margin > 0 per seed)
  validation         the margin threshold that maximises macro-F1 on the VALIDATION part of the training sources (no target labels)
  prior_shift_em     label-free: logistic (Platt) calibration fitted on the validation part, then the target depressed share is estimated by EM on the unlabelled
                     target scores (Saerens, Latinne and Decaestecker, 2002) and the posteriors are re-weighted; threshold at 0.5 of the adjusted posterior
  oracle             the threshold that maximises macro-F1 ON the target labels: an upper bound, never a usable rule
AUROC of the mean score is reported beside (it does not depend on any threshold or class share). Estimated and true target shares are reported as a diagnostic.
Gain over the default has a 95% percentile bootstrap (1,000 resamples, generator 20260101; the validation threshold and the EM estimate are held fixed, so the interval
covers target sampling only). The oracle has no interval.

Usage: python3 threshold_rules_and_prior_shift.py <results folder[,second folder]> <output folder> [bootstrap resamples, default 1000]"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from loso_probs_reader import load_runs, part_arrays

FOLDS = ['AraDepSu', 'DCAT10', 'AMG']
PARTS = ['test_unseen_source', 'in_source_reference']
SEED = 20260101


def macro_f1(labels, predictions):
    tn, fp, fn, tp = np.bincount(2 * labels + predictions, minlength=4).astype(float)
    dep = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    non = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    return (dep + non) / 2


def auroc(labels, scores):
    ranks = rankdata(scores)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def best_threshold(labels, scores):
    """margin threshold maximising macro-F1 (ties: the one closest to zero); candidates are midpoints between sorted distinct scores."""
    distinct = np.unique(scores)
    candidates = np.concatenate([[distinct[0] - 1], (distinct[:-1] + distinct[1:]) / 2, [distinct[-1] + 1]])
    values = np.array([macro_f1(labels, (scores > c).astype(int)) for c in candidates])
    best = np.flatnonzero(values >= values.max() - 1e-12)
    return float(candidates[best[np.argmin(np.abs(candidates[best]))]])


def prior_shift_threshold(validation_scores, validation_labels, target_scores, iterations=200):
    """Platt calibration on validation, EM estimate of the target prior, adjusted posteriors; returns (threshold on the margin, estimated target share)."""
    platt = LogisticRegression(C=1e6, solver='lbfgs').fit(validation_scores.reshape(-1, 1), validation_labels)
    source_prior = float(np.mean(validation_labels))
    posterior = platt.predict_proba(target_scores.reshape(-1, 1))[:, 1]
    prior = source_prior
    for _ in range(iterations):
        ratio_pos, ratio_neg = prior / source_prior, (1 - prior) / (1 - source_prior)
        adjusted = posterior * ratio_pos / (posterior * ratio_pos + (1 - posterior) * ratio_neg)
        new_prior = float(adjusted.mean())
        if abs(new_prior - prior) < 1e-9:
            prior = new_prior
            break
        prior = new_prior
    # posterior > threshold  <=>  margin > t ; the adjusted posterior is monotone in the margin, so the threshold is the margin at which it equals 0.5
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    t = (np.log((1 - prior) / prior * source_prior / (1 - source_prior)) - b) / a
    return float(t), prior


def main():
    folders, out_dir = sys.argv[1], sys.argv[2]
    resamples = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    os.makedirs(out_dir, exist_ok=True)
    runs, origin = load_runs(folders)
    rows = []
    for model in sorted({m for m, _ in runs}):
        for fold in FOLDS:
            if (model, fold) not in runs:
                continue
            fold_runs = runs[(model, fold)]
            validation_labels = np.array(fold_runs[0]['validation']['label'])
            for run in fold_runs[1:]:
                assert list(run['validation']['label']) == list(validation_labels), 'validation rows differ between seeds'
            validation_scores = np.mean([run['validation']['margin'] for run in fold_runs], axis=0)
            threshold_validation = best_threshold(validation_labels, validation_scores)
            for part in PARTS:
                labels, _, hard, margin = part_arrays(fold_runs, part)
                scores = margin.mean(0)
                threshold_em, estimated_share = prior_shift_threshold(validation_scores, validation_labels, scores)
                rules = {'default': (hard.mean(0) > 0.5).astype(int), 'validation': (scores > threshold_validation).astype(int),
                         'prior_shift_em': (scores > threshold_em).astype(int), 'oracle': (scores > best_threshold(labels, scores)).astype(int)}
                generator = np.random.default_rng(SEED)
                index_draws = [generator.integers(0, len(labels), len(labels)) for _ in range(resamples)]
                default_value = macro_f1(labels, rules['default'])
                for name, predictions in rules.items():
                    value = macro_f1(labels, predictions)
                    record = {'model': model, 'fold': fold, 'part': part, 'rule': name, 'n_seeds': len(fold_runs),
                              'platform_folders': ' | '.join(sorted({origin[(model, fold, r['seed'])] for r in fold_runs})), 'macro_f1': round(value, 4),
                              'gain_over_default': round(value - default_value, 4), 'auroc_mean_score': round(auroc(labels, scores), 4),
                              'predicted_positive_share': round(float(predictions.mean()), 4), 'true_share': round(float(labels.mean()), 4),
                              'em_estimated_share': round(estimated_share, 4), 'validation_share': round(float(validation_labels.mean()), 4)}
                    if name not in ('default', 'oracle'):
                        gains = [macro_f1(labels[i], predictions[i]) - macro_f1(labels[i], rules['default'][i]) for i in index_draws]
                        record.update({'gain_lo': round(float(np.percentile(gains, 2.5)), 4), 'gain_hi': round(float(np.percentile(gains, 97.5)), 4)})
                    rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, 'threshold_and_prior_shift.csv'), index=False)
    print(table.to_string())


if __name__ == '__main__':
    main()
