# Purpose : AUROC, PR-AUC, Brier score, ECE and threshold sensitivity of the three encoders in the main folds from stored scores.
# Inputs  : <stored-score folder(s), comma separated> <out dir> [resamples].
# Produces: main_loso_metrics.csv and main_loso_threshold_sensitivity.csv (results/stored_score_analyses/). Tables S29, S31.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Threshold-free, calibration and threshold-sensitivity metrics for the encoders of the MAIN leave-one-source-out folds (CPU only, reads no text, writes no text, no retraining).

For every encoder, held-out source S and set (seen = reference rows of S from the two folds that train on S; unseen = the held-out part of S):
  AUROC, PR-AUC (average precision), Brier score and expected calibration error (ECE, 15 equal-width bins), each for
    raw    probability = sigmoid of the seed-mean logit margin
    platt  probability = Platt calibration fitted on the VALIDATION part of the training sources of the same fold (no target labels)
  and macro-F1 at margin thresholds -3 ... +3 (step 0.5) of the seed-mean margin (threshold sensitivity; the best threshold is an upper bound, never a usable rule).
Loss = seen minus unseen for AUROC, PR-AUC and macro-F1 at margin 0 (Brier/ECE: unseen minus seen, so a positive value is always a worse unseen set).
Intervals: 95% percentile bootstrap, seen and unseen resampled independently (generator 20260101); default 10,000 resamples.
Multiplicity: two-sided bootstrap p-value of each loss (min resolvable 2/(resamples+1)), Holm-adjusted over all encoder x source cells of the same metric.
Descriptive for the sampling of texts only: no author, seed or time clustering is modelled. Scores are seed-mean margins of ONE recipe (the hyper-parameters stored in the files).

Usage: python3 probability_based_measures_main_folds.py <results folder[,second folder]> <output folder> [bootstrap resamples, default 10000]"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from loso_probs_reader import load_runs, part_arrays

FOLDS = ['AraDepSu', 'DCAT10', 'AMG']
SEED = 20260101
THRESHOLDS = [round(t, 1) for t in np.arange(-3, 3.01, 0.5)]


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def macro_f1(labels, predictions):
    tn, fp, fn, tp = np.bincount(2 * labels + predictions, minlength=4).astype(float)
    dep = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    non = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    return (dep + non) / 2


def rank_metrics(labels, scores):
    """AUROC and average precision from one sort (ties only occur between duplicated rows, which share a label)."""
    n_pos = int(labels.sum()); n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan, np.nan
    order = np.argsort(scores, kind='mergesort')
    y = labels[order]
    ranks = np.arange(1, len(y) + 1)
    auroc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    y_desc = y[::-1]
    true_pos = np.cumsum(y_desc)
    ap = float(np.sum(y_desc * true_pos / np.arange(1, len(y) + 1)) / n_pos)
    return float(auroc), ap


def brier(labels, p):
    return float(np.mean((p - labels) ** 2))


def ece(labels, p, bins=15):
    index = np.minimum((p * bins).astype(int), bins - 1)
    count = np.bincount(index, minlength=bins).astype(float)
    mean_p = np.bincount(index, weights=p, minlength=bins)
    mean_y = np.bincount(index, weights=labels, minlength=bins)
    keep = count > 0
    return float(np.sum(np.abs(mean_p[keep] - mean_y[keep])) / len(labels))


def metrics(labels, margin, platt_p):
    auroc, ap = rank_metrics(labels, margin)
    raw = sigmoid(margin)
    return {'auroc': auroc, 'pr_auc': ap, 'brier_raw': brier(labels, raw), 'ece_raw': ece(labels, raw), 'brier_platt': brier(labels, platt_p),
            'ece_platt': ece(labels, platt_p), 'f1_margin0': macro_f1(labels, (margin > 0).astype(int))}


# sign: +1 when 'seen minus unseen' is the loss, -1 when 'unseen minus seen' is the loss (error-type metrics)
SIGN = {'auroc': 1, 'pr_auc': 1, 'f1_margin0': 1, 'brier_raw': -1, 'ece_raw': -1, 'brier_platt': -1, 'ece_platt': -1}


def holm(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def gather(runs, model, source):
    """seen set (reference rows of `source` from the other folds) and unseen set, each as (labels, seed-mean margin, platt probability)."""
    seen_l, seen_m, seen_p = [], [], []
    for fold in FOLDS:
        fold_runs = runs[(model, fold)]
        val_labels = np.array(fold_runs[0]['validation']['label'])
        val_margin = np.mean([r['validation']['margin'] for r in fold_runs], axis=0)
        platt = LogisticRegression(C=1e6, solver='lbfgs').fit(val_margin.reshape(-1, 1), val_labels)
        part = 'test_unseen_source' if fold == source else 'in_source_reference'
        labels, sources, _, margin = part_arrays(fold_runs, part)
        mean_margin = margin.mean(0)
        p = platt.predict_proba(mean_margin.reshape(-1, 1))[:, 1]
        if fold == source:
            unseen = (labels, mean_margin, p)
        else:
            keep = sources == source
            seen_l.append(labels[keep]); seen_m.append(mean_margin[keep]); seen_p.append(p[keep])
    seen = (np.concatenate(seen_l), np.concatenate(seen_m), np.concatenate(seen_p))
    return seen, unseen


def main():
    folders, out_dir = sys.argv[1], sys.argv[2]
    resamples = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
    os.makedirs(out_dir, exist_ok=True)
    runs, origin = load_runs(folders)
    # self-test: the rank-based AUROC equals the pairwise definition on a small example
    t_labels = np.array([0, 0, 1, 1, 1, 0]); t_scores = np.array([0.1, 0.4, 0.35, 0.8, 0.7, 0.2])
    pairs = [(1.0 if p > n else 0.5 if p == n else 0.0) for p in t_scores[t_labels == 1] for n in t_scores[t_labels == 0]]
    assert abs(rank_metrics(t_labels, t_scores)[0] - np.mean(pairs)) < 1e-12, 'AUROC self-test failed'
    rows, sens_rows = [], []
    for model in sorted({m for m, _ in runs}):
        for source in FOLDS:
            if any((model, f) not in runs for f in FOLDS):
                continue
            seen, unseen = gather(runs, model, source)
            point_seen, point_unseen = metrics(*seen), metrics(*unseen)
            generator = np.random.default_rng(SEED)
            draws = {name: [] for name in point_seen}
            for _ in range(resamples):
                si = generator.integers(0, len(seen[0]), len(seen[0])); ui = generator.integers(0, len(unseen[0]), len(unseen[0]))
                ms, mu = metrics(seen[0][si], seen[1][si], seen[2][si]), metrics(unseen[0][ui], unseen[1][ui], unseen[2][ui])
                for name in draws:
                    draws[name].append(SIGN[name] * (ms[name] - mu[name]))
            for name in point_seen:
                d = np.array(draws[name]); d = d[~np.isnan(d)]
                p_two = min(1.0, 2 * (min(np.mean(d <= 0), np.mean(d >= 0)) + 1 / (len(d) + 1)))
                rows.append({'model': model, 'source': source, 'metric': name, 'seen': round(point_seen[name], 4), 'unseen': round(point_unseen[name], 4),
                             'loss': round(SIGN[name] * (point_seen[name] - point_unseen[name]), 4), 'lo': round(float(np.percentile(d, 2.5)), 4),
                             'hi': round(float(np.percentile(d, 97.5)), 4), 'p_boot': p_two, 'n_seen': len(seen[0]), 'n_unseen': len(unseen[0]),
                             'seen_share': round(float(seen[0].mean()), 4), 'unseen_share': round(float(unseen[0].mean()), 4),
                             'platform_folders': ' | '.join(sorted({origin[(model, f, r['seed'])] for f in FOLDS for r in runs[(model, f)]}))})
            for label, (labs, marg, _) in (('seen', seen), ('unseen', unseen)):
                values = {t: macro_f1(labs, (marg > t).astype(int)) for t in THRESHOLDS}
                best = max(values, key=values.get)
                record = {'model': model, 'source': source, 'set': label, 'best_threshold_UPPER_BOUND': best, 'best_f1_UPPER_BOUND': round(values[best], 4)}
                record.update({f't{t:+.1f}': round(v, 4) for t, v in values.items()})
                sens_rows.append(record)
    table = pd.DataFrame(rows)
    table['p_holm'] = np.nan
    for name in table.metric.unique():
        mask = table.metric == name
        table.loc[mask, 'p_holm'] = holm(table.loc[mask, 'p_boot'].to_numpy())
    table['p_boot'] = table.p_boot.round(5); table['p_holm'] = table.p_holm.round(5)
    table['holm_family'] = 'encoder x source cells of the same metric (' + table.groupby('metric').model.transform('size').astype(str) + ' tests)'
    table.to_csv(os.path.join(out_dir, 'main_loso_metrics.csv'), index=False)
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(os.path.join(out_dir, 'main_loso_threshold_sensitivity.csv'), index=False)
    pd.set_option('display.width', 250)
    for name in ['auroc', 'pr_auc', 'f1_margin0', 'brier_platt', 'ece_platt', 'ece_raw']:
        print('METRIC', name)
        print(table[table.metric == name][['model', 'source', 'seen', 'unseen', 'loss', 'lo', 'hi', 'p_boot', 'p_holm']].to_string(index=False))
    print('THRESHOLD SENSITIVITY (macro-F1 by margin threshold; best = upper bound)')
    print(sens[['model', 'source', 'set', 't-1.0', 't-0.5', 't+0.0', 't+0.5', 't+1.0', 'best_threshold_UPPER_BOUND', 'best_f1_UPPER_BOUND']].to_string(index=False))


if __name__ == '__main__':
    main()
