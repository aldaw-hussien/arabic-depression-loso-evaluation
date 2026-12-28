# Purpose : Unseen-source AUROC for texts with and without a listed word (counts and scores only).
# Inputs  : <clean file> <cue lists> <stored-score folder(s)> <out dir> [resamples].
# Produces: results/stored_score_analyses/cue_presence_split_*.csv. Table S22.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Unseen-source test split by presence of the listed words (extra analysis; needs the private clean csv, so it cannot run on the released files alone; writes counts and scores, never text).

Question answered: does the unseen-source score depend on texts that contain the approved listed words? For each fold the unseen-source test texts are split by
whether they contain at least one word of the fold's APPROVED list (word definition of the paper: [ء-ي]{2,}). The split variable is related to the label, so macro-F1 is NOT
comparable between subsets; AUROC (mean probability over the stored seeds) is the headline. Reported per subset: n, depressed share, AUROC with 95% percentile bootstrap
(1,000 resamples, generator 20260101), and macro-F1 (vote) as a secondary figure. A subset is scored only if it holds at least 30 texts of EACH class; otherwise it is listed as 'too few'.
Word sets: all_listed, clinical, feeling_symptom, dialect_function. No model is retrained.

Usage: python3 auroc_by_listed_word_presence.py <clean csv> <approved cue json> <results folder[,second folder]> <output folder> [resamples]"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from loso_probs_reader import load_runs, part_arrays

WORD = re.compile(r'[\u0621-\u064A]{2,}')
SEED = 20260101
MIN_PER_CLASS = 30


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


def main():
    clean_csv, cue_json, folders, out_dir = sys.argv[1:5]
    resamples = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    os.makedirs(out_dir, exist_ok=True)
    with open(cue_json) as handle:
        cues = json.load(handle)
    frame = pd.read_csv(clean_csv, encoding='utf-8-sig')
    keys = list(zip(frame.source, frame.row_id.astype(str)))
    assert len(set(keys)) == len(keys), 'duplicate (source, row_id) in the clean csv'
    text_of = dict(zip(keys, frame.text.astype(str)))
    runs, _ = load_runs(folders)
    rows = []
    for (model, fold), fold_runs in sorted(runs.items()):
        labels, _, hard, margin = part_arrays(fold_runs, 'test_unseen_source')
        vote = (hard.mean(0) > 0.5).astype(int)
        score = (1 / (1 + np.exp(-np.clip(margin, -700, 700)))).mean(0)
        words = [set(WORD.findall(text_of[(r[0], str(r[1]))])) for r in fold_runs[0]['test_unseen_source']['rows']]
        for name in ['all_listed', 'clinical', 'feeling_symptom', 'dialect_function']:
            listed = set(cues[fold][name])
            has_word = np.array([bool(w & listed) for w in words])
            for label, subset in [('contains_listed_word', has_word), ('contains_none', ~has_word)]:
                y = labels[subset]
                record = {'model': model, 'fold': fold, 'word_set': name, 'subset': label, 'n': int(subset.sum()), 'n_seeds': len(fold_runs)}
                if min((y == 1).sum(), (y == 0).sum()) < MIN_PER_CLASS:
                    record['note'] = 'too few (fewer than %d texts of one class)' % MIN_PER_CLASS
                    rows.append(record)
                    continue
                generator = np.random.default_rng(SEED)
                draws = []
                for _ in range(resamples):
                    index = generator.integers(0, len(y), len(y))
                    draws.append(auroc(y[index], score[subset][index]))
                record.update({'share_of_test': round(float(subset.mean()), 4), 'depressed_share': round(float(y.mean()), 4),
                               'auroc': round(auroc(y, score[subset]), 4), 'auroc_lo': round(float(np.nanpercentile(draws, 2.5)), 4),
                               'auroc_hi': round(float(np.nanpercentile(draws, 97.5)), 4), 'macro_f1_secondary': round(macro_f1(y, vote[subset]), 4)})
                rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, 'cue_presence_split.csv'), index=False)
    print(table.to_string())


if __name__ == '__main__':
    main()
