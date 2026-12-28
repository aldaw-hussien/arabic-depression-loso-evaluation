# Purpose : Writes the rows of the second-platform tables (agreement with the registered runs) from the result files of the stored-score analyses.
# Inputs  : Stored-score folder, result files of probability_based_measures_main_folds.py and threshold_rules_and_prior_shift.py, equal_class_share_loss.csv.
# Produces: results/stored_score_analyses/second_platform_table_rows.txt. Tables S29 to S32.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Writes the LaTeX tables of the supplement appendix 'Probability-based measures of the three encoders' from the result files of probability_based_measures_main_folds.py and threshold_rules_and_prior_shift.py (three encoders together, 10,000 resamples). No number is typed by hand."""
import sys, numpy as np, pandas as pd
import os as _os; ROOT = _os.environ.get('LOSO_RELEASE_ROOT', _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # package root
import sys as _s; _s.path.insert(0, _os.path.join(ROOT, 'scripts', 'analysis_stored_scores')); _s.path.insert(0, _os.path.join(ROOT, 'scripts', 'analysis_registered_runs'))
from loso_probs_reader import load_runs, part_arrays
O = _os.path.join(ROOT, 'results', 'stored_score_analyses') + _os.sep
D = _os.path.join(ROOT, 'results', 'stored_scores', 'main_folds') + _os.sep
ENC = ['AraBERT', 'CAMeLBERT', 'MARBERT']; SRC = ['AraDepSu', 'DCAT10', 'AMG']
name = lambda s: 'AraBERT' if 'arabert' in s else 'CAMeLBERT' if 'CAMeL' in s else 'MARBERT'
from decimal import Decimal, ROUND_HALF_UP
def q(x, d):
    return str(Decimal(repr(round(float(abs(x)), 4))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
def f(x, d=3):
    return ('$-$' if x < 0 else '') + q(x, d)
def fs(x, d=3):  # signed
    return ('$-$' if x < 0 else '$+$') + q(x, d)
def pf(p): return q(p, 3) if p < 0.01 else q(p, 2)
a = pd.read_csv(O + 'main_loso_metrics.csv'); a['enc'] = a.model.map(name)
t = pd.read_csv(O + 'main_loso_threshold_sensitivity.csv'); t['enc'] = t.model.map(name)
w = pd.read_csv(O + 'threshold_and_prior_shift.csv'); w['enc'] = w.model.map(name); w = w[w.part == 'test_unseen_source']
out = []
# Table: loss measures
meas = [('auroc', 'AUROC'), ('pr_auc', 'PR-AUC'), ('f1_margin0', 'Macro-F1 (margin 0)'), ('brier_platt', 'Brier (Platt)'), ('ece_platt', 'ECE (Platt)'), ('ece_raw', 'ECE (raw)')]
rows = []
for m, lab in meas:
    for e in ENC:
        cells = []
        for s in SRC:
            r = a[(a.metric == m) & (a.enc == e) & (a.source == s)].iloc[0]
            cells.append('%s [%s, %s] & %s' % (f(r.loss), f(r.lo), f(r.hi), pf(r.p_holm)))
        rows.append('%s & %s & %s\\\\' % (lab, e, ' & '.join(cells)))
out.append('%%LOSSROWS\n' + '\n'.join(rows))
# Table: agreement
def mf1(y, p):
    tn, fp, fn, tp = np.bincount(2 * y + p, minlength=4).astype(float)
    return (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2
reg = pd.read_csv(_os.path.join(ROOT, 'results', 'registered_run_analyses', 'equal_class_share_loss.csv')); reg = reg[reg.share == 'own']
rows = []; diffs = []
for e, folder in [('AraBERT', D + 'AraBERT_Colab'), ('CAMeLBERT', D + 'CAMeLBERT'), ('MARBERT', D + 'MARBERT')]:
    runs, _ = load_runs(folder); model = list(runs)[0][0]
    for s in SRC:
        l, _, h, _ = part_arrays(runs[(model, s)], 'test_unseen_source'); un = mf1(l, (h.mean(0) > 0.5).astype(int)); sv = []
        for fo in SRC:
            if fo == s: continue
            l, sr, h, _ = part_arrays(runs[(model, fo)], 'in_source_reference'); k = sr == s
            sv.append(mf1(l[k], (h.mean(0) > 0.5).astype(int)[k]))
        sv = float(np.mean(sv)); r = reg[(reg.model == e) & (reg.source == s)].iloc[0]
        ds, du = round(sv, 4) - r.seen_f1, round(un, 4) - r.unseen_f1; diffs += [abs(ds), abs(du)]
        rows.append('%s & %s & %.4f & %.4f & %.4f & %.4f & %s & %s\\\\' % (e, s, r.seen_f1, r.unseen_f1, sv, un, fs(ds, 4), fs(du, 4)))
out.append('%%AGREEROWS\n' + '\n'.join(rows)); print('max abs agreement difference', max(diffs))
# Table: threshold grid
rows = []
for e in ENC:
    for s in SRC:
        for part in ['seen', 'unseen']:
            r = t[(t.enc == e) & (t.source == s) & (t.set == part)].iloc[0]
            rows.append('%s & %s & %s & %s\\\\' % (e, s, part, ' & '.join('%.4f' % r[c] for c in ['t-1.0', 't-0.5', 't+0.0', 't+0.5', 't+1.0', 'best_f1_UPPER_BOUND'])))
out.append('%%GRIDROWS\n' + '\n'.join(rows))
# Table: label-free rules
rows = []; stats = {}
for e in ENC:
    for s in SRC:
        g = w[(w.enc == e) & (w.fold == s)].set_index('rule')
        v, em, orc = g.loc['validation'], g.loc['prior_shift_em'], g.loc['oracle']
        rows.append('%s & %s & %.4f & %s [%s, %s] & %s [%s, %s] & %s & %.2f & %.2f\\\\' % (e, s, g.loc['default'].macro_f1, fs(v.gain_over_default), fs(v.gain_lo), fs(v.gain_hi), fs(em.gain_over_default), fs(em.gain_lo), fs(em.gain_hi), fs(orc.gain_over_default), g.loc['default'].true_share, g.loc['default'].em_estimated_share))
        stats[(e, s)] = (v.gain_over_default, em.gain_over_default, orc.gain_over_default, g.loc['default'].em_estimated_share)
out.append('%%RULEROWS\n' + '\n'.join(rows))
open(O + 'second_platform_table_rows.txt', 'w').write('\n'.join(out) + '\n')
for s in SRC:
    print(s, 'validation', [round(stats[(e, s)][0], 5) for e in ENC], 'EM', [round(stats[(e, s)][1], 5) for e in ENC], 'oracle', [round(stats[(e, s)][2], 5) for e in ENC], 'EMshare', [round(stats[(e, s)][3], 4) for e in ENC])
