# Purpose : Effects of test-time input changes with intervals, from the stored files.
# Inputs  : <stored-score folder(s)> <out dir> [resamples] [min seeds].
# Produces: results/stored_score_analyses/test_time_input_changes_*. Table S23.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Effects of test-time orthographic input changes on the encoders (CPU only; reads the JSON files of finetune_loso_test_time_input_changes.py; reads no text; writes no text).

For every encoder, held-out fold and condition the effect is  metric(condition) - metric(original text)  on the SAME texts and the SAME trained models (a negative value is a drop):
  macro-F1 of the majority vote of the seeds (the paper's rule: a text is positive when more than half of the seeds call it positive) and AUROC of the seed-mean logit margin.
Intervals: 95% percentile bootstrap, paired on identical texts (the same resampled texts for every condition of a part), 10,000 resamples by default, generator 20260101 afresh for each (model, fold, part).
Multiplicity: two-sided bootstrap p-values (smallest resolvable value 2/(resamples+1)), Holm-adjusted within one family = all fold x condition tests of the same encoder, measure, part and kind (effect versus original text; variant minus exact).
Additional difference per cue set: (variant-aware deletion effect) - (exact deletion effect), paired, i.e. how much more the trained model loses when spelling variants and diacritised forms are also removed
(this replaces the 'lower bound' statement: it is the measured size of what the exact rule left in the text).
Also reported: share of texts and tokens changed by each condition, agreement of the unmodified-text predictions with the registered ones (if the files carry it).
Descriptive for the sampling of texts only: no author or seed clustering is modelled; the seeds enter through the vote and the mean margin.

Usage: python3 test_time_input_changes_effects.py <results folder[,second folder]> <output folder> [resamples, default 10000] [min seeds, default 3]"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

SEED = 20260101
CHUNK = 250


def macro_f1_counts(C, y, pred):
    """macro-F1 for every bootstrap weight row of C (resamples x rows), for hard predictions pred."""
    yp = (y * pred).astype(np.float64); yn = (y * (1 - pred)).astype(np.float64); np_ = ((1 - y) * pred).astype(np.float64); nn = ((1 - y) * (1 - pred)).astype(np.float64)
    tp, fn, fp, tn = C @ yp, C @ yn, C @ np_, C @ nn
    with np.errstate(divide='ignore', invalid='ignore'):
        dep = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0); non = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    return (dep + non) / 2


def auroc_counts(C, y, score):
    """AUROC for every bootstrap weight row (ties between a positive and a negative row are broken by row order; with continuous margins they do not occur)."""
    order = np.argsort(score, kind='mergesort'); ys = y[order].astype(np.float64); Cs = C[:, order].astype(np.float64)
    neg_cum = np.cumsum(Cs * (1 - ys), axis=1)
    wpos = Cs @ ys; wneg = Cs @ (1 - ys)
    with np.errstate(divide='ignore', invalid='ignore'):
        return (Cs * ys * neg_cum).sum(1) / (wpos * wneg)


def macro_f1_point(y, pred):
    return float(macro_f1_counts(np.ones((1, len(y))), y, pred)[0])


def auroc_point(y, score):
    return float(auroc_counts(np.ones((1, len(y))), y, score)[0])


def holm(p):
    p = np.asarray(p, dtype=float); order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def selftest():
    from sklearn.metrics import f1_score, roc_auc_score
    g = np.random.default_rng(3); n = 400; y = (g.random(n) < 0.3).astype(int); s = g.normal(0, 1, n) + y; pred = (s > 0.5).astype(int)
    idx = g.integers(0, n, n); C = np.bincount(idx, minlength=n).reshape(1, -1)
    assert abs(macro_f1_counts(C, y, pred)[0] - f1_score(y[idx], pred[idx], average='macro')) < 1e-12, 'weighted macro-F1 != sklearn on the resample'
    assert abs(auroc_counts(C, y, s)[0] - roc_auc_score(y[idx], s[idx])) < 1e-9, 'weighted AUROC != sklearn on the resample'
    assert abs(auroc_point(y, s) - roc_auc_score(y, s)) < 1e-12 and abs(macro_f1_point(y, pred) - f1_score(y, pred, average='macro')) < 1e-12
    p = holm([0.01, 0.04, 0.03]); assert np.allclose(p, [0.03, 0.06, 0.06]), p
    return True


def load(folders, min_seeds):
    files = {}
    for folder in folders.split(','):
        for path in sorted(glob.glob(folder + '/*__ortho__*__seed*.json')):
            with open(path) as fh:
                r = json.load(fh)
            assert not r.get('smoke'), 'smoke-run file: ' + path
            key = (r['model'], r['fold'], r['seed']); assert key not in files, 'duplicate ' + str(key)
            files[key] = r
    assert files, 'no result files in ' + folders
    for model in {k[0] for k in files}:
        seeds = {tuple(sorted(k[2] for k in files if k[0] == model and k[1] == f)) for f in {k[1] for k in files if k[0] == model}}
        assert len(seeds) == 1 and len(next(iter(seeds))) >= min_seeds, f'{model}: seed sets differ between folds or fewer than {min_seeds} seeds: {seeds}'
        recipes = {json.dumps(files[k]['hparams'], sort_keys=True) for k in files if k[0] == model}; assert len(recipes) == 1, f'{model}: more than one recipe'
        cues = {files[k]['provenance']['cue_file_sha256'] for k in files if k[0] == model}; assert len(cues) == 1, f'{model}: more than one cue file'
    return files


def main():
    folders, out_dir = sys.argv[1], sys.argv[2]
    resamples = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
    min_seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    selftest(); print('selftest ok', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    files = load(folders, min_seeds)
    rows, share_rows, check_rows = [], [], []
    for model in sorted({k[0] for k in files}):
        for fold in sorted({k[1] for k in files if k[0] == model}):
            runs = [files[k] for k in sorted(files) if k[0] == model and k[1] == fold]
            for part in ['test_unseen_source', 'in_source_reference', 'extra_test_Alhuri']:
                ref = runs[0]['parts'][part]
                for r in runs[1:]:
                    assert r['parts'][part]['ids'] == ref['ids'] and r['parts'][part]['labels'] == ref['labels'], 'rows differ between seeds'
                y = np.array(ref['labels']); n = len(y)
                names = list(ref['conditions'].keys())
                vote, mean_margin = {}, {}
                for c in names:
                    vote[c] = (np.mean([r['parts'][part]['conditions'][c]['pred'] for r in runs], axis=0) > 0.5).astype(int)
                    mean_margin[c] = np.mean([r['parts'][part]['conditions'][c]['margin'] for r in runs], axis=0)
                    ex = {k: v for k, v in ref['conditions'][c].items() if k in ('texts_changed', 'share_texts_changed', 'tokens_removed', 'share_tokens_removed', 'n_cue_words')}
                    if ex: share_rows.append({'model': model, 'fold': fold, 'part': part, 'condition': c, **ex, 'identical_to_original_in_all_seeds': all(r['parts'][part]['conditions'][c]['identical_to_original'] for r in runs)})
                for r in runs:
                    if 'check' in r and part in r['check']: check_rows.append({'model': model, 'fold': fold, 'seed': r['seed'], 'part': part, **r['check'][part]})
                g = np.random.default_rng(SEED)
                base_f1, base_auc = macro_f1_point(y, vote['original']), auroc_point(y, mean_margin['original'])
                effects = {c: {'f1': [], 'auroc': []} for c in names if c != 'original'}
                for start in range(0, resamples, CHUNK):
                    b = min(CHUNK, resamples - start)
                    C = np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(b)]).astype(np.float32)
                    bf, ba = macro_f1_counts(C, y, vote['original']), auroc_counts(C, y, mean_margin['original'])
                    for c in effects:
                        effects[c]['f1'].append(macro_f1_counts(C, y, vote[c]) - bf); effects[c]['auroc'].append(auroc_counts(C, y, mean_margin[c]) - ba)
                eff = {c: {m: np.concatenate(v) for m, v in d.items()} for c, d in effects.items()}
                for c in effects:
                    for m, point in (('f1', macro_f1_point(y, vote[c]) - base_f1), ('auroc', auroc_point(y, mean_margin[c]) - base_auc)):
                        d = eff[c][m]; d = d[~np.isnan(d)]
                        p = min(1.0, 2 * (min(np.mean(d <= 0), np.mean(d >= 0)) + 1 / (len(d) + 1)))
                        rows.append({'model': model, 'fold': fold, 'part': part, 'condition': c, 'measure': m, 'original': round(base_f1 if m == 'f1' else base_auc, 4), 'effect': round(point, 4),
                                     'lo': round(float(np.percentile(d, 2.5)), 4), 'hi': round(float(np.percentile(d, 97.5)), 4), 'p_boot': p, 'n': n, 'n_seeds': len(runs)})
                if part == 'test_unseen_source':
                    for s in ['clinical', 'feeling_symptom', 'dialect_function', 'all_listed']:
                        for m, fn_ in (('f1', lambda c: macro_f1_point(y, vote[c])), ('auroc', lambda c: auroc_point(y, mean_margin[c]))):
                            d = eff[f'delete_variant_{s}'][m] - eff[f'delete_exact_{s}'][m]; d = d[~np.isnan(d)]; point = fn_(f'delete_variant_{s}') - fn_(f'delete_exact_{s}')
                            p = min(1.0, 2 * (min(np.mean(d <= 0), np.mean(d >= 0)) + 1 / (len(d) + 1)))
                            rows.append({'model': model, 'fold': fold, 'part': part, 'condition': f'variant_minus_exact_{s}', 'measure': m, 'original': np.nan, 'effect': round(point, 4),
                                         'lo': round(float(np.percentile(d, 2.5)), 4), 'hi': round(float(np.percentile(d, 97.5)), 4), 'p_boot': p, 'n': n, 'n_seeds': len(runs)})
                print(model, fold, part, 'done', flush=True)
    table = pd.DataFrame(rows); table['p_holm'] = np.nan
    table['family'] = np.where(table.condition.str.startswith('variant_minus_exact'), 'variant_minus_exact', 'effect_vs_original')
    for key, grp in table.groupby(['model', 'measure', 'part', 'family']):   # one Holm family per encoder, measure, part and kind of test
        table.loc[grp.index, 'p_holm'] = holm(grp.p_boot.to_numpy())
    table['p_boot'] = table.p_boot.round(5); table['p_holm'] = table.p_holm.round(5)
    table.to_csv(os.path.join(out_dir, 'orthographic_effects.csv'), index=False)
    pd.DataFrame(share_rows).drop_duplicates().to_csv(os.path.join(out_dir, 'orthographic_changed_shares.csv'), index=False)
    if check_rows: pd.DataFrame(check_rows).to_csv(os.path.join(out_dir, 'orthographic_check_vs_registered.csv'), index=False)
    pd.set_option('display.width', 250)
    for m in ['f1', 'auroc']:
        sub = table[(table.part == 'test_unseen_source') & (table.measure == m)]
        print('UNSEEN SOURCE, measure', m); print(sub[['model', 'fold', 'condition', 'original', 'effect', 'lo', 'hi', 'p_holm']].to_string(index=False))
    sub = table[(table.part != 'test_unseen_source') & (table.measure == 'f1')]
    print('TEXT NORMALISATION ON REFERENCE AND Alhuri, macro-F1'); print(sub[['model', 'fold', 'part', 'condition', 'effect', 'lo', 'hi', 'p_holm']].to_string(index=False))
    if check_rows: print('AGREEMENT WITH REGISTERED PREDICTIONS'); print(pd.DataFrame(check_rows).groupby(['model', 'fold', 'part']).agreement.mean().round(4).to_string())


if __name__ == '__main__':
    main()
