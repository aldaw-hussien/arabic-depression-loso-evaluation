# Purpose : Near-duplicate sensitivity (macro-F1 after dropping evaluation texts whose loose key occurs in the training part); only this section is used in the paper (Section 4.3, Table S1). Its gap, model-versus-model and cue-removal sections are superseded by the 10,000-resample scripts of this folder.
# Inputs  : --results <registered run dir> --clean <private cleaned file> --splits split_lists.csv --out <json> [--lr_cache].
# Produces: results/leakage_audit/near_duplicate_changes_loose_key.json (1,000 resamples; the near_duplicate list of the output).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Paired and interval comparisons for the registered leave-one-source-out study (analysis added after registration; to be uploaded as a dated update).

Usage (CPU is enough):
  python3 -I paired_comparisons_and_near_duplicate_check.py --results <results dir> --clean <clean csv> --splits split_lists.csv --out paired_comparisons.json [--lr_cache lr_predictions.json]

Every interval is a two-sided 95% percentile bootstrap interval, 1,000 resamples; each comparison starts its own RandomState(20260101), so a result does not depend on the order of comparisons.
Encoder prediction used in every comparison: majority vote over the 5 seeds (the same prediction as the vote interval of aggregate_encoders.py). Per-seed means and SDs are reported next to it.
Comparisons (macro-F1 differences; a difference is "clear" only if its interval excludes zero):
  1. gap            : in-source reference minus unseen source, per model and fold (two different test sets, so the two sets are resampled independently).
  2. model_vs_model : model A minus model B on identical texts (unseen source and Alhuri), paired resampling. Includes the TF-IDF logistic-regression baseline.
  3. cue_removal    : encoder with cue words removed minus the same encoder on the original text, same texts (only if the cue-removed runs exist).
  4. near_duplicate : macro-F1 after dropping evaluation texts whose loose near-duplicate key occurs in the training part, minus macro-F1 on all texts; resampling is paired on the full set. H3 is supported if the interval lies inside [-0.01, +0.01].
The logistic-regression baseline is re-fitted here with exactly the settings of run_tfidf_baseline.py (deterministic) and its predictions are cached; no text is written to any output."""
import argparse, os, re, json, unicodedata as U, collections as C
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True); ap.add_argument('--clean', required=True); ap.add_argument('--splits', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--lr_cache', default=None)
a = ap.parse_args()
PARTS = ['in_source_reference', 'test_unseen_source', 'extra_test_Alhuri']
FOLDS = ['AraDepSu', 'DCAT10', 'AMG']
SEED, NB = 20260101, 1000


def f1m(y, p):
    s = 0.0
    for c in (0, 1):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        s += 0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
    return s / 2


def boot(fn, sizes):
    rng = np.random.RandomState(SEED)
    point = float(fn(*[np.arange(n) for n in sizes]))
    v = [fn(*[rng.randint(0, n, n) for n in sizes]) for _ in range(NB)]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return {'point': round(point, 4), 'ci95': [round(float(lo), 4), round(float(hi), 4)], 'excludes_zero': bool(lo > 0 or hi < 0)}


# ---- data
df = pd.read_csv(a.clean, encoding='utf-8-sig'); df['text'] = df.text.astype(str)
sp = pd.read_csv(a.splits); df['k'] = list(zip(df.source, df.row_id.astype(str))); idx = {k: i for i, k in enumerate(df.k)}
TASH = re.compile('[ً-ٰۖ-ۭـ]')


def norm(s):
    s = U.normalize('NFKC', str(s).replace('_x000D_', '\r').replace('\\n', '\n')); s = TASH.sub('', s)
    s = re.sub('[أإآٱ]', 'ا', s).replace('ى', 'ي'); return re.sub(r'\s+', ' ', s).strip()


def loose(s):
    s = re.sub(r'https?://\S+|@\w+|#', '', norm(s)); s = re.sub(r'[^ء-ي ]', '', s)
    s = re.sub(r'(.)\1+', r'\1', s); return re.sub(r'\s+', '', s)


def part(f, p):
    s = sp[(sp.fold_test_source == f) & (sp.part == p)]
    return df.iloc[[idx[(x, str(y))] for x, y in zip(s.source, s.row_id)]].copy()


# ---- encoder runs
R = C.defaultdict(list)
for fn_ in sorted(os.listdir(a.results)):
    if fn_.endswith('.json'):
        r = json.load(open(os.path.join(a.results, fn_))); R[(r['model'], bool(r['cue_removed']), r['fold'])].append(r)
V = {}  # (model,cue,fold,part) -> dict(keys,y,vote,seedf1)
warn = []
for (m, cue, f), rs in R.items():
    rs = sorted(rs, key=lambda r: r['seed'])
    if len(rs) != 5: warn.append(f'{m} cue={cue} {f}: {len(rs)} seeds, skipped'); continue
    for p in PARTS:
        keys = [(x[0], str(x[1])) for x in rs[0][p]['rows']]; y = np.array([x[3] for x in rs[0][p]['rows']])
        for r in rs:
            assert [(x[0], str(x[1])) for x in r[p]['rows']] == keys, f'row mismatch {m} {f} {p}'
            assert np.array_equal(np.array([x[3] for x in r[p]['rows']]), y)
        P = np.array([[x[4] for x in r[p]['rows']] for r in rs])
        V[(m, cue, f, p)] = dict(keys=keys, y=y, P=P, vote=(P.mean(0) >= 0.5).astype(int), seedf1=[f1m(y, pr) for pr in P])

# ---- logistic-regression baseline (same settings as run_tfidf_baseline.py)
LR = {}
if a.lr_cache and os.path.exists(a.lr_cache):
    LR = json.load(open(a.lr_cache))
else:
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    for f in FOLDS:
        tr, va = part(f, 'train'), part(f, 'validation')
        w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        c = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300000)
        Xt = hstack([w.fit_transform(tr.text), c.fit_transform(tr.text)]).tocsr()
        T = lambda d: hstack([w.transform(d.text), c.transform(d.text)]).tocsr()
        best = None
        for Cc in [0.1, 1, 10]:
            m = LogisticRegression(C=Cc, class_weight='balanced', max_iter=3000).fit(Xt, tr.label_A)
            s = f1_score(va.label_A, m.predict(T(va)), average='macro')
            if best is None or s > best[0]: best = (s, Cc, m)
        LR[f] = {'C': best[1]}
        for p in PARTS:
            d = part(f, p); LR[f][p] = [[s_, str(r_), int(q)] for s_, r_, q in zip(d.source, d.row_id, best[2].predict(T(d)))]
        print('LR fitted', f, 'C=', best[1], flush=True)
    if a.lr_cache: json.dump(LR, open(a.lr_cache, 'w'))
for f in LR:
    for p in PARTS:
        keys = [(x[0], str(x[1])) for x in LR[f][p]]
        V[('TFIDF_LR', False, f, p)] = dict(keys=keys, y=np.array([df.label_A.iloc[idx[k]] for k in keys]),
                                            vote=np.array([x[2] for x in LR[f][p]]), seedf1=None)

models = sorted({k[0] for k in V}); out = {'warnings': warn, 'gap': [], 'model_vs_model': [], 'cue_removal': [], 'near_duplicate': []}

# ---- 1 gap
for m in models:
    for f in FOLDS:
        if (m, False, f, 'in_source_reference') not in V: continue
        A, B = V[(m, False, f, 'in_source_reference')], V[(m, False, f, 'test_unseen_source')]
        rec = {'model': m, 'fold': f, 'n_ref': len(A['y']), 'n_unseen': len(B['y'])}
        rec.update(boot(lambda i, j: f1m(A['y'][i], A['vote'][i]) - f1m(B['y'][j], B['vote'][j]), [len(A['y']), len(B['y'])]))
        if A['seedf1']:
            g = np.array(A['seedf1']) - np.array(B['seedf1']); rec['per_seed_gap_mean'] = round(float(g.mean()), 4); rec['per_seed_gap_sd'] = round(float(g.std(ddof=1)), 4)
        out['gap'].append(rec); print('gap', m, f, rec['point'], rec['ci95'], flush=True)

# ---- 2 model vs model (paired)
for f in FOLDS:
    for p in ['test_unseen_source', 'extra_test_Alhuri']:
        for i, ma in enumerate(models):
            for mb in models[i + 1:]:
                if (ma, False, f, p) not in V or (mb, False, f, p) not in V: continue
                A, B = V[(ma, False, f, p)], V[(mb, False, f, p)]
                assert A['keys'] == B['keys'] and np.array_equal(A['y'], B['y']), f'row mismatch {ma} {mb} {f} {p}'
                rec = {'fold': f, 'part': p, 'A': ma, 'B': mb, 'difference': 'A minus B', 'n': len(A['y'])}
                rec.update(boot(lambda i_: f1m(A['y'][i_], A['vote'][i_]) - f1m(B['y'][i_], B['vote'][i_]), [len(A['y'])]))
                out['model_vs_model'].append(rec); print('pair', f, p, ma, 'vs', mb, rec['point'], rec['ci95'], flush=True)

# ---- 3 cue removal (encoders, if the cue-removed runs exist)
for m in models:
    for f in FOLDS:
        for p in ['test_unseen_source', 'extra_test_Alhuri']:
            if (m, True, f, p) not in V or (m, False, f, p) not in V: continue
            A, B = V[(m, True, f, p)], V[(m, False, f, p)]
            assert A['keys'] == B['keys'], f'row mismatch cue {m} {f} {p}'
            rec = {'model': m, 'fold': f, 'part': p, 'difference': 'cue words removed minus original', 'n': len(A['y'])}
            rec.update(boot(lambda i_: f1m(A['y'][i_], A['vote'][i_]) - f1m(B['y'][i_], B['vote'][i_]), [len(A['y'])]))
            d = np.array(A['seedf1']) - np.array(B['seedf1']); rec['per_seed_change_mean'] = round(float(d.mean()), 4); rec['per_seed_change_sd'] = round(float(d.std(ddof=1)), 4)
            out['cue_removal'].append(rec); print('cue', m, f, p, rec['point'], rec['ci95'], flush=True)

# ---- 4 near duplicates (all models on original text)
for f in FOLDS:
    trk = set(part(f, 'train').text.map(loose))
    for p in PARTS:
        for m in models:
            if (m, False, f, p) not in V: continue
            A = V[(m, False, f, p)]
            keep = np.array([loose(df.text.iloc[idx[k]]) not in trk for k in A['keys']])
            rec = {'model': m, 'fold': f, 'part': p, 'n_full': len(A['y']), 'n_dropped': int((~keep).sum())}
            if keep.sum() < 50: rec['note'] = 'fewer than 50 texts remain, no interval'; out['near_duplicate'].append(rec); continue
            def stat(i_, A=A, keep=keep):
                y, q, k = A['y'][i_], A['vote'][i_], keep[i_]
                return f1m(y[k], q[k]) - f1m(y, q)
            rec.update(boot(stat, [len(A['y'])])); rec['within_pm_0.01'] = bool(rec['ci95'][0] >= -0.01 and rec['ci95'][1] <= 0.01)
            out['near_duplicate'].append(rec); print('neardup', m, f, p, rec['n_dropped'], rec['point'], rec['ci95'], flush=True)

json.dump(out, open(a.out, 'w'), indent=1)
print('written', a.out, '| warnings:', warn if warn else 'none')
