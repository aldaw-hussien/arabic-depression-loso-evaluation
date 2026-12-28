# Purpose : Scores the zero-shot language model per source and compares it with the baseline and the encoders on identical texts.
# Inputs  : --llm, --dev, --clean, --splits, --results, --lr_cache, --out.
# Produces: results/zero_shot_llm/llm_analysis.json. Table 3 (language-model rows), Table S2.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Analysis of the frozen zero-shot LLM run (registered leave-one-source-out study; analysis added after registration).
Usage: python3 -I zero_shot_llm_analysis.py --llm llm_test_v1.jsonl --dev llm_dev_v1.jsonl --clean <clean csv> --splits split_lists.csv --results <encoder results dir> --lr_cache lr_cache.json --out llm_analysis.json
Checks: every text of the four sources scored once; labels equal the clean-data labels; no text/hash field in the LLM file.
Intervals: two-sided 95% percentile bootstrap, 1,000 resamples, RandomState(20260101) restarted for each comparison (same as paired_comparisons_and_near_duplicate_check.py).
The LLM prediction of a text does not depend on the fold. Test sets: unseen source of each fold (the whole source) and Alhuri. Encoder prediction = majority vote over the 5 seeds.
Sensitivity: the same comparisons without the 198 prompt-development texts. No text is written to any output."""
import argparse, os, json, collections as C
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
for k in ('llm', 'dev', 'clean', 'splits', 'results', 'lr_cache', 'out'): ap.add_argument('--' + k, required=True)
a = ap.parse_args()
SEED, NB = 20260101, 1000; FOLDS = ['AraDepSu', 'DCAT10', 'AMG']; PARTS = ['test_unseen_source', 'extra_test_Alhuri']

def f1m(y, p):
    s = 0.0
    for c in (0, 1):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        s += 0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
    return s / 2
def boot(fn, n):
    rng = np.random.RandomState(SEED); point = float(fn(np.arange(n)))
    v = [fn(rng.randint(0, n, n)) for _ in range(NB)]; lo, hi = np.percentile(v, [2.5, 97.5])
    return {'point': round(point, 4), 'ci95': [round(float(lo), 4), round(float(hi), 4)], 'excludes_zero': bool(lo > 0 or hi < 0)}

# ---- verification
L = [json.loads(l) for l in open(a.llm)]; chk = {}
chk['rows'] = len(L); chk['fields'] = sorted({k for r in L for k in r}); chk['unique_keys'] = len({(r['source'], str(r['row_id'])) for r in L})
chk['unparseable'] = int(sum(not r['parseable'] for r in L)); chk['dev_flagged'] = int(sum(r['dev'] for r in L))
D = {(r['source'], str(r['row_id'])): r for r in L}
df = pd.read_csv(a.clean, encoding='utf-8-sig'); cl = {(s, str(r)): int(y) for s, r, y in zip(df.source, df.row_id, df.label_A)}
chk['same_keys_as_clean'] = set(D) == set(cl); chk['labels_equal_clean'] = all(D[k]['label_A'] == cl[k] for k in D)
dev = [json.loads(l) for l in open(a.dev)]; devk = {(r['source'], str(r['row_id'])) for r in dev}
chk['dev_file_rows'] = len(devk); chk['dev_flag_matches_dev_file'] = devk == {k for k, r in D.items() if r['dev']}
chk['no_text_fields'] = not ({'text', 'sha256_16', 'sha256_16_of_normalised_text'} & set(chk['fields']))
print('CHECKS', json.dumps(chk), flush=True)
sp = pd.read_csv(a.splits, dtype={'row_id': str})
def keys(f, p): s = sp[(sp.fold_test_source == f) & (sp.part == p)]; return list(zip(s.source, s.row_id))

# ---- encoder votes and LR
R = C.defaultdict(list)
for fn_ in sorted(os.listdir(a.results)):
    if fn_.endswith('.json'):
        r = json.load(open(os.path.join(a.results, fn_)))
        if not r['cue_removed']: R[(r['model'], r['fold'])].append(r)
V = {}
for (m, f), rs in R.items():
    assert len(rs) == 5
    for p in PARTS:
        ks = [(x[0], str(x[1])) for x in rs[0][p]['rows']]; P = np.array([[x[4] for x in r[p]['rows']] for r in rs])
        V[(m, f, p)] = (ks, (P.mean(0) >= 0.5).astype(int))
LR = json.load(open(a.lr_cache))
for f in FOLDS:
    for p in PARTS: V[('TFIDF_LR', f, p)] = ([(x[0], str(x[1])) for x in LR[f][p]], np.array([x[2] for x in LR[f][p]]))
models = sorted({k[0] for k in V})

out = {'checks': chk, 'per_source': [], 'paired': [], 'paired_without_dev': []}
# ---- LLM alone
def conf(y, q):
    return {'tp': int(((y == 1) & (q == 1)).sum()), 'fp': int(((y == 0) & (q == 1)).sum()), 'fn': int(((y == 1) & (q == 0)).sum()), 'tn': int(((y == 0) & (q == 0)).sum())}
for src, f, p in [('AraDepSu', 'AraDepSu', 'test_unseen_source'), ('DCAT10', 'DCAT10', 'test_unseen_source'), ('AMG', 'AMG', 'test_unseen_source'), ('Alhuri', 'AraDepSu', 'extra_test_Alhuri')]:
    ks = keys(f, p); y = np.array([D[k]['label_A'] for k in ks]); q = np.array([D[k]['pred'] for k in ks])
    rec = {'source': src, 'n': len(ks), 'true_positive_rate': round(float(y.mean()), 4), 'predicted_positive_rate': round(float(q.mean()), 4)}
    rec.update(conf(y, q)); rec['recall_dep'] = round(rec['tp'] / (rec['tp'] + rec['fn']), 4); rec['precision_dep'] = round(rec['tp'] / (rec['tp'] + rec['fp']), 4)
    rec['recall_nondep'] = round(rec['tn'] / (rec['tn'] + rec['fp']), 4)
    rec.update(boot(lambda i: f1m(y[i], q[i]), len(y))); out['per_source'].append(rec); print('LLM', src, rec['point'], rec['ci95'], 'predpos', rec['predicted_positive_rate'], flush=True)
# ---- paired LLM minus model
for drop in (False, True):
    for f in FOLDS:
        for p in PARTS:
            for m in models:
                ks, vote = V[(m, f, p)]; assert ks == keys(f, p) or set(ks) == set(keys(f, p))
                y = np.array([D[k]['label_A'] for k in ks]); q = np.array([D[k]['pred'] for k in ks]); keep = np.array([not D[k]['dev'] for k in ks]) if drop else np.ones(len(ks), bool)
                y, q, v = y[keep], q[keep], vote[keep]
                rec = {'fold': f, 'part': p, 'B': m, 'difference': 'LLM minus B', 'n': int(len(y)), 'llm_f1': round(f1m(y, q), 4), 'B_f1': round(f1m(y, v), 4)}
                rec.update(boot(lambda i: f1m(y[i], q[i]) - f1m(y[i], v[i]), len(y))); out['paired_without_dev' if drop else 'paired'].append(rec)
                if not drop: print('pair', f, p, m, rec['point'], rec['ci95'], flush=True)
json.dump(out, open(a.out, 'w'), indent=1); print('written', a.out)
