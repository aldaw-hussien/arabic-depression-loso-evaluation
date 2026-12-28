# Purpose : Same-source loss of the registered runs with the seen part resampled by distinct text.
# Inputs  : <predictions dir> <out csv>.
# Produces: results/registered_run_analyses/registered_loss_distinct_text_vs_rows.csv. Section 4.1 (text).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Additional, NOT registered. Same-source loss (seen minus unseen macro-F1) of the REGISTERED runs
(results/registered_runs/predictions, original text) with the seen part resampled by DISTINCT TEXT.

Why: Table 4 of the paper resamples the seen rows as independent rows, although a text of the AMG/AraDepSu/DCAT10
reference part can appear in the reference parts of both folds that train on the source (148/613, 212/4,022, 89/1,979 rows).
Supplement Table S20 does the distinct-text resampling, but only for the second-platform re-run. This script gives the
same distinct-text interval for the registered runs, so Table 4 and S20 can be compared on the same footing.
Platforms and runs are NOT mixed: only the registered prediction files are read. No text is read (ids, labels, predictions).
Encoders: majority vote of five seeds; baseline: its single prediction. Seen = mean of the two folds' macro-F1 (as Table 4).
10,000 resamples, generator seed 20260101, unseen part resampled independently, two-sided percentile intervals,
Holm over the nine encoder-source cells (baseline reported separately, unadjusted).
Usage: python3 -I registered_loss_distinct_text_bootstrap.py PREDICTIONS_DIR OUT_CSV"""
import json, sys, csv, numpy as np
P, OUT = sys.argv[1], sys.argv[2]
B = 10000
SRC = ['AraDepSu', 'DCAT10', 'AMG']
ENC = {'AraBERT': 'aubmindlab_bert-base-arabertv02', 'MARBERT': 'UBC-NLP_MARBERT', 'CAMeLBERT': 'CAMeL-Lab_bert-base-arabic-camelbert-mix'}

def load_enc(pre, fold):
    runs = [json.load(open(f'{P}/{pre}__original__{fold}__seed{s}.json')) for s in range(1, 6)]
    out = {}
    for part in ('in_source_reference', 'test_unseen_source'):
        base = runs[0][part]['rows']
        keys = [(r[0], str(r[1])) for r in base]
        lab = np.array([r[2] for r in base])
        pred = []
        for r in runs:
            assert [(x[0], str(x[1])) for x in r[part]['rows']] == keys
            assert (np.array([x[2] for x in r[part]['rows']]) == lab).all()
            pred.append([x[3] for x in r[part]['rows']])
        out[part] = dict(keys=keys, lab=lab, vote=(np.array(pred).sum(0) >= 3).astype(int))
    return out

def load_base(fold):
    r = json.load(open(f'{P}/TFIDF_LR__original__{fold}.json'))
    out = {}
    for part in ('in_source_reference', 'test_unseen_source'):
        rows = r[part]['rows']
        out[part] = dict(keys=[(x[0], str(x[1])) for x in rows], lab=np.array([x[2] for x in rows]), vote=np.array([x[3] for x in rows]))
    return out

def f1m(lab, vote, w):
    tp = (w * ((lab == 1) & (vote == 1))).sum(-1); fn = (w * ((lab == 1) & (vote == 0))).sum(-1)
    fp = (w * ((lab == 0) & (vote == 1))).sum(-1); tn = (w * ((lab == 0) & (vote == 0))).sum(-1)
    return (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2

rng = np.random.default_rng(20260101)
res = []
for name in ['TF-IDF LR'] + list(ENC):
    L = {f: (load_base(f) if name == 'TF-IDF LR' else load_enc(ENC[name], f)) for f in SRC}
    for U in SRC:
        un = L[U]['test_unseen_source']
        ids = {}; seen = []
        for f in [x for x in SRC if x != U]:
            r = L[f]['in_source_reference']
            idx = [i for i, k in enumerate(r['keys']) if k[0] == U]
            for i in idx: ids.setdefault(r['keys'][i], len(ids))
            seen.append(dict(lab=r['lab'][idx], vote=r['vote'][idx], idx=np.array([ids[r['keys'][i]] for i in idx])))
        nu, nun = len(ids), len(un['lab'])
        n_rows = sum(len(s['lab']) for s in seen)
        pt_seen = float(np.mean([f1m(s['lab'], s['vote'], np.ones(len(s['lab']))) for s in seen]))
        pt_un = float(f1m(un['lab'], un['vote'], np.ones(nun)))
        accC, accR = [], []   # C: distinct-text clusters; R: independent rows (Table 4 style)
        for c0 in range(0, B, 250):
            nb = min(250, B - c0)
            ci = rng.integers(0, nu, (nb, nu)); cw = np.stack([np.bincount(r, minlength=nu) for r in ci]).astype(float)
            ui = rng.integers(0, nun, (nb, nun)); uw = np.stack([np.bincount(r, minlength=nun) for r in ui]).astype(float)
            mu = f1m(un['lab'], un['vote'], uw)
            accC.append(np.mean([f1m(s['lab'], s['vote'], cw[:, s['idx']]) for s in seen], 0) - mu)
            rs = []
            for s in seen:
                n = len(s['lab']); ri = rng.integers(0, n, (nb, n)); rw = np.stack([np.bincount(r, minlength=n) for r in ri]).astype(float)
                rs.append(f1m(s['lab'], s['vote'], rw))
            accR.append(np.mean(rs, 0) - mu)
        a, b = np.concatenate(accC), np.concatenate(accR)
        d = pt_seen - pt_un
        pC = min(1.0, 2 * min((a <= 0).mean(), (a >= 0).mean()) + 2 / (B + 1))
        pR = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()) + 2 / (B + 1))
        res.append(dict(model=name, unseen=U, seen_rows=n_rows, seen_distinct=nu, seen_f1=round(pt_seen, 4), unseen_f1=round(pt_un, 4), loss=round(d, 4),
                        distinct_lo=round(float(np.percentile(a, 2.5)), 4), distinct_hi=round(float(np.percentile(a, 97.5)), 4), p_distinct=pC,
                        rows_lo=round(float(np.percentile(b, 2.5)), 4), rows_hi=round(float(np.percentile(b, 97.5)), 4), p_rows=pR))
        print(res[-1], flush=True)
for key in ('p_distinct', 'p_rows'):
    sub = [r for r in res if r['model'] != 'TF-IDF LR']
    ps = np.array([r[key] for r in sub]); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for rank, i in enumerate(o):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1, run)
    for r, x in zip(sub, adj): r['holm_' + key[2:]] = round(float(x), 4)
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=sorted({k for r in res for k in r}, key=lambda k: list(res[-1]).index(k) if k in res[-1] else 99)); w.writeheader(); w.writerows(res)
