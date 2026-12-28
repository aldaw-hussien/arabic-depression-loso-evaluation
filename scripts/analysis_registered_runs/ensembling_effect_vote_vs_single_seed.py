# Purpose : How much of the encoder-versus-baseline difference is due to the five-seed vote (single seeds against the baseline).
# Inputs  : <predictions dir> <out csv>.
# Produces: results/registered_run_analyses/ensembling_effect_registered.csv. Section 4.1 (text).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Additional, NOT registered. How much of the encoder-versus-baseline difference on the unseen source is ensembling?

The paper compares five-seed majority votes (encoders) with ONE TF-IDF logistic-regression model and says that "part of the
difference measures ensembling" without a number. From the REGISTERED prediction files (no text, no retraining) this script reports,
for each encoder and held-out source: the macro-F1 of each single seed, their mean, the five-seed vote, the gain of the vote over the
mean single seed, and the paired difference (single seed minus baseline) with a 95% paired percentile bootstrap interval
(2,000 resamples, generator seed 20260101) for the WEAKEST seed. Registered runs only; no platform is mixed.
Usage: python3 -I ensembling_effect_vote_vs_single_seed.py PREDICTIONS_DIR OUT_CSV"""
import json, sys, csv, numpy as np
P, OUT = sys.argv[1], sys.argv[2]
SRC = ['AraDepSu', 'DCAT10', 'AMG']
ENC = {'AraBERT': 'aubmindlab_bert-base-arabertv02', 'MARBERT': 'UBC-NLP_MARBERT', 'CAMeLBERT': 'CAMeL-Lab_bert-base-arabic-camelbert-mix'}
def f1m(lab, pr, w):
    tp = (w * ((lab == 1) & (pr == 1))).sum(-1); fn = (w * ((lab == 1) & (pr == 0))).sum(-1)
    fp = (w * ((lab == 0) & (pr == 1))).sum(-1); tn = (w * ((lab == 0) & (pr == 0))).sum(-1)
    return (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2
rng = np.random.default_rng(20260101); out = []
for U in SRC:
    b = json.load(open(f'{P}/TFIDF_LR__original__{U}.json'))['test_unseen_source']['rows']
    keys = [(r[0], str(r[1])) for r in b]; lab = np.array([r[2] for r in b]); bp = np.array([r[3] for r in b])
    n = len(lab); ix = rng.integers(0, n, (2000, n)); W = np.stack([np.bincount(r, minlength=n) for r in ix]).astype(float)
    fb = f1m(lab, bp, np.ones(n)); fbw = f1m(lab, bp, W)
    for e, pre in ENC.items():
        runs = [json.load(open(f'{P}/{pre}__original__{U}__seed{s}.json'))['test_unseen_source']['rows'] for s in range(1, 6)]
        for r in runs: assert [(x[0], str(x[1])) for x in r] == keys
        pr = np.array([[x[3] for x in r] for r in runs]); vote = (pr.sum(0) >= 3).astype(int)
        f_seed = [float(f1m(lab, p, np.ones(n))) for p in pr]; f_vote = float(f1m(lab, vote, np.ones(n)))
        wk = int(np.argmin(f_seed)); d = f1m(lab, pr[wk], W) - fbw
        out.append(dict(unseen=U, encoder=e, baseline=round(float(fb), 4), seed_min=round(min(f_seed), 4), seed_mean=round(float(np.mean(f_seed)), 4), seed_max=round(max(f_seed), 4),
                        vote=round(f_vote, 4), vote_gain_over_mean_seed=round(f_vote - float(np.mean(f_seed)), 4),
                        weakest_seed_minus_baseline=round(min(f_seed) - float(fb), 4), ci_lo=round(float(np.percentile(d, 2.5)), 4), ci_hi=round(float(np.percentile(d, 97.5)), 4),
                        vote_minus_baseline=round(f_vote - float(fb), 4)))
        print(out[-1])
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
