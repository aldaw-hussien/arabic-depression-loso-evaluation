# Purpose : Test-time input changes (diacritics, letter variants, deletion of listed words) for trained encoders, storing predictions and margins.
# Inputs  : --clean, --splits, --cues, --out, --model, --checkpoint dir.
# Produces: results/stored_scores/test_time_input_changes/*. Table S23.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Paper Two - leave-one-source-out encoders scored under test-time ORTHOGRAPHIC input changes (no retraining per condition; no text is written to any output).

Why: the approved word-removal analysis matches the original spelling only, so spelling variants of a listed word survive (2% to 10% of the occurrences of the clinical terms, 1% to 16% of the dialect and function words)
and diacritics are not matched; the paper therefore called its test-time effect a lower bound. This script MEASURES what the trained encoder does when
  (a) the diacritics and tatweel are stripped, the alef and ya variants are unified, or both (the paper's own normalisation constants, as in leakage_audit_character_similarity.py), and
  (b) the words of each approved cue set are deleted by a VARIANT-AWARE rule (a token is deleted if its normalised form equals the normalised form of a listed word, so diacritised and alef/ya variants are caught),
      next to the approved EXACT rule (the paper's word definition, as in finetune_loso_stored_scores.py) which is re-run here as a built-in control.
Every condition is applied to the held-out source only for deletions, and to the held-out source, the in-source reference part and the extra test set (Alhuri) for the text normalisations.

Protocol: the training part (data order, seeds, hyper-parameters, class-weighted loss, 3 epochs, best epoch chosen on the VALIDATION part only, fp16) is the code of finetune_loso_stored_scores.py, except that the per-epoch score on a fixed sample of training texts is not computed (it draws no random numbers from the training generators, so the training itself is unchanged); the trained
best-epoch model is scored once per condition, so a condition never touches the training. The condition 'original' is the unmodified text; its hard predictions can be compared with the registered predictions (--check_dir, the folder of the registered probability files).

Output: one JSON per (model, fold, seed): <out>/<model>__ortho__<fold>__seed<seed>.json  (resumable; an existing file is skipped; a file made with other settings stops the run).
Per part: labels and (source,row_id) once; per condition: macro-F1, AUROC, the hard prediction and the logit margin of every row, and for deletions how many texts and tokens changed.
A condition that changes no text of a part reuses the 'original' scores of that part (exactly equal by construction) and is marked 'identical_to_original'.

Usage: python3 finetune_loso_test_time_input_changes.py --clean clean_sources_INTERNAL_not_for_release.csv --splits split_lists.csv --cues cue_lists_per_fold.json --out <dir> --model UBC-NLP/MARBERT
       --folds AraDepSu DCAT10 AMG --seeds 1 2 3 --fp16 [--check_dir predictions] [--smoke] [--selftest]
--selftest runs only the built-in text-rule tests (no data, no model) and exits."""
import argparse, hashlib, json, os, re, sys, time, unicodedata
import numpy as np

SCRIPT_VERSION = 'orthographic_eval_v2'
TOK = re.compile(r'[\u0621-\u064A]{2,}')                       # the paper's word definition (finetune_loso_stored_scores.py, cue-list builder)
WORDX = re.compile(r'[\u0621-\u0670\u06D6-\u06ED]{2,}')         # a word that may carry diacritics, tatweel and Quranic marks
TASH = re.compile('[\u064B-\u0670\u06D6-\u06ED\u0640]')         # the paper's diacritic and tatweel class (leakage_audit_character_similarity.py)
ALEF = re.compile('[\u0623\u0625\u0622\u0671]')


def strip_marks(t):
    return TASH.sub('', t)


def unify_letters(t):
    return ALEF.sub('\u0627', t).replace('\u0649', '\u064a')


def normalise_full(t):
    return unify_letters(strip_marks(unicodedata.normalize('NFKC', t)))


def norm_word(w):
    return unify_letters(strip_marks(w))


TRANSFORMS = {'original': lambda t: t, 'strip_diacritics': strip_marks, 'unify_letters': unify_letters, 'normalise_full': normalise_full}
CUE_SETS = ['clinical', 'feeling_symptom', 'dialect_function', 'all_listed']


def delete_exact(text, words):
    return TOK.sub(lambda m: '' if m.group(0) in words else m.group(0), text)


def delete_variant(text, norm_words):
    def repl(m):
        k = norm_word(m.group(0))
        return '' if (len(k) >= 2 and k in norm_words) else m.group(0)
    return WORDX.sub(repl, text)


def count_tokens(texts, words=None, norm_words=None):
    """(texts changed, tokens removed, all word tokens) for the exact rule (words) or the variant-aware rule (norm_words)."""
    changed = removed = total = 0
    for t in texts:
        if norm_words is None:
            toks = TOK.findall(t); k = sum(w in words for w in toks)
        else:
            toks = WORDX.findall(t); k = sum((len(norm_word(w)) >= 2 and norm_word(w) in norm_words) for w in toks)
        total += len(toks); removed += k; changed += (k > 0)
    return changed, removed, total


def selftest():
    d = '\u064e'                                                   # fatha
    assert strip_marks('كَتَبَ') == 'كتب' and strip_marks('الـــله') == 'الله', 'strip_marks'
    assert unify_letters('أإآٱ') == 'اااا' and unify_letters('على') == 'علي' and unify_letters('مدرسة') == 'مدرسة', 'unify_letters (ta marbuta must stay)'
    assert normalise_full(strip_marks('إِكْتِئَاب')) == normalise_full('إكتئاب') == 'اكتئاب', 'normalise_full'
    for f in TRANSFORMS.values():
        s = 'أَنَا حزين جدًّا'; assert f(f(s)) == f(s), 'idempotence'
    words = {'اكتئاب', 'حزين'}; nw = {norm_word(w) for w in words}
    assert delete_exact('أنا حزين و اكتئاب', words) == 'أنا  و ', 'exact deletion keeps the paper rule'
    s = 'أنا حَزين و إكتئاب و اكتئاب و حزينه'
    out = delete_variant(s, nw)
    assert out == 'أنا  و  و  و حزينه', 'variant deletion removes diacritised and hamza variants but not a different word: ' + out
    assert delete_exact(s, words) != out, 'variant rule must catch more than the exact rule on this example'
    assert delete_variant('ماحزين', nw) == 'ماحزين', 'a longer word that merely contains a listed word is kept'
    assert delete_variant('x' + d, nw) == 'x' + d, 'non-Arabic text is untouched'
    assert count_tokens(['أنا حَزين'], words)[1] == 0 and count_tokens(['أنا حَزين'], norm_words=nw)[1] == 1, 'counts'
    return True


def safe_auroc(y, m):
    """AUROC, or NaN when the part has a single class (only possible in a smoke subsample)."""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, m)) if len(set(int(v) for v in y)) == 2 else float('nan')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean'); ap.add_argument('--splits'); ap.add_argument('--cues'); ap.add_argument('--out'); ap.add_argument('--model')
    ap.add_argument('--folds', nargs='+', default=['AraDepSu', 'DCAT10', 'AMG']); ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--max_len', type=int, default=128)
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--fp16', action='store_true'); ap.add_argument('--check_dir', default=None); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    selftest()
    print('selftest ok', SCRIPT_VERSION, flush=True)
    if a.selftest:
        return
    import pandas as pd, torch
    from sklearn.metrics import f1_score
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    os.makedirs(a.out, exist_ok=True); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    df = pd.read_csv(a.clean, encoding='utf-8-sig'); df['text'] = df.text.astype(str); sp = pd.read_csv(a.splits)
    df['k'] = list(zip(df.source, df.row_id.astype(str))); idx = {k: i for i, k in enumerate(df.k)}
    cues = json.load(open(a.cues))
    for f in a.folds:
        assert f in cues, f'no cue lists for fold {f}'
        for s in CUE_SETS:
            assert s in cues[f] and len(cues[f][s]) > 0, f'cue set {s} missing or empty for fold {f}'
        assert set(cues[f]['all_listed']) == set().union(*[set(cues[f][s]) for s in CUE_SETS[:3]]), f'cue classes do not add up to the 50-word list in fold {f}'
    provenance = {'script': SCRIPT_VERSION, 'script_sha256': sha256(os.path.abspath(__file__)), 'cue_file_sha256': sha256(a.cues), 'clean_file_sha256': sha256(a.clean), 'splits_sha256': sha256(a.splits)}

    def part(f, p):
        s = sp[(sp.fold_test_source == f) & (sp.part == p)]; d = df.iloc[[idx[(x, str(y))] for x, y in zip(s.source, s.row_id)]].copy()
        if a.smoke: d = d.sample(min(len(d), 96), random_state=0)
        return d

    tk = AutoTokenizer.from_pretrained(a.model)

    def enc(texts): return tk(list(texts), truncation=True, max_length=a.max_len, padding=True, return_tensors='pt')

    @torch.no_grad()
    def predict(model, texts):
        """hard prediction = argmax of the logits (identical to finetune_loso_stored_scores.py); score = logit margin l1-l0."""
        model.eval(); H = []; M = []; texts = list(texts)
        for i in range(0, len(texts), 128):
            b = enc(texts[i:i + 128]); b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(dev, enabled=a.fp16 and dev == 'cuda'): lg = model(**b).logits
            lg = torch.nan_to_num(lg.float(), nan=0.0, posinf=30.0, neginf=-30.0); H.append(lg.argmax(-1).cpu()); M.append((lg[:, 1] - lg[:, 0]).cpu())
        return torch.cat(M).numpy().astype(np.float64), torch.cat(H).numpy()

    tag = a.model.replace('/', '_').replace('\\', '_').strip('_') if os.path.isabs(a.model) else a.model.replace('/', '_')
    hparams = {'lr': a.lr, 'bs': a.bs, 'max_len': a.max_len, 'epochs': a.epochs, 'fp16': a.fp16}
    for f in a.folds:
        P = {p: part(f, p) for p in ['train', 'validation', 'in_source_reference', 'test_unseen_source', 'extra_test_Alhuri']}
        words = {s: set(cues[f][s]) for s in CUE_SETS}; norm_words = {s: {norm_word(w) for w in words[s]} for s in CUE_SETS}
        for seed in a.seeds:
            fn = f'{a.out}/{tag}__ortho__{f}__seed{seed}.json'
            if os.path.exists(fn):
                old = json.load(open(fn))
                if old.get('hparams') != hparams or old.get('smoke', False) != a.smoke or old.get('provenance', {}).get('cue_file_sha256') != provenance['cue_file_sha256']:
                    raise SystemExit('STALE ' + fn + ' was made with other settings, another cue file or as a smoke run; move it aside')
                print('skip', fn); continue
            torch.manual_seed(seed); np.random.seed(seed); t0 = time.time()
            # ---- training: identical to finetune_loso_stored_scores.py ----
            model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01); tr = P['train'].reset_index(drop=True); n = len(tr); steps = a.epochs * ((n + a.bs - 1) // a.bs)
            sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); y = torch.tensor(tr.label_A.values)
            cw = torch.tensor(len(tr) / (2 * np.bincount(tr.label_A.values)), dtype=torch.float).to(dev); lossf = torch.nn.CrossEntropyLoss(weight=cw)
            scaler = torch.cuda.amp.GradScaler(enabled=a.fp16 and dev == 'cuda'); best = (-1, None, None); log = []
            for ep in range(a.epochs):
                model.train(); perm = np.random.permutation(n); tl = 0.0
                for i in range(0, n, a.bs):
                    j = perm[i:i + a.bs]; b = enc(tr.text.iloc[j]); b = {k: v.to(dev) for k, v in b.items()}
                    with torch.autocast(dev, enabled=a.fp16 and dev == 'cuda'): loss = lossf(model(**b).logits.float(), y[j].to(dev))
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); tl += float(loss.detach()) * len(j)
                vm_, vh_ = predict(model, P['validation'].text); vf = f1_score(P['validation'].label_A, vh_, average='macro')
                log.append({'epoch': ep + 1, 'train_loss': round(tl / n, 5), 'validation_macro_f1': round(float(vf), 4), 'validation_auroc': round(safe_auroc(P['validation'].label_A.values, vm_), 4)})
                if vf > best[0]: best = (vf, ep + 1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            model.load_state_dict(best[2])
            # ---- scoring under each condition (the trained model is not changed) ----
            rec = {'model': a.model, 'fold': f, 'seed': seed, 'best_epoch': best[1], 'validation_macro_f1': round(float(best[0]), 4), 'epoch_log': log, 'hparams': hparams, 'smoke': bool(a.smoke), 'provenance': provenance,
                   'env': {'torch': torch.__version__, 'device': (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'), 'transformers': __import__('transformers').__version__},
                   'cue_set_sizes': {s: len(words[s]) for s in CUE_SETS}, 'cue_set_distinct_normalised_forms': {s: len(norm_words[s]) for s in CUE_SETS}, 'parts': {}}
            for pname in ['test_unseen_source', 'in_source_reference', 'extra_test_Alhuri']:
                d = P[pname]; yy = d.label_A.values; texts = list(d.text)
                base_m, base_h = predict(model, texts)
                entry = {'n': len(d), 'labels': [int(v) for v in yy], 'ids': [[s, str(r)] for s, r in zip(d.source, d.row_id)], 'conditions': {}}

                def put(name, m, h, extra=None, identical=False):
                    entry['conditions'][name] = {'macro_f1': round(float(f1_score(yy, h, average='macro')), 4), 'auroc': round(safe_auroc(yy, m), 4), 'identical_to_original': identical,
                                                 'pred': [int(v) for v in h], 'margin': [float(np.float32(v)) for v in m]}
                    if extra: entry['conditions'][name].update(extra)

                put('original', base_m, base_h)
                for cname, fn_ in TRANSFORMS.items():
                    if cname == 'original': continue
                    new = [fn_(t) for t in texts]; ch = sum(x != t for x, t in zip(new, texts))
                    if ch == 0: put(cname, base_m, base_h, {'texts_changed': 0}, True)
                    else:
                        m_, h_ = predict(model, new); put(cname, m_, h_, {'texts_changed': int(ch), 'share_texts_changed': round(ch / max(len(texts), 1), 4)})
                if pname == 'test_unseen_source':
                    for s in CUE_SETS:
                        for rule, deleter, counter in (('exact', lambda t, s=s: delete_exact(t, words[s]), lambda s=s: count_tokens(texts, words=words[s])),
                                                       ('variant', lambda t, s=s: delete_variant(t, norm_words[s]), lambda s=s: count_tokens(texts, norm_words=norm_words[s]))):
                            ch, rm, tot = counter(); new = [deleter(t) for t in texts]
                            extra = {'texts_changed': int(ch), 'share_texts_changed': round(ch / max(len(texts), 1), 4), 'tokens_removed': int(rm), 'share_tokens_removed': round(rm / max(tot, 1), 5), 'n_cue_words': len(words[s])}
                            if sum(x != t for x, t in zip(new, texts)) == 0: put(f'delete_{rule}_{s}', base_m, base_h, extra, True)
                            else:
                                m_, h_ = predict(model, new); put(f'delete_{rule}_{s}', m_, h_, extra)
                rec['parts'][pname] = entry
            if a.check_dir:   # agreement of the unmodified-text hard predictions with the registered ones (probability files of finetune_loso_stored_scores.py; matched on source and row_id)
                cf = f'{a.check_dir}/{tag}__probs__{f}__seed{seed}.json'
                if os.path.exists(cf):
                    old = json.load(open(cf)); rec['check'] = {}
                    for k in ['in_source_reference', 'test_unseen_source', 'extra_test_Alhuri']:
                        om = {(r[0], str(r[1])): int(r[4]) for r in old[k]['rows']}; ids = rec['parts'][k]['ids']; pr = rec['parts'][k]['conditions']['original']['pred']
                        hit = [(om[(s_, r_)] == p_) for (s_, r_), p_ in zip(ids, pr) if (s_, r_) in om]
                        rec['check'][k] = {'rows_matched': len(hit), 'rows_new': len(ids), 'agreement': round(float(np.mean(hit)), 4) if hit else None}
                else:
                    rec['check_missing'] = cf
            rec['seconds'] = round(time.time() - t0)
            json.dump(rec, open(fn + '.tmp', 'w')); os.replace(fn + '.tmp', fn)
            u = rec['parts']['test_unseen_source']['conditions']
            print(f, seed, 'epoch', rec['best_epoch'], 'unseen F1 original', u['original']['macro_f1'], {k: v['macro_f1'] for k, v in u.items() if k in ('normalise_full', 'delete_exact_clinical', 'delete_variant_clinical')},
                  rec.get('check', {}).get('test_unseen_source', {}).get('agreement', ''), rec['seconds'], 's', flush=True)
            del model, opt, sch, scaler, best; import gc; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
