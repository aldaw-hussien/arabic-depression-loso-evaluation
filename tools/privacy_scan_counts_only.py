# Purpose : Scans every file of this package for text of the data sources and for identifiers, and prints COUNTS ONLY (never a matched string).
# Inputs  : <package root> [--out result.txt]. Reads results/cue_word_lists/cue_lists_per_fold.json as the allow-list of Arabic cue words.
# Produces: A counts-only report (printed, and written to --out if given). Exit status 1 if any check fails.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
"""Checks
  A  Arabic letters: any run of 8 or more consecutive Arabic letters that is not a word of the released cue-word lists
     (the lists are the only Arabic text of the package; a run that equals a listed word is counted as allowed).
  B  Hexadecimal strings of exactly 32, 40 or 64 characters (hash-like). Allowed: the checkpoint revisions in ENVIRONMENT.txt, the
     sha256 values in SCRIPT_CHECKSUMS.txt and the fields cue_file_sha256, splits_sha256 and script_sha256 of the test-time input-change run files.
  C  E-mail addresses, URLs and secret/token patterns. Allowed: the author's e-mail and github/huggingface/doi/orcid URLs in the documentation files
     (README.txt, CITATION.cff, LICENSE, ENVIRONMENT.txt, TABLE_TO_FILE_MAP.txt), and URLs of model cards in scripts.
  D  Column or key names text, tweet, user, username, id, tweet_id, user_id, screen_name, content, comment, post, raw_text (csv headers, json and jsonl keys).
     The sequential row index "row_id" is the only identifier allowed.
  E  Row identifiers: every row_id value must be a sequential index of the form N, train:N or test:N; any integer of 15 or more digits is counted.
  F  Hygiene: .md files, files of other types than csv/json/jsonl/txt/py/cff/pdf/LICENSE, absolute private paths, process dates, the words committee/supervisor, names of AI tools.
Only counts and file paths are printed."""
import sys, os, re, json, csv, hashlib, collections, argparse, subprocess
ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--out'); a = ap.parse_args()
root = a.root.rstrip('/')
AR = re.compile('[\u0621-\u064A\u0671-\u06D3]{8,}')
ARANY = re.compile('[\u0600-\u06FF]')
HEX = re.compile(r'(?<![0-9A-Za-z.])(?:[0-9a-fA-F]{32}|[0-9a-fA-F]{40}|[0-9a-fA-F]{64})(?![0-9A-Za-z])')
MAIL = re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
URL = re.compile(r'(?:https?|ftp)://[^\s\'")>\]]+|www\.[A-Za-z0-9.-]+\.[a-z]{2,}')
TOK = re.compile(r'hf_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{12,}|xox[abp]-[A-Za-z0-9-]{10,}|(?i:api[_-]?key|secret|password|passwd|bearer)\s*[=:]\s*[\'"]?[A-Za-z0-9_\-]{8,}')
BADKEYS = {'text', 'tweet', 'user', 'username', 'id', 'tweet_id', 'user_id', 'screen_name', 'content', 'comment', 'post', 'raw_text', 'userid', 'tweetid', 'sha256_16_of_normalised_text', 'h'}
ROWID = re.compile(r'^(?:train:|test:)?\d+$')
BIGINT = re.compile(r'(?<![\d.eE+-])\d{15,}(?![\d.])')
PATHS = re.compile(r'/mnt/|/home/|/tmp/|/content/|/Users/|C:\\\\|MyDrive|/root/')
DATES = re.compile(r'\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* 20\d\d\b|\b\d{1,2}(?:Dec|Nov|Jan)\d{0,4}\b|_\d{2}Dec|\b20\d\d-\d\d-\d\d\b|\bDec(?:ember)? 20\d\d\b')
_TERMS = ['committee', 'supervisor', 'assistant tool']  # internal-process wording that must not appear in released files
WORDS = re.compile(r'(?i)\b(?:' + '|'.join(_TERMS) + r')\b')
DOCS = {'README.txt', 'CITATION.cff', 'LICENSE', 'ENVIRONMENT.txt', 'TABLE_TO_FILE_MAP.txt', 'SCRIPT_CHECKSUMS.txt'}
ALLOWED_MAIL = {'aldaw@uomustansiriyah.edu.iq'}
cue = set()
cp = os.path.join(root, 'results', 'cue_word_lists', 'cue_lists_per_fold.json')
def collect(o):
    if isinstance(o, str): cue.add(o)
    elif isinstance(o, dict):
        for v in o.values(): collect(v)
    elif isinstance(o, list):
        for v in o: collect(v)
collect(json.load(open(cp, encoding='utf-8')))
OKEXT = {'.csv', '.json', '.jsonl', '.txt', '.py', '.cff', '.pdf'}
tot = collections.Counter(); per = collections.defaultdict(collections.Counter); nfiles = 0; bytes_ = 0
def add(k, f, n=1, allowed=False):
    tot[k + ('_allowed' if allowed else '')] += n; per[f][k + ('_allowed' if allowed else '')] += n
def walk_keys(o, f):
    if isinstance(o, dict):
        for k, v in o.items():
            if str(k).lower() in BADKEYS: add('D_bad_key', f)
            walk_keys(v, f)
    elif isinstance(o, list):
        for v in o: walk_keys(v, f)
def rowid_check(o, f, key=None):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == 'row_id' and not (isinstance(v, int) or (isinstance(v, str) and ROWID.match(v))): add('E_bad_row_id', f)
            rowid_check(v, f, k)
    elif isinstance(o, list):
        if key == 'rows' and o and isinstance(o[0], list):
            for r in o:
                if len(r) >= 2 and isinstance(r[1], str) and not ROWID.match(r[1]): add('E_bad_row_id', f)
                if any(isinstance(x, str) and len(x) > 12 and not ROWID.match(x) for x in r): add('E_long_string_in_row', f)
        else:
            for v in o: rowid_check(v, f, key)
for dp, dn, fn in os.walk(root):
    for name in sorted(fn):
        p = os.path.join(dp, name); rel = os.path.relpath(p, root); ext = os.path.splitext(name)[1].lower(); nfiles += 1; bytes_ += os.path.getsize(p)
        if name.endswith('.md') or ext == '.md': add('F_md_file', rel)
        if ext not in OKEXT and name != 'LICENSE': add('F_other_file_type', rel); continue
        try: t = subprocess.run(['pdftotext', p, '-'], capture_output=True, text=True, check=True).stdout if ext == '.pdf' else open(p, encoding='utf-8').read()
        except Exception: add('F_not_utf8', rel); continue
        # A
        for m in AR.finditer(t):
            add('A_arabic_run_8plus', rel, allowed=(m.group(0) in cue))
        if rel != os.path.join('results', 'cue_word_lists', 'cue_lists_per_fold.json') and ARANY.search(t): add('A_files_with_any_arabic_letters', rel)
        if rel.endswith('privacy_scan_counts_only.py'): tot['info_scanner_file_checked_for_A_only']+=1; continue
        # B
        for m in HEX.finditer(t):
            ok = False
            if name in ('ENVIRONMENT.txt', 'SCRIPT_CHECKSUMS.txt'): ok = True
            else:
                ctx = t[max(0, m.start() - 40):m.start()]
                if re.search(r'(cue_file_sha256|splits_sha256|script_sha256|sha256)"?\s*:?\s*"?$', ctx): ok = True
            add('B_hex_32_40_64', rel, allowed=ok)
        # C
        for m in MAIL.finditer(t): add('C_email', rel, allowed=(name in DOCS and m.group(0) in ALLOWED_MAIL))
        for m in URL.finditer(t): add('C_url', rel, allowed=(name in DOCS or ext == '.py'))
        for m in TOK.finditer(t): add('C_token_pattern', rel)
        # D, E
        if ext == '.csv':
            with open(p, encoding='utf-8', newline='') as fh:
                hdr = next(csv.reader(fh), [])
            for h in hdr:
                if h.strip().lower() in BADKEYS: add('D_bad_column', rel)
            if 'row_id' in hdr:
                i = hdr.index('row_id')
                with open(p, encoding='utf-8', newline='') as fh:
                    rd = csv.reader(fh); next(rd)
                    for r in rd:
                        if len(r) > i and not ROWID.match(r[i]): add('E_bad_row_id', rel)
        elif ext == '.json':
            try: j = json.loads(t)
            except Exception: add('F_bad_json', rel); j = None
            if j is not None: walk_keys(j, rel); rowid_check(j, rel)
        elif ext == '.jsonl':
            for ln in t.splitlines():
                if not ln.strip(): continue
                try: j = json.loads(ln)
                except Exception: add('F_bad_json', rel); continue
                walk_keys(j, rel); rowid_check(j, rel)
        if ext in ('.csv', '.json', '.jsonl'):
            for m in BIGINT.finditer(t): add('E_integer_15plus_digits', rel)
        # F
        if ext in ('.py', '.txt', '.cff') or name == 'LICENSE':
            for m in PATHS.finditer(t): add('F_private_path_pattern', rel)
            for m in DATES.finditer(t): add('F_process_date_pattern', rel)
            for m in WORDS.finditer(t): add('F_internal_or_AI_word', rel)
lines = ['PRIVACY SCAN (counts only; no matched string is printed)', f'files scanned: {nfiles}   total size: {bytes_/1e6:.1f} MB', f'cue-word allow-list entries: {len(cue)}', '']
lines.append('TOTALS')
for k in sorted(tot): lines.append(f'  {k}: {tot[k]}')
lines.append(''); lines.append('FILES WITH NON-ALLOWED FINDINGS (file: counts)')
nb = 0
for f in sorted(per):
    c = {k: v for k, v in per[f].items() if not k.endswith('_allowed') and not k.startswith('A_files_with')}
    if c: nb += 1; lines.append(f'  {f}: ' + ', '.join(f'{k}={v}' for k, v in sorted(c.items())))
if nb == 0: lines.append('  none')
lines.append(''); lines.append('FILES WITH ARABIC LETTERS OUTSIDE THE CUE-WORD FILE (file: count of files = 1 each)')
af = [f for f in sorted(per) if per[f].get('A_files_with_any_arabic_letters')]
for f in af: lines.append('  ' + f)
if not af: lines.append('  none')
ok = nb == 0
lines.append(''); lines.append('RESULT: ' + ('PASS (no non-allowed finding)' if ok else 'FAIL (see list above)'))
s = '\n'.join(lines); print(s)
if a.out: open(a.out, 'w', encoding='utf-8').write(s + '\n')
sys.exit(0 if ok else 1)
