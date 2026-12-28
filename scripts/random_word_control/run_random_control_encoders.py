# Purpose : Retrains the encoders on the three folds with a random word list removed.
# Inputs  : --cond all50|clinical|dialect, --root.
# Produces: Per-run files (not released); summarised by analyse_random_control_*.py.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Runs the random-word control (see make_random_word_lists.py for the fixed design). Resumable: finished runs are skipped by finetune_loso_encoders.py.
For each draw d of a condition, every encoder is retrained on the three folds with the random list d removed (training and evaluation texts)
and fine-tuning seed d. Output: <out>/<condition>_draw<d>/<model>_cueRemoved__<fold>__seed<d>.json
Usage (T4 runtime): python3 run_random_control_encoders.py --cond all50 --root <work folder holding the scripts, the private cleaned file, split_lists.csv and the random word lists> [--draws 1 2 3 4 5] [--dry]"""
import argparse,os,subprocess,time
ap=argparse.ArgumentParser(); ap.add_argument('--cond',required=True,choices=['all50','clinical','dialect']); ap.add_argument('--root',required=True)
ap.add_argument('--draws',nargs='+',type=int,default=[1,2,3,4,5]); ap.add_argument('--dry',action='store_true'); a=ap.parse_args()
MODELS=['aubmindlab/bert-base-arabertv02','UBC-NLP/MARBERT','CAMeL-Lab/bert-base-arabic-camelbert-mix']; t0=time.time()
for d in a.draws:
    out=f'{a.root}/randctl/{a.cond}_draw{d}'; os.makedirs(out,exist_ok=True)
    for m in MODELS:
        cmd=['python3',f'{a.root}/finetune_loso_encoders.py','--clean',f'{a.root}/rebuilt/clean_sources_INTERNAL_not_for_release.csv','--splits',f'{a.root}/split_lists.csv',
             '--cues',f'{a.root}/randctl_lists/random_{a.cond}_draw{d}.json','--out',out,'--model',m,'--folds','AraDepSu','DCAT10','AMG','--seeds',str(d),'--cue_removed','--fp16']
        print(f'[{(time.time()-t0)/60:.0f} min] {a.cond} draw {d} {m}',flush=True)
        if not a.dry: subprocess.run(cmd,check=True)
print('done',a.cond,flush=True)
