# Purpose : Shared reader of the stored-score files (checks seeds, rows and recipes).
# Inputs  : Imported by the analyses of stored scores.
# Produces: No output.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Shared read-only loader for the stored leave-one-source-out probability files (CPU, no text).
Imported by the analysis scripts of this folder. One or several result folders can be given, separated by commas:
this is how a model whose runs sit on two platforms (for example AraBERT) is READ as one set without merging or copying any folder.
Safeguards (every one fails loudly instead of skipping):
  - no smoke-run files; one recipe (hyper-parameters) per model; one file per (model, fold, seed) over all folders (a duplicate is an error);
  - every fold of a model has the same seed set (at least three seeds); every seed scores the same rows in the same order;
  - the folder each file came from is kept, so the platform composition can be reported."""
import glob
import json


def load_runs(folders, min_seeds=3):
    runs, origin, recipe = {}, {}, {}
    for folder in folders.split(','):
        for path in sorted(glob.glob(folder + '/*__probs__*__seed*.json')):
            with open(path) as handle:
                run = json.load(handle)
            assert not run.get('smoke'), 'smoke-run file in the results folder: ' + path
            key = (run['model'], run['fold'], run['seed'])
            assert key not in origin, f'duplicate run {key}: {origin[key]} and {folder}'
            origin[key] = folder
            signature = json.dumps(run['hparams'], sort_keys=True)
            assert recipe.setdefault(run['model'], signature) == signature, f"{run['model']}: more than one recipe in the folders given"
            runs.setdefault((run['model'], run['fold']), []).append(run)
    assert runs, 'no result files found in: ' + folders
    for key in runs:
        runs[key].sort(key=lambda run: run['seed'])
    for model in {m for m, _ in runs}:
        seed_sets = {tuple(r['seed'] for r in rs) for (m, _), rs in runs.items() if m == model}
        assert len(seed_sets) == 1, f'{model}: folds have different seed sets {seed_sets}'
        assert len(next(iter(seed_sets))) >= min_seeds, f'{model}: fewer than {min_seeds} seeds'
    return runs, origin


def part_arrays(runs_of_fold, part):
    """labels, source names, hard predictions (seeds x rows) and margins (seeds x rows) of one part; checks identical row order across seeds."""
    import numpy as np
    first = runs_of_fold[0][part]['rows']
    ids = [(row[0], str(row[1])) for row in first]
    assert len(set(ids)) == len(ids), 'duplicate (source, row_id) inside ' + part
    for run in runs_of_fold[1:]:
        assert [(row[0], str(row[1])) for row in run[part]['rows']] == ids, 'row order differs between seeds in ' + part
    labels = np.array([row[3] for row in first])
    sources = np.array([row[0] for row in first])
    hard = np.array([[row[4] for row in run[part]['rows']] for run in runs_of_fold])
    margin = np.array([[row[5] for row in run[part]['rows']] for run in runs_of_fold])
    return labels, sources, hard, margin
