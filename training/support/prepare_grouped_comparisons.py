"""Assemble paired test measurements at validation-selected settings on Sobolev."""
import argparse
import configparser
import json
from pathlib import Path

import numpy as np

from result_discovery import discover_result_pairs
from summarize_validation_selection import digest, parameter_axes


def checked(path, expected):
    actual = digest(path)
    if expected is not None and expected != actual:
        raise ValueError(f"Hash mismatch: {path}")
    return actual


def select(scores, test, axes, eps, variance, interior):
    rows = []
    for i, budget in enumerate(eps):
        surface = scores[..., i]
        if interior and np.isclose(budget, 10):
            epochs = axes[0][1]
            eligible = (epochs > epochs.min()) & (epochs < epochs.max())
            if not eligible.any():
                raise ValueError("No interior epoch")
            mask = eligible.reshape((-1,) + (1,) * (surface.ndim - 1))
            surface = np.where(mask, surface, np.inf)
        coord = np.unravel_index(surface.argmin(), surface.shape)
        reps = test[(slice(None), *coord, i)] / variance
        rows.append(dict(epsilon=budget, chosen={name: v[k].item() for (name, v), k in zip(axes, coord)},
                         validation=float(surface[coord] / variance), test_repetitions=reps.tolist(),
                         mean=float(reps.mean()), ci95=float(1.96 * reps.std(ddof=0) / np.sqrt(len(reps)))))
    return rows


def experiment(root, exp, archive, dense):
    synthetic = exp in (20, 40, 41)
    puma = exp in (24, 25, 27)
    if synthetic or puma:
        work = Path('revision_runs_20261105') / f"{'puma' if puma else 'synthetic'}_exp{exp}"
    else:
        work = Path('revision_runs_20261109') / f'classification_exp{exp}'
    folder = Path(f'Experiment_{exp}')
    evidence = archive / 'analyzer_outputs' / work / folder / 'Results/analysis/analysis_inputs.json'
    if int(next((archive / 'analyzer_outputs' / work).glob('*.rc')).read_text()) != 0:
        raise ValueError(f'Analyzer failed for {exp}')
    manifest = json.loads(evidence.read_text())
    assert not manifest['discovery_warnings']
    config = configparser.ConfigParser()
    config.read(root / work / folder / 'experiment_settings.ini')
    dtype = config['General']['data_type']
    # Epsilon expressions in the archived configs include fractional powers of ten.
    from fractions import Fraction
    def epsilon(value):
        if '**' in value:
            base, exponent = value.split('**')
            return float(base) ** float(Fraction(exponent.strip(' ()')))
        return float(value)
    eps = [epsilon(v.strip()) for v in config['General']['epsilon_list'].split(',')]
    variance = 1.
    norm = None
    if puma:
        source = Path(dtype) / 'data_to_use.npy'
        variance = float(np.var(np.load(root / source)[:, :, 0]))
        assert np.isfinite(variance) and variance > 0
        norm = dict(path=str(source), sha256=digest(root / source), variance=variance)
    methods = []
    sources = [work / folder] if synthetic else [work / folder, folder]
    for source in sources:
        revised = source != folder
        grid = source / 'parameter_generation/parameters.npz'
        expected = manifest['parameters']['sha256'] if revised else dense[exp]['parameter_sha256']
        grid_hash = checked(root / grid, expected)
        hashes = {}
        if revised:
            hashes.update({Path(v['path']).name: v['sha256'] for v in manifest['inputs']})
        else:
            for v in dense[exp]['selected_pairs']:
                for split in ('validation','test'):
                    hashes[Path(v[split]).name] = v[split + '_sha256']
        pairs = discover_result_pairs(root / source / 'Results').selected
        for (algo, feature, split, loss), info in pairs.items():
            if split != 'val' or algo not in {'Baseline','Noisy_SGD','Closed_Form','ObjPert'}:
                continue
            if not revised and algo == ('Baseline' if puma else 'Noisy_SGD'):
                continue
            paths = [source / 'Results' / pairs[algo, feature, s, loss]['file'] for s in ('val','test')]
            shas = [checked(root / p, hashes.get(p.name)) for p in paths]
            if revised and any(p.name not in hashes for p in paths):
                raise ValueError(f'Unrecorded input in {source}')
            val, test = [np.load(root / p, mmap_mode='r') for p in paths]
            with np.load(root / grid) as params:
                axes = parameter_axes(algo, params, feature)
            assert val.shape == test.shape == (10, *(len(a) for _,a in axes), len(eps)), paths
            assert np.isfinite(val).all() and np.isfinite(test).all(), paths
            scores = val.mean(axis=0)
            full = select(scores, test, axes, eps, variance, False)
            restricted = not (puma or synthetic) and algo == 'Noisy_SGD'
            primary = select(scores, test, axes, eps, variance, True) if restricted else full
            methods.append(dict(key=[algo,feature,loss], grid=str(grid),grid_sha256=grid_hash,
                                axes={n:v.tolist() for n,v in axes}, paths=list(map(str,paths)),
                                sha256=shas, primary=primary, unrestricted=full))
    if len(methods) != 14 or len({tuple(m['key']) for m in methods}) != 14:
        raise ValueError(f'Unexpected method inventory for {exp}: {[m["key"] for m in methods]}')
    return dict(dataset=dtype, epsilons=eps, normalization=norm, methods=methods)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--archive',type=Path,default=Path('docs/revision_20261109'))
    parser.add_argument('--output',type=Path,default=Path('grouped_comparisons/curves.json'))
    args = parser.parse_args(argv)
    dense = {x['experiment']:x for x in json.loads((args.archive/'real_data_dense_audit.json').read_text())}
    results = {e:experiment(args.root,e,args.archive,dense) for e in (20,40,41,24,25,27,28,30,34)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(experiments=results),indent=2)+'\n')


if __name__ == '__main__':
    main()
