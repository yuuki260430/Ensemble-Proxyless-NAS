# Ensemble accuracy split by whether the members' last searchable layer (stage 6, arch[20]) is the same or differs.
# Under the orthogonality term (Exp9) the pooled-feature CKA collapses only for pairs whose last layer differs, while
# the logits barely change (supernet_output_diversity.py, supernet_cka_rowspace.py); this checks the accuracy.
# No training and no model is run: uses the cached member probabilities.
#
# Members:
#   fine-tuned / scratch (test, 10,000): Exp10/probs_test.pt (cka_selection_analysis.py), conditions as
#     finetune_analysis.py (scratch = Exp7 200 ep, ft8 / ft9 = 100 ep from the Exp8 / Exp9 supernet, scratch100)
#   supernet paths (valid, 5,000): Exp10/supernet_ens/<exp>.pt (supernet_ensemble_acc.py), if present
# Ensembles (softmax average):
#   pairs : the 136 pairs of the 17 archs, same last op (62) / different (74)
#   K = 4 : the 1,446 subsets within +-5% of 4 x 84.6M MACs (finetune_analysis.py), grouped by the number of distinct
#           last ops among the 4 members
# Per group: mean ensemble accuracy, mean member accuracy, gain = ensemble - member mean; Exp9 - Exp8 (ft9 - ft8)
# with a paired bootstrap over the evaluation images (the same resampled images for both, B = 2,000, seed 0).
#
# usage: cd search && uv run python ensemble_by_lastlayer.py --out ../Exp10/ensemble_by_lastlayer.json
import argparse
import itertools
import json
import os

import numpy as np
import torch

from cifar10_ensemble_eval import run_setting, build_loader

parser = argparse.ArgumentParser()
parser.add_argument('--out', type=str, required=True)
parser.add_argument('--B', type=int, default=2000)
args = parser.parse_args()
ROOT = os.path.abspath('..')
J = json.load(open(os.path.join(ROOT, 'Exp10/finetune_analysis.json')))
md = {c: eval(v) if isinstance(v, str) else v for c, v in J['model_dirs'].items()}
arch_dirs, F, T = J['arch_dirs'], np.array(J['flops_M']), J['target_macs']
common = json.load(open(os.path.join(ROOT, 'Exp7/zero_all_analysis.json')))
archs = [common['archs'][common['dirs'].index(d)] for d in arch_dirs]
last = [a[20] for a in archs]
pairs = list(itertools.combinations(range(17), 2))
subsets = [s for s in itertools.combinations(range(17), 4) if abs(F[list(s)].sum() - T) / T <= 0.05]
assert len(subsets) == J['n_subsets'] == 1446
groups = {
    'pair': {'same_last': [p for p in pairs if last[p[0]] == last[p[1]]],
             'diff_last': [p for p in pairs if last[p[0]] != last[p[1]]]},
    'k4': {'n_last_ops_%d' % n: [s for s in subsets if len({last[i] for i in s}) == n] for n in (1, 2, 3)},
}
groups['k4']['some_diff'] = [s for s in subsets if len({last[i] for i in s}) > 1]
assert len(groups['pair']['same_last']) == 62 and len(groups['pair']['diff_last']) == 74


def correct_tables(P, y, members):
    """ per-image correctness of single members and of every pair / K=4 ensemble (bool, images on axis 1) """
    P = torch.stack([P[d].float() for d in members])
    single = (P.argmax(2) == y).numpy()
    tab = {'pair': np.stack([(P[list(p)].mean(0).argmax(1) == y).numpy() for p in pairs]),
           'k4': np.stack([(P[list(s)].mean(0).argmax(1) == y).numpy() for s in subsets])}
    return single, tab


def summarize(single, tab, idx_of):
    out = {}
    for kind, g in groups.items():
        out[kind] = {}
        for name, members_list in g.items():
            if not members_list:
                continue
            rows = [idx_of[kind][m] for m in members_list]
            ens = 100 * tab[kind][rows].mean(1)
            mem = np.array([100 * single[list(m)].mean() for m in members_list])
            out[kind][name] = {'n': len(members_list), 'ens_mean': float(ens.mean()), 'ens_std': float(ens.std()),
                               'member_mean': float(mem.mean()), 'gain_mean': float((ens - mem).mean())}
    return out


def boot_diff(a, b, idx_of, rng):
    """ (b - a) group means with a paired bootstrap over images; a, b = (single, tab) """
    n_img = a[0].shape[1]
    draws = [rng.randint(0, n_img, n_img) for _ in range(args.B)]
    out = {}
    for kind, g in groups.items():
        out[kind] = {}
        for name, members_list in g.items():
            if not members_list:
                continue
            rows = [idx_of[kind][m] for m in members_list]
            ea, eb = a[1][kind][rows].mean(0), b[1][kind][rows].mean(0)  # per image: fraction of ensembles correct
            ma = np.array([a[0][list(m)].mean(0) for m in members_list]).mean(0)
            mb = np.array([b[0][list(m)].mean(0) for m in members_list]).mean(0)
            d_ens, d_gain = eb - ea, (eb - mb) - (ea - ma)
            bs = np.array([[d_ens[k].mean(), d_gain[k].mean()] for k in draws]) * 100
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            out[kind][name] = {'ens_diff': float(100 * d_ens.mean()), 'ens_ci': [float(lo[0]), float(hi[0])],
                               'ens_p': float(2 * min((bs[:, 0] <= 0).mean(), (bs[:, 0] >= 0).mean())),
                               'gain_diff': float(100 * d_gain.mean()), 'gain_ci': [float(lo[1]), float(hi[1])]}
    return out


idx_of = {'pair': {p: k for k, p in enumerate(pairs)}, 'k4': {s: k for k, s in enumerate(subsets)}}
res = {'last_op': last, 'n': {k: {n: len(v) for n, v in g.items()} for k, g in groups.items()}, 'B': args.B}

# fine-tuned / scratch members on test
all_dirs = sorted({d for c in md.values() for v in c.values() for d in v})
dataset, vs = run_setting([os.path.join(ROOT, d) for d in all_dirs])
ds = build_loader('test', 500, 4, dataset, vs).dataset
y = torch.tensor(ds.dataset.targets)[ds.indices] if hasattr(ds, 'indices') else torch.tensor(ds.targets)
P = torch.load(os.path.join(ROOT, 'Exp10/probs_test.pt'))
tabs = {}
for c in ('scratch', 'ft8', 'ft9', 'scratch100'):
    tabs[c] = correct_tables(P, y, md[c]['archs'])
    k4_mean = 100 * tabs[c][1]['k4'].mean()
    assert abs(k4_mean - J[c]['arch_ensembles_test']['ens']['mean']) < 0.01, (c, k4_mean)  # reproduces table 9-1
res['test'] = {c: summarize(*tabs[c], idx_of) for c in tabs}
res['test_ft9_minus_ft8'] = boot_diff(tabs['ft8'], tabs['ft9'], idx_of, np.random.RandomState(0))

# supernet paths on valid
sn = {e: os.path.join(ROOT, 'Exp10/supernet_ens/%s.pt' % e) for e in ('Exp8', 'Exp9')}
if all(os.path.isfile(p) for p in sn.values()):
    stabs = {}
    for e, p in sn.items():
        d = torch.load(p)
        assert d['arch_dirs'] == arch_dirs and [tuple(x) for x in d['pairs']] == pairs
        Pd = {k: d['probs'][k] for k in range(17)}
        stabs[e] = correct_tables(Pd, d['labels'], list(range(17)))
        assert np.allclose(100 * stabs[e][1]['pair'].mean(1), d['pair_ens'])
        assert np.allclose(100 * stabs[e][0].mean(1), d['supernet_acc'], atol=1e-6)
    res['supernet_valid'] = {e: summarize(*stabs[e], idx_of) for e in stabs}
    res['supernet_valid_exp9_minus_exp8'] = boot_diff(stabs['Exp8'], stabs['Exp9'], idx_of, np.random.RandomState(0))

json.dump(res, open(os.path.abspath(args.out), 'w'), indent=1)
for key in [k for k in ('test', 'supernet_valid') if k in res]:
    dkey = 'test_ft9_minus_ft8' if key == 'test' else 'supernet_valid_exp9_minus_exp8'
    print('==', key)
    for kind, g in groups.items():
        for name in g:
            if name not in res[dkey][kind]:
                continue
            row = '  %-4s %-13s n=%4d' % (kind, name, len(g[name]))
            for c, s in res[key].items():
                v = s[kind][name]
                row += ' | %s ens %.2f mem %.2f gain %+.2f' % (c, v['ens_mean'], v['member_mean'], v['gain_mean'])
            dd = res[dkey][kind][name]
            row += ' || diff ens %+.2f [%+.2f,%+.2f] p=%.3f gain %+.2f [%+.2f,%+.2f]' % (
                dd['ens_diff'], *dd['ens_ci'], dd['ens_p'], dd['gain_diff'], *dd['gain_ci'])
            print(row)
print('Saved to', os.path.abspath(args.out))
