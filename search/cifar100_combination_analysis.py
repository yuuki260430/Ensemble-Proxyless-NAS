# CIFAR-100, Zero space, large archs (>= 76M): is the spread of K=4 ensemble accuracy over the 495 subsets of the
# 12 top archs (even6_min76 + near_front) explained by the members' accuracy, or is there a combination-specific part?
# (1) ens acc ~ mean member acc (linear): R^2, residual std; then + mean pairwise normalized disagreement
# (2) is the residual reproducible?  (a) valid vs test correlation of the residuals (same models, disjoint images);
#     (b) swap even6_min76/arch_02 (84.6M, seed 0) for its seeds 1-3 in the 165 subsets containing it: how much do
#     ensemble acc / residual move (seed noise at the ensemble level), and do the residuals keep their order?
# usage: cd search && EXP=Exp7 uv run python cifar100_combination_analysis.py  (writes <EXP>/combination_analysis.json)
import itertools
import json
import os

import numpy as np
import torch

from cifar10_ensemble_eval import load_net, run_setting, build_loader, predict

ROOT = os.path.abspath('..')
EXP = os.environ.get('EXP', 'Exp7')
BASE = os.path.join(ROOT, EXP, 'evo_zero')
device = torch.device('cuda:0')
K = 4


def group(name, n):
    info = json.load(open(os.path.join(BASE, name, 'archs.json')))
    return [os.path.join(BASE, name, a['name']) for a in info['archs']][:n]


def spearman(a, b):
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def fit(y, X):
    X = np.column_stack([np.ones(len(y))] + list(X))
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ coef
    return coef, res, 1 - res.var() / y.var()


top = group('even6_min76', 6) + group('near_front', 6)
ref = top[2]  # even6_min76/arch_02 (84.6M), seed 0
seeds = [ref] + [os.path.join(BASE, 'seed_even02/s%d' % k) for k in (1, 2, 3)]
dirs = top + seeds[1:]
subsets = list(itertools.combinations(range(len(top)), K))
with_ref = [s for s in subsets if 2 in s]
out = {'dirs': [os.path.relpath(d, ROOT) for d in top]}
for split in ['valid', 'test']:
    dataset, vs = run_setting(dirs)
    loader = build_loader(split, 500, 4, dataset, vs)
    ds = loader.dataset
    labels = torch.tensor(ds.dataset.targets)[ds.indices] if hasattr(ds, 'indices') else torch.tensor(ds.targets)
    probs = {d: predict(load_net(d, 'last'), loader, device) for d in dirs}
    preds = {d: p.argmax(1) for d, p in probs.items()}
    err = {d: (preds[d] != labels).float().mean().item() for d in dirs}
    acc = {d: 100 * (1 - err[d]) for d in dirs}

    def ndis(a, b):
        return (preds[a] != preds[b]).float().mean().item() / (err[a] + err[b])

    def ens(ms):
        m = torch.stack([probs[d] for d in ms]).mean(0)
        return (m.argmax(1) == labels).float().mean().item() * 100

    def row(ms):
        return ens(ms), np.mean([acc[d] for d in ms]), np.mean([ndis(a, b) for a, b in itertools.combinations(ms, 2)])

    rows = np.array([row([top[i] for i in s]) for s in subsets])
    E, A, D = rows[:, 0], rows[:, 1], rows[:, 2]
    c1, res1, r2a = fit(E, [A])
    c2, res2, r2ad = fit(E, [A, D])
    r = {'ens': E.tolist(), 'mean_acc': A.tolist(), 'mean_ndis': D.tolist(), 'r2_acc': r2a, 'r2_acc_ndis': r2ad,
         'coef_acc': c1.tolist(), 'coef_acc_ndis': c2.tolist(), 'resid_acc': res1.tolist(), 'resid_acc_ndis': res2.tolist()}
    print('== %s: %d subsets of K=%d from 12 archs (single %.2f-%.2f)' % (
        split, len(subsets), K, min(acc[d] for d in top), max(acc[d] for d in top)))
    print('  ensemble acc %.2f +- %.2f (%.2f-%.2f) | mean member acc %.2f +- %.2f | mean ndis %.3f +- %.3f' % (
        E.mean(), E.std(), E.min(), E.max(), A.mean(), A.std(), D.mean(), D.std()))
    print('  ens ~ mean member acc: R2 %.2f, slope %.2f, residual std %.3f (range %.2f)' % (
        r2a, c1[1], res1.std(), res1.max() - res1.min()))
    print('  ens ~ mean acc + mean ndis: R2 %.2f, residual std %.3f; Spearman(residual of acc-only fit, ndis) %+.2f' % (
        r2ad, res2.std(), spearman(res1, D)))

    # seed noise at the ensemble level: replace the 84.6M seed-0 model by seeds 1-3 in the subsets containing it
    pos = [subsets.index(s) for s in with_ref]
    Es, Rs = [E[pos]], [res1[pos]]
    for sd in seeds[1:]:
        rs = np.array([row([sd if top[i] == ref else top[i] for i in s]) for s in with_ref])
        Es.append(rs[:, 0])
        Rs.append(rs[:, 0] - (c1[0] + c1[1] * rs[:, 1]))  # residual w.r.t. the same acc-only fit
    Es, Rs = np.array(Es), np.array(Rs)
    seed_sd = float(np.sqrt(np.mean(Es.var(0, ddof=1))))
    rho = [spearman(Rs[a], Rs[b]) for a, b in itertools.combinations(range(4), 2)]
    r.update({'seed_swap_ens_sd': seed_sd, 'seed_swap_resid_rank_corr': rho,
              'resid_sd_in_swap_subsets': float(res1[pos].std())})
    print('  seed swap of 84.6M (%d subsets x 4 seeds): ensemble acc sd across seeds %.3f | residual sd across subsets '
          '%.3f | Spearman of residuals between seed versions %.2f (%.2f-%.2f)' % (
              len(with_ref), seed_sd, res1[pos].std(), np.mean(rho), min(rho), max(rho)))
    out[split] = r
for key in ['resid_acc', 'resid_acc_ndis', 'ens', 'mean_acc']:
    out['valid_test_spearman_' + key] = spearman(out['valid'][key], out['test'][key])
print('valid vs test Spearman over subsets: ens %.2f | mean member acc %.2f | residual (acc) %.2f | residual (acc+ndis) %.2f'
      % tuple(out['valid_test_spearman_' + k] for k in ['ens', 'mean_acc', 'resid_acc', 'resid_acc_ndis']))
json.dump(out, open(os.path.join(ROOT, EXP, 'combination_analysis.json'), 'w'), indent=1)
print('Saved to %s/combination_analysis.json' % EXP)
