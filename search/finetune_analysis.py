# Analysis of the fine-tuning comparison (search/FINETUNE_PLAN_20261201.md), reporting rules fixed before the main run.
# Conditions: scratch (Exp7, 200 epochs), FT-8 / FT-9 (Exp10/main, 100 epochs from Exp8 / Exp9 inherited weights).
# Members: the 17 archs >= 76M of Exp7/zero_all_analysis.json (seed 0) and 84.6M (even6_min76/arch_02) seeds 0-3.
#  - seed ensemble: 84.6M seeds 0-3 (total 338.4M MACs) -- the main baseline is the scratch one
#  - arch ensembles: the 4-subsets of the 17 archs with total MACs within +-5% of 338.4M (1,445)
#      (a) distribution of the test values (mean / median / std / min / max)
#      (b) the subset chosen by valid ensemble accuracy only (ties: smaller total MACs), its test values
#      no subset is chosen by test values
#    plus, as a supplement, ensemble accuracy corrected for mean member accuracy (one linear fit ens ~ mean member acc
#    over all subsets of the 3 conditions, per split; the residuals are compared)
#  - pairs: normalized disagreement of the 136 arch pairs, CKA after training (same images / functions as
#    retrained_cka_eval.py, mode A), and whether the supernet path CKA (Exp8 / Exp9, cka_eval_zero.json) predicts them
# usage: cd search && uv run python finetune_analysis.py  (writes Exp10/finetune_analysis.json)
import itertools
import json
import os

import numpy as np
import torch

from cifar10_ensemble_eval import load_net, run_setting, build_loader, predict
from cifar100_diversity_proxy import spearman, partial
from nas_manager import linear_cka, debiased_linear_cka
from supernet_cka_eval import cka_images, center

ROOT = os.path.abspath('..')
device = torch.device('cuda:0')
K, TOL = 4, 0.05
REF = 'Exp7/evo_zero/even6_min76/arch_02'
COST = {  # epochs (one model = 1 unit; a supernet epoch is counted as a supernet epoch) and wall-clock hours (RTX 5080)
    'scratch': {'total': 'supernet 200 + search + 4 x 200', 'total_h': '5.7 + 2 + 4 x ~1.0',
                'additional': '4 x 200 = 800 epochs (~4 h)'},
    'ft8': {'total': 'supernet 200 + search + 4 x 100', 'total_h': '5.7 + 2 + 4 x ~0.6',
            'additional': '4 x 100 = 400 epochs (~2.4 h)'},
    'ft9': {'total': 'supernet 200 (ortho) + search + 4 x 100', 'total_h': '11.7 + 2 + 4 x ~0.6',
            'additional': '4 x 100 = 400 epochs (~2.4 h) + ortho supernet overhead (~6 h)'},
    'scratch100': {'total': 'supernet 200 + search + 4 x 100', 'total_h': '5.7 + 2 + 4 x ~0.5',
                   'additional': '4 x 100 = 400 epochs (~2 h)'},
}


def name(d):
    return d.replace('Exp7/evo_zero/', '').replace('/', '_')


res = json.load(open(os.path.join(ROOT, 'Exp7/zero_all_analysis.json')))
sel = [i for i, f in enumerate(res['flops_M']) if f >= 76]
arch_dirs = [res['dirs'][i] for i in sel]
F = np.array([res['flops_M'][i] for i in sel])
archs = [tuple(res['archs'][i]) for i in sel]
ref_i = arch_dirs.index(REF)
model_dirs = {
    'scratch': {'archs': arch_dirs, 'seeds': [REF] + ['Exp7/evo_zero/seed_even02/s%d' % k for k in (1, 2, 3)]},
    'ft8': {'archs': ['Exp10/main/exp8/' + name(d) for d in arch_dirs],
            'seeds': ['Exp10/main/exp8/' + name(REF)] + ['Exp10/main/exp8/seed_%s/s%d' % (name(REF), k) for k in (1, 2, 3)]},
    'ft9': {'archs': ['Exp10/main/exp9/' + name(d) for d in arch_dirs],
            'seeds': ['Exp10/main/exp9/' + name(REF)] + ['Exp10/main/exp9/seed_%s/s%d' % (name(REF), k) for k in (1, 2, 3)]},
}
s100 = {'archs': ['Exp11/scratch100/' + name(d) for d in arch_dirs],
        'seeds': ['Exp11/scratch100/' + name(REF)] + ['Exp11/scratch100/seed_%s/s%d' % (name(REF), k) for k in (1, 2, 3)]}
if all(os.path.isfile(os.path.join(ROOT, d, 'output')) for v in s100.values() for d in v):
    model_dirs['scratch100'] = s100  # scratch with the additional cost of the fine-tuned members (Exp11)
for c in ('ft8', 'ft9'):  # inherited weights must come from the same arch as the scratch model
    for d, s in zip(model_dirs[c]['archs'] + model_dirs[c]['seeds'], arch_dirs + [REF] * 4):
        assert json.load(open(os.path.join(ROOT, d, 'inherited.json')))['source_dir'] == s, d
        assert open(os.path.join(ROOT, d, 'net.config')).read() == open(os.path.join(ROOT, s, 'net.config')).read(), d
all_dirs = sorted({d for c in model_dirs.values() for v in c.values() for d in v})
T = K * F[ref_i]
subsets = [s for s in itertools.combinations(range(len(arch_dirs)), K) if abs(F[list(s)].sum() - T) / T <= TOL]
pairs = list(itertools.combinations(range(len(arch_dirs)), 2))
ham = np.array([sum(x != y for x, y in zip(archs[i], archs[j])) for i, j in pairs])
dF = np.array([abs(F[i] - F[j]) for i, j in pairs])


def summ(v):
    v = np.asarray(v, dtype=float)
    return {'mean': float(v.mean()), 'median': float(np.median(v)), 'std': float(v.std()), 'min': float(v.min()),
            'max': float(v.max()), 'n': int(len(v))}


out = {'arch_dirs': arch_dirs, 'flops_M': F.tolist(), 'n_subsets': len(subsets), 'target_macs': T, 'tol': TOL,
       'model_dirs': model_dirs, 'cost': COST}
dataset, vs = run_setting([os.path.join(ROOT, d) for d in all_dirs])
stats = {}
for split in ['valid', 'test']:
    loader = build_loader(split, 500, 4, dataset, vs)
    ds = loader.dataset
    labels = torch.tensor(ds.dataset.targets)[ds.indices] if hasattr(ds, 'indices') else torch.tensor(ds.targets)
    probs = {d: predict(load_net(os.path.join(ROOT, d), 'last'), loader, device) for d in all_dirs}
    preds = {d: p.argmax(1) for d, p in probs.items()}
    err = {d: (preds[d] != labels).float().mean().item() for d in all_dirs}
    acc = {d: 100 * (1 - e) for d, e in err.items()}

    def ndis(a, b):
        return (preds[a] != preds[b]).float().mean().item() / (err[a] + err[b])

    def ens(ms):
        return (torch.stack([probs[d] for d in ms]).mean(0).argmax(1) == labels).float().mean().item() * 100

    st = {}
    for c, md in model_dirs.items():
        a = md['archs']
        rows = np.array([[ens([a[i] for i in s]), np.mean([acc[a[i]] for i in s]),
                          np.mean([ndis(a[i], a[j]) for i, j in itertools.combinations(s, 2)])] for s in subsets])
        sd = md['seeds']
        st[c] = {'single_acc': [acc[d] for d in a], 'seed_single_acc': [acc[d] for d in sd],
                 'seed_ens': ens(sd), 'seed_mean_acc': float(np.mean([acc[d] for d in sd])),
                 'seed_ndis': float(np.mean([ndis(x, y) for x, y in itertools.combinations(sd, 2)])),
                 'subset_ens': rows[:, 0].tolist(), 'subset_mean_acc': rows[:, 1].tolist(),
                 'subset_ndis': rows[:, 2].tolist(),
                 'pair_ndis': [ndis(a[i], a[j]) for i, j in pairs]}
    stats[split] = st
    # supplement: ens ~ mean member acc, one fit over the subsets of all 3 conditions
    E = np.concatenate([st[c]['subset_ens'] for c in model_dirs])
    A = np.concatenate([st[c]['subset_mean_acc'] for c in model_dirs])
    coef = np.polyfit(A, E, 1)
    for c in model_dirs:
        st[c]['subset_resid'] = (np.array(st[c]['subset_ens']) - np.polyval(coef, st[c]['subset_mean_acc'])).tolist()
        st[c]['seed_resid'] = float(st[c]['seed_ens'] - np.polyval(coef, st[c]['seed_mean_acc']))
    out['fit_' + split] = coef.tolist()

# report
for c in model_dirs:
    v, t = stats['valid'][c], stats['test'][c]
    best = max(range(len(subsets)), key=lambda k: (v['subset_ens'][k], -F[list(subsets[k])].sum()))
    out[c] = {
        'single_test': summ(t['single_acc']), 'seed_single_test': t['seed_single_acc'],
        'seed_ensemble': {'test_ens': t['seed_ens'], 'test_mean_acc': t['seed_mean_acc'], 'test_ndis': t['seed_ndis'],
                          'test_resid': t['seed_resid'], 'valid_ens': v['seed_ens']},
        'arch_ensembles_test': {'ens': summ(t['subset_ens']), 'mean_acc': summ(t['subset_mean_acc']),
                                'ndis': summ(t['subset_ndis']), 'resid': summ(t['subset_resid'])},
        'arch_ensemble_valid_selected': {'subset': [arch_dirs[i] for i in subsets[best]],
                                         'total_macs': float(F[list(subsets[best])].sum()),
                                         'valid_ens': v['subset_ens'][best], 'test_ens': t['subset_ens'][best],
                                         'test_mean_acc': t['subset_mean_acc'][best], 'test_ndis': t['subset_ndis'][best],
                                         'test_resid': t['subset_resid'][best]},
        'pair_ndis_test': summ(t['pair_ndis']), 'pair_ndis_valid': summ(v['pair_ndis']),
        'stats': {'valid': v, 'test': t},
    }

# CKA after training (mode A of retrained_cka_eval.py) and supernet CKA as a predictor
idx, xs, ys = cka_images(dataset, 2000, 0)
xs = xs.to(device)
feats = {}
with torch.no_grad():
    for c, md in model_dirs.items():
        for d in md['archs']:
            net = load_net(os.path.join(ROOT, d), 'last').to(device).eval()
            feats[d] = center(torch.cat([net(xs[s:s + 500], return_features=True)[1] for s in range(0, len(xs), 500)]))
            net.cpu()
sn = {}
for e in ('Exp8', 'Exp9'):
    r = json.load(open(os.path.join(ROOT, e, 'cka_eval/cka_eval_zero.json')))
    assert r['cka_image_idx'] == idx
    pos = {tuple(p): k for k, p in enumerate(r['common']['pairs'])}
    sn[e] = np.array([r['common']['pair_cka']['A'][pos[(sel[i], sel[j])]] for i, j in pairs])
out['supernet_pair_cka_A'] = {e: summ(v) for e, v in sn.items()}
for c, md in model_dirs.items():
    a = md['archs']
    ck = np.array([linear_cka(feats[a[i]], feats[a[j]]).item() for i, j in pairs])
    ckd = np.array([debiased_linear_cka(feats[a[i]], feats[a[j]]).item() for i, j in pairs])
    out[c]['pair_cka_A'] = summ(ck)
    out[c]['pair_cka_A_debiased'] = summ(ckd)
    out[c]['pair_cka_A_values'] = ck.tolist()
    pv = {}
    for split in ['valid', 'test']:
        nd = np.array(stats[split][c]['pair_ndis'])
        pv[split] = {'own_cka': spearman(-ck, nd), 'hamming': spearman(ham, nd), 'dmacs': spearman(dF, nd)}
        for e in ('Exp8', 'Exp9'):
            pv[split]['supernet_' + e] = spearman(-sn[e], nd)
            pv[split]['supernet_%s_partial_hamming_dmacs' % e] = partial(-sn[e], nd, [ham, dF])
    out[c]['pair_predictors_spearman'] = pv
json.dump(out, open(os.path.join(ROOT, 'Exp10/finetune_analysis.json'), 'w'), indent=1)

print('%d arch subsets (total MACs %.1fM +-%d%%), %d arch pairs' % (len(subsets), T, TOL * 100, len(pairs)))
print('%-8s %-30s %-30s %-48s %s' % ('cond', 'single test (17 archs)', 'seed ens test (4 x 84.6M)',
                                    'arch ens test: mean / median / std / min / max', 'valid-selected subset: test'))
for c in model_dirs:
    o = out[c]
    s, se, ae, vsel = o['single_test'], o['seed_ensemble'], o['arch_ensembles_test']['ens'], o['arch_ensemble_valid_selected']
    print('%-8s %.2f (%.2f-%.2f)            %.2f (members %.2f, ndis %.3f) %.2f / %.2f / %.2f / %.2f / %.2f         %.2f (valid %.2f, %.1fM)' % (
        c, s['mean'], s['min'], s['max'], se['test_ens'], se['test_mean_acc'], se['test_ndis'],
        ae['mean'], ae['median'], ae['std'], ae['min'], ae['max'], vsel['test_ens'], vsel['valid_ens'], vsel['total_macs']))
for c in model_dirs:
    o = out[c]
    print('%-8s arch ens: member acc %.2f, ndis %.3f, resid %+.3f | seed ens: resid %+.3f | valid-selected: resid %+.3f, ndis %.3f' % (
        c, o['arch_ensembles_test']['mean_acc']['mean'], o['arch_ensembles_test']['ndis']['mean'],
        o['arch_ensembles_test']['resid']['mean'], o['seed_ensemble']['test_resid'],
        o['arch_ensemble_valid_selected']['test_resid'], o['arch_ensemble_valid_selected']['test_ndis']))
print('supernet path CKA (A) over the 136 pairs: Exp8 %.3f, Exp9 %.3f' % (sn['Exp8'].mean(), sn['Exp9'].mean()))
for c in model_dirs:
    o, pv = out[c], out[c]['pair_predictors_spearman']
    print('%-8s pair ndis test %.3f (valid %.3f) | CKA after training A %.3f (debiased %.3f)' % (
        c, o['pair_ndis_test']['mean'], o['pair_ndis_valid']['mean'], o['pair_cka_A']['mean'], o['pair_cka_A_debiased']['mean']))
    for split in ['valid', 'test']:
        p = pv[split]
        print('   %s Spearman with ndis: -own CKA %+.2f | Hamming %+.2f | |dMACs| %+.2f | -supernet CKA Exp8 %+.2f (partial %+.2f) '
              'Exp9 %+.2f (partial %+.2f)' % (split, p['own_cka'], p['hamming'], p['dmacs'], p['supernet_Exp8'],
                                              p['supernet_Exp8_partial_hamming_dmacs'], p['supernet_Exp9'],
                                              p['supernet_Exp9_partial_hamming_dmacs']))
print('Saved to Exp10/finetune_analysis.json')
