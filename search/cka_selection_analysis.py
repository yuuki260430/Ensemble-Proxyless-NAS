# Can the supernet path CKA (Exp8, no training needed) pick good ensembles?  (notes 6.20)
# Members: the 17 archs >= 76M under 3 training conditions (scratch 200 ep / FT-8 / FT-9, as finetune_analysis.py, plus
# scratch100 when Exp11 is complete). Arch subsets: the 1,446 4-subsets with total MACs within +-5% of 4 x 84.6M.
# Selection uses only valid-side quantities (supernet features / accuracy on the valid split, valid ensemble accuracy);
# test is used only for evaluation.
#  1. subset CKA = mean supernet CKA (mode A) of its 6 pairs. Spearman with test ensemble accuracy; the lowest-CKA
#     subsets (top 1 / 10 / 5% / 10%) vs the mean of all subsets and vs random selection of the same number
#  2. DPP of the midterm (NEAS kernel L = diag(r) S diag(r), greedy log det MAP, first = highest quality, gamma 1) with
#     S = original (E_n exp(-beta ||f_p(n) - f_q(n)||), beta = 1 / median mean distance) or S = linear CKA matrix;
#     r = supernet valid accuracy. Greedy over the 17 archs (no MACs budget, as the midterm) and exact max det within
#     the 1,446 MACs-matched subsets
#  3. paired bootstrap over the 10,000 test images (B = 10,000) for the differences
# usage: cd search && uv run python cka_selection_analysis.py  (writes Exp10/cka_selection_analysis.json)
import argparse
import itertools
import json
import os

import numpy as np
import torch

from cifar10_ensemble_eval import load_net, run_setting, build_loader, predict
from cifar10_fairnas_evo import build_super_net, SupernetEvaluator
from cifar100_diversity_proxy import spearman, partial
from nas_manager import linear_cka
from supernet_cka_eval import cka_images, measure, center

ROOT = os.path.abspath('..')
device = torch.device('cuda:0')
K, TOL, B = 4, 0.05, 10000
REF = 'Exp7/evo_zero/even6_min76/arch_02'
rng = np.random.RandomState(0)


def name(d):
    return d.replace('Exp7/evo_zero/', '').replace('/', '_')


res = json.load(open(os.path.join(ROOT, 'Exp7/zero_all_analysis.json')))
sel = [i for i, f in enumerate(res['flops_M']) if f >= 76]
arch_dirs = [res['dirs'][i] for i in sel]
F = np.array([res['flops_M'][i] for i in sel])
archs = [tuple(res['archs'][i]) for i in sel]
seed_scratch = [REF] + ['Exp7/evo_zero/seed_even02/s%d' % k for k in (1, 2, 3)]
conds = {
    'scratch': {'archs': arch_dirs, 'seeds': seed_scratch},
    'ft8': {'archs': ['Exp10/main/exp8/' + name(d) for d in arch_dirs],
            'seeds': ['Exp10/main/exp8/' + name(REF)] + ['Exp10/main/exp8/seed_%s/s%d' % (name(REF), k) for k in (1, 2, 3)]},
    'ft9': {'archs': ['Exp10/main/exp9/' + name(d) for d in arch_dirs],
            'seeds': ['Exp10/main/exp9/' + name(REF)] + ['Exp10/main/exp9/seed_%s/s%d' % (name(REF), k) for k in (1, 2, 3)]},
}
s100 = ['Exp11/scratch100/' + name(d) for d in arch_dirs]
s100_seeds = ['Exp11/scratch100/' + name(REF)] + ['Exp11/scratch100/seed_%s/s%d' % (name(REF), k) for k in (1, 2, 3)]
if all(os.path.isfile(os.path.join(ROOT, d, 'output')) for d in s100 + s100_seeds):
    conds['scratch100'] = {'archs': s100, 'seeds': s100_seeds}
keep = {}
all_dirs = sorted({d for c in conds.values() for v in c.values() for d in v})
T = K * F[arch_dirs.index(REF)]
subsets = [s for s in itertools.combinations(range(len(arch_dirs)), K) if abs(F[list(s)].sum() - T) / T <= TOL]
NS = len(subsets)

# ---- member predictions (cached) ----
dataset, vs = run_setting([os.path.join(ROOT, d) for d in all_dirs])
P, Y = {}, {}
for split in ['valid', 'test']:
    cache_path = os.path.join(ROOT, 'Exp10/probs_%s.pt' % split)
    cache = torch.load(cache_path) if os.path.isfile(cache_path) else {}
    loader = build_loader(split, 500, 4, dataset, vs)
    ds = loader.dataset
    Y[split] = torch.tensor(ds.dataset.targets)[ds.indices] if hasattr(ds, 'indices') else torch.tensor(ds.targets)
    for d in all_dirs:
        if d not in cache:
            cache[d] = predict(load_net(os.path.join(ROOT, d), 'last'), loader, device).half()
    torch.save(cache, cache_path)
    P[split] = cache


def correct(split, ms):
    """ per-image correctness (bool numpy) of the softmax-average ensemble """
    p = torch.stack([P[split][d].float() for d in ms]).mean(0)
    return (p.argmax(1) == Y[split]).numpy()


# ---- supernet (Exp8) features of the 17 paths on the CKA images (valid split), mode A ----
torch.manual_seed(0)
np.random.seed(0)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
sp = os.path.join(ROOT, 'Exp8/fairnas_zero')
cfg = json.load(open(os.path.join(sp, 'supernet.config')))
net = build_super_net(cfg)
sd = net.state_dict()
sd.update(torch.load(os.path.join(sp, 'checkpoint/warmup.pth.tar'), map_location='cpu', weights_only=False)['state_dict'])
net.load_state_dict(sd)
ev = SupernetEvaluator(net, argparse.Namespace(dataset=cfg['dataset'], batch_size=500, valid_size=5000, n_worker=4,
                                               manual_seed=0, bn_images=5000), device)
cka_idx, cka_x, _ = cka_images(cfg['dataset'], 2000, 0)
ref_json = json.load(open(os.path.join(ROOT, 'Exp8/cka_eval/cka_eval_zero.json')))
assert ref_json['cka_image_idx'] == cka_idx
feat, sup_acc = [], []
for a in archs:
    fa, _, acc = measure(ev, a, cka_x.to(device), 250)
    feat.append(fa)
    sup_acc.append(acc)
n = len(archs)
S_cka = np.eye(n)
for i, j in itertools.combinations(range(n), 2):
    S_cka[i, j] = S_cka[j, i] = linear_cka(center(feat[i]), center(feat[j])).item()
pos = {tuple(p): k for k, p in enumerate(ref_json['common']['pairs'])}
chk = max(abs(S_cka[i, j] - ref_json['common']['pair_cka']['A'][pos[(sel[i], sel[j])]])
          for i, j in itertools.combinations(range(n), 2))
assert chk < 1e-3, 'CKA differs from cka_eval_zero.json by %g' % chk
dist = {(i, j): (feat[i] - feat[j]).norm(dim=1) for i, j in itertools.combinations(range(n), 2)}
beta = 1.0 / torch.stack([d.mean() for d in dist.values()]).median().item()
S_orig = np.eye(n)
for (i, j), d in dist.items():
    S_orig[i, j] = S_orig[j, i] = torch.exp(-beta * d).mean().item()
r = np.array(sup_acc) / 100.0


def logdet(M, idx):
    s, v = np.linalg.slogdet(M[np.ix_(idx, idx)])
    return v if s > 0 else -np.inf


def dpp_greedy(S):
    L = r[:, None] * S * r[None, :]
    chosen = [int(np.argmax(r))]
    while len(chosen) < K:
        rest = [j for j in range(n) if j not in chosen]
        chosen.append(rest[int(np.argmax([logdet(L, chosen + [j]) for j in rest]))])
    return sorted(chosen)


def dpp_exact_budget(S):
    L = r[:, None] * S * r[None, :]
    return list(max(subsets, key=lambda s: logdet(L, list(s))))


sub_cka = np.array([np.mean([S_cka[i, j] for i, j in itertools.combinations(s, 2)]) for s in subsets])
sub_orig = np.array([np.mean([S_orig[i, j] for i, j in itertools.combinations(s, 2)]) for s in subsets])
order = np.argsort(sub_cka, kind='stable')  # lowest CKA first (valid-side only)
tops = {'top1': 1, 'top10': 10, 'top5%': int(round(0.05 * NS)), 'top10%': int(round(0.10 * NS))}
selections = {
    'dpp_orig_greedy': dpp_greedy(S_orig), 'dpp_cka_greedy': dpp_greedy(S_cka),
    'dpp_orig_budget': dpp_exact_budget(S_orig), 'dpp_cka_budget': dpp_exact_budget(S_cka),
    'top4_supernet_acc': sorted(np.argsort(-r)[:K].tolist()),
    'cka_lowest': list(subsets[order[0]]),
}


def boot(a, b):
    """ paired bootstrap of mean(a) - mean(b) over test images; a, b: per-image correctness (or mean correctness) """
    d = a.astype(float) - b.astype(float)
    idx = rng.randint(0, len(d), size=(B, len(d)))
    bs = d[idx].mean(1) * 100
    p = 2 * min(((bs <= 0).sum() + 1) / (B + 1), ((bs >= 0).sum() + 1) / (B + 1))  # +1: p >= 2 / (B + 1)
    return {'diff': float(d.mean() * 100), 'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            'p_two_sided': float(min(p, 1.0))}


out = {'n_subsets': NS, 'archs': arch_dirs, 'flops_M': F.tolist(), 'supernet_acc': sup_acc, 'S_cka': S_cka.tolist(),
       'S_orig': S_orig.tolist(), 'beta': beta, 'conditions': list(conds), 'subset_cka': sub_cka.tolist(),
       'selections': {k: [arch_dirs[i] for i in v] for k, v in selections.items()},
       'selection_macs': {k: float(F[v].sum()) for k, v in selections.items()},
       'spearman_subset_cka_vs_orig_S': spearman(sub_cka, sub_orig)}
for c, md in conds.items():
    a = md['archs']
    corr = {s: np.stack([correct(s, [a[i] for i in sub]) for sub in subsets]) for s in ['valid', 'test']}
    ens = {s: corr[s].mean(1) * 100 for s in corr}
    macc = {s: np.array([np.mean([(P[s][a[i]].float().argmax(1) == Y[s]).float().mean().item() * 100 for i in sub])
                         for sub in subsets]) for s in corr}
    mean_all_img = corr['test'].mean(0)  # per-image mean correctness over all subsets ("average subset")
    seed_c = correct('test', md['seeds'])
    rc = {'ens_test_mean_all': float(ens['test'].mean()), 'seed_ens_test': float(seed_c.mean() * 100),
          'spearman_cka_ens': {s: spearman(-sub_cka, ens[s]) for s in ens},
          'partial_cka_ens_given_member_acc': {s: partial(ens[s], -sub_cka, [macc[s]]) for s in ens},
          'spearman_cka_member_acc_test': spearman(-sub_cka, macc['test']), 'tops': {}, 'selected': {}}
    for t, k in tops.items():
        pick = order[:k]
        val = float(ens['test'][pick].mean())
        rand = np.array([ens['test'][rng.choice(NS, k, replace=False)].mean() for _ in range(B)])
        rc['tops'][t] = {'k': k, 'test_ens': val, 'test_member_acc': float(macc['test'][pick].mean()),
                         'random_mean': float(rand.mean()), 'random_ci95': [float(np.percentile(rand, 2.5)),
                                                                            float(np.percentile(rand, 97.5))],
                         'p_random_ge': float(((rand >= val).sum() + 1) / (B + 1)),
                         'boot_vs_all': boot(corr['test'][pick].mean(0), mean_all_img)}
    vbest = max(range(NS), key=lambda k: (ens['valid'][k], -F[list(subsets[k])].sum()))
    sels = dict(selections, valid_selected=list(subsets[vbest]))
    cc = {}
    for k, v in sels.items():
        cc[k] = correct('test', [a[i] for i in v])
        rc['selected'][k] = {'archs': [arch_dirs[i] for i in v], 'macs': float(F[v].sum()), 'test_ens': float(cc[k].mean() * 100),
                             'boot_vs_all': boot(cc[k], mean_all_img), 'boot_vs_seed': boot(cc[k], seed_c),
                             'in_budget': bool(abs(F[v].sum() - T) / T <= TOL)}
    rc['boot_dpp_cka_vs_orig_greedy'] = boot(cc['dpp_cka_greedy'], cc['dpp_orig_greedy'])
    rc['boot_dpp_cka_vs_orig_budget'] = boot(cc['dpp_cka_budget'], cc['dpp_orig_budget'])
    rc['boot_seed_vs_all'] = boot(seed_c, mean_all_img)
    keep[c] = {'seed': seed_c, 'all': mean_all_img, 'valid_selected': cc['valid_selected']}
    out[c] = rc
# cross-condition comparisons on the same test images: seed ensembles, the average arch subset, the valid-selected subset
out['boot_cross'] = {}
pairs_c = [('ft8', 'scratch'), ('ft9', 'scratch'), ('ft9', 'ft8')]
if 'scratch100' in conds:
    pairs_c += [('scratch100', 'ft8'), ('scratch100', 'ft9'), ('scratch100', 'scratch')]
for a_, b_ in pairs_c:
    for kind in ['seed', 'all', 'valid_selected']:
        out['boot_cross']['%s_%s_vs_%s' % (kind, a_, b_)] = boot(keep[a_][kind], keep[b_][kind])
# Holm correction over every p value of this script (one family: paired bootstrap tests and random-selection tests)
tests = []
for c in conds:
    rc = out[c]
    tests += [('%s/seed_vs_all' % c, rc['boot_seed_vs_all'])]
    for t, v in rc['tops'].items():
        tests += [('%s/lowestCKA_%s_vs_all' % (c, t), v['boot_vs_all']),
                  ('%s/lowestCKA_%s_vs_random' % (c, t), {'p_two_sided': v['p_random_ge']})]
    for k, v in rc['selected'].items():
        tests += [('%s/%s_vs_all' % (c, k), v['boot_vs_all']), ('%s/%s_vs_seed' % (c, k), v['boot_vs_seed'])]
    tests += [('%s/dpp_cka_vs_orig_greedy' % c, rc['boot_dpp_cka_vs_orig_greedy']),
              ('%s/dpp_cka_vs_orig_budget' % c, rc['boot_dpp_cka_vs_orig_budget'])]
tests += [('cross/' + k, v) for k, v in out['boot_cross'].items()]
m = len(tests)
order_t = sorted(range(m), key=lambda i: tests[i][1]['p_two_sided'])
adj, run = [0.0] * m, 0.0
for rank_, i in enumerate(order_t):
    run = max(run, min(1.0, (m - rank_) * tests[i][1]['p_two_sided']))
    adj[i] = run
for (lab, d), a in zip(tests, adj):
    d['p_holm'] = a
out['holm'] = {'n_tests': m, 'family': 'all tests of cka_selection_analysis.py', 'p': {lab: [d['p_two_sided'], a] for (lab, d), a in zip(tests, adj)}}
json.dump(out, open(os.path.join(ROOT, 'Exp10/cka_selection_analysis.json'), 'w'), indent=1)

fmt = lambda b: '%+.2f [%+.2f, %+.2f] p=%.4f holm=%.4f' % (b['diff'], b['ci95'][0], b['ci95'][1], b['p_two_sided'], b['p_holm'])
print('%d subsets; supernet (Exp8) CKA of the 17 paths %.3f-%.3f; Spearman(subset CKA, subset original S) %.2f' % (
    NS, S_cka[np.triu_indices(n, 1)].min(), S_cka[np.triu_indices(n, 1)].max(), out['spearman_subset_cka_vs_orig_S']))
for k, v in selections.items():
    print('  %-18s %s  MACs %.1fM' % (k, [i for i in v], F[v].sum()))
for c in conds:
    rc = out[c]
    print('== %s: all subsets %.2f | seed ens %.2f (vs all %s)' % (c, rc['ens_test_mean_all'], rc['seed_ens_test'],
                                                                  fmt(rc['boot_seed_vs_all'])))
    print('   Spearman(-subset CKA, ens acc) valid %+.2f test %+.2f | partial given member acc valid %+.2f test %+.2f | '
          'with member acc (test) %+.2f' % (rc['spearman_cka_ens']['valid'], rc['spearman_cka_ens']['test'],
                                            rc['partial_cka_ens_given_member_acc']['valid'],
                                            rc['partial_cka_ens_given_member_acc']['test'], rc['spearman_cka_member_acc_test']))
    for t, v in rc['tops'].items():
        print('   lowest CKA %-6s (k=%4d): test %.2f (members %.2f) | random %.2f [%.2f, %.2f] P(random>=) %.4f | vs all %s' % (
            t, v['k'], v['test_ens'], v['test_member_acc'], v['random_mean'], v['random_ci95'][0], v['random_ci95'][1],
            v['p_random_ge'], fmt(v['boot_vs_all'])))
    for k, v in rc['selected'].items():
        print('   %-18s test %.2f (%.1fM%s) | vs all %s | vs seed %s' % (
            k, v['test_ens'], v['macs'], '' if v['in_budget'] else ', outside budget', fmt(v['boot_vs_all']),
            fmt(v['boot_vs_seed'])))
    print('   DPP CKA vs original S: greedy %s | budget %s' % (fmt(rc['boot_dpp_cka_vs_orig_greedy']),
                                                             fmt(rc['boot_dpp_cka_vs_orig_budget'])))
for k, v in out['boot_cross'].items():
    print('%s %s' % (k, fmt(v)))
print('Holm over %d tests' % m)
print('Saved to Exp10/cka_selection_analysis.json')
