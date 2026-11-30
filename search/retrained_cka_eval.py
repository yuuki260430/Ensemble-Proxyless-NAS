# Linear CKA between independently retrained (from scratch) models of Exp7, as a reference for how high the inter-path
# CKA of a supernet (supernet_cka_eval.py) is. Same images (cka_images(): 2,000 fixed images of the held-out valid
# split) and the same CKA functions (nas_manager.linear_cka / debiased_linear_cka) as supernet_cka_eval.py.
# Features: pooled penultimate features of the trained models in eval mode with their own BN statistics (= mode A of
# supernet_cka_eval.py: BN statistics fixed, features centered over the 2,000 images).
# Pairs: the 27 archs of Exp7/zero_all_analysis.json (seed 0, 351 pairs) and the seed pairs of the same arch
# (84.6M: seeds 0-3, 6 pairs; 32.9M: seeds 0-2, 3 pairs). Optionally compared pair by pair with a supernet measurement.
# usage: cd search && uv run python retrained_cka_eval.py --out ../Exp7/retrained_cka.json \
#            --supernet_cka ../Exp8/cka_eval/cka_eval_zero.json
import argparse
import itertools
import json
import os

import numpy as np
import torch

from cifar10_ensemble_eval import load_net
from cifar100_diversity_proxy import spearman, partial
from nas_manager import linear_cka, debiased_linear_cka
from supernet_cka_eval import cka_images, center

parser = argparse.ArgumentParser()
parser.add_argument('--analysis', type=str, default='../Exp7/zero_all_analysis.json')
parser.add_argument('--out', type=str, required=True)
parser.add_argument('--supernet_cka', type=str, nargs='*', default=[], help='supernet_cka_eval.py outputs to compare')
parser.add_argument('--weights', type=str, default='last', help='checkpoint of the retrained models (as the analyses)')
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--seed', type=int, default=0, help='must match supernet_cka_eval.py --seed (same images)')
parser.add_argument('--n_cka_images', type=int, default=2000)

SEED_SETS = {'84.6M': ['Exp7/evo_zero/even6_min76/arch_02'] + ['Exp7/evo_zero/seed_even02/s%d' % k for k in (1, 2, 3)],
             '32.9M': ['Exp7/evo_zero/even10_full/arch_02'] + ['Exp7/evo_zero/seed_even10_02/s%d' % k for k in (1, 2)]}


def summarize(v):
    v = np.asarray(v)
    return {'n': int(len(v)), 'mean': float(v.mean()), 'std': float(v.std()), 'min': float(v.min()), 'max': float(v.max())}


if __name__ == '__main__':
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda:0')
    root = os.path.abspath('..')
    res = json.load(open(args.analysis))
    dirs = res['dirs']
    flops = np.array(res['flops_M'])
    all_dirs = dirs + [d for s in SEED_SETS.values() for d in s if d not in dirs]
    dataset = json.load(open(os.path.join(root, dirs[0], 'run.config')))['dataset']
    idx, xs, ys = cka_images(dataset, args.n_cka_images, args.seed)
    xs = xs.to(device)

    feats, acc = {}, {}
    with torch.no_grad():
        for d in all_dirs:
            net = load_net(os.path.join(root, d), args.weights).to(device).eval()
            out = [net(xs[s:s + 500], return_features=True) for s in range(0, len(xs), 500)]
            logits, f = torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])
            feats[d] = center(f)
            acc[d] = 100.0 * (logits.argmax(1).cpu() == ys).float().mean().item()
            net.cpu()

    def pair(a, b):
        return {'A': linear_cka(feats[a], feats[b]).item(), 'A_debiased': debiased_linear_cka(feats[a], feats[b]).item()}

    out = {'analysis': args.analysis, 'weights': args.weights, 'cka_image_idx': idx, 'acc_on_cka_images': acc}
    pairs = list(itertools.combinations(range(len(dirs)), 2))
    pc = [pair(dirs[i], dirs[j]) for i, j in pairs]
    arch = {k: [p[k] for p in pc] for k in pc[0]}
    big = [n for n, (i, j) in enumerate(pairs) if flops[i] >= 76 and flops[j] >= 76]
    small = [n for n, (i, j) in enumerate(pairs) if flops[i] < 42 and flops[j] < 42]
    dF = np.array([abs(flops[i] - flops[j]) for i, j in pairs])
    out['arch_pairs'] = {'pairs': [[i, j] for i, j in pairs], 'cka': arch,
                         'summary': {k: summarize(v) for k, v in arch.items()},
                         'summary_>=76M': {k: summarize(np.array(v)[big]) for k, v in arch.items()},
                         'summary_<42M': {k: summarize(np.array(v)[small]) for k, v in arch.items()},
                         'by_dMACs': {'%d-%dM' % (lo, hi): {k: summarize(np.array(v)[(dF >= lo) & (dF < hi)])
                                                           for k, v in arch.items()}
                                      for lo, hi in [(0, 20), (20, 40), (40, 90)]}}
    out['seed_pairs'] = {}
    for name, s in SEED_SETS.items():
        sp = [pair(a, b) for a, b in itertools.combinations(s, 2)]
        out['seed_pairs'][name] = {'dirs': s, 'cka': {k: [p[k] for p in sp] for k in sp[0]},
                                   'summary': {k: summarize([p[k] for p in sp]) for k in sp[0]}}
    # retrained CKA vs retrained prediction diversity (normalized disagreement)
    out['vs_retrained_ndis'] = {}
    for split in ['valid', 'test']:
        nd = np.array(res[split]['pair_ndis'])
        for k, v in arch.items():
            out['vs_retrained_ndis']['%s/%s' % (split, k)] = {'spearman': spearman(-np.array(v), nd),
                                                              'spearman_>=76M': spearman(-np.array(v)[big], nd[big])}
    # supernet path CKA (2b, same archs and images) vs retrained CKA, pair by pair
    out['vs_supernet'] = {}
    for p in args.supernet_cka:
        sn = json.load(open(p))
        assert sn['cka_image_idx'] == idx, 'different CKA images: %s' % p
        assert [tuple(a) for a in sn['common']['archs']] == [tuple(a) for a in res['archs']], 'different archs: %s' % p
        r = {}
        for k in ['A', 'A_debiased']:
            s_v, r_v = np.array(sn['common']['pair_cka'][k]), np.array(arch[k])
            r[k] = {'supernet_mean': float(s_v.mean()), 'retrained_mean': float(r_v.mean()),
                    'spearman': spearman(s_v, r_v), 'spearman_>=76M': spearman(s_v[big], r_v[big]),
                    'partial_dMACs': partial(r_v, s_v, [dF])}
        out['vs_supernet'][p] = r

    json.dump(out, open(args.out, 'w'), indent=1)
    print('%d models, %d images (acc %.1f-%.1f%%)' % (len(all_dirs), len(idx), min(acc.values()), max(acc.values())))
    for k in arch:
        s, b, sm = out['arch_pairs']['summary'][k], out['arch_pairs']['summary_>=76M'][k], out['arch_pairs']['summary_<42M'][k]
        print('%-10s arch pairs %.4f +- %.4f (%.4f-%.4f) | >=76M %.4f | <42M %.4f | by |dMACs| %s' % (
            k, s['mean'], s['std'], s['min'], s['max'], b['mean'], sm['mean'],
            ' '.join('%s %.4f' % (n, v[k]['mean']) for n, v in out['arch_pairs']['by_dMACs'].items())))
        for name, v in out['seed_pairs'].items():
            print('%-10s seed pairs %s: %s' % (k, name, ' '.join('%.4f' % x for x in v['cka'][k])))
    for k, v in out['vs_retrained_ndis'].items():
        print('  -CKA vs retrained ndis %-14s Spearman %+.2f | >=76M %+.2f' % (k, v['spearman'], v['spearman_>=76M']))
    for p, r in out['vs_supernet'].items():
        for k, v in r.items():
            print('  supernet %s %-10s: supernet %.4f vs retrained %.4f | pairwise Spearman %+.2f (>=76M %+.2f, '
                  'partial |dMACs| %+.2f)' % (p, k, v['supernet_mean'], v['retrained_mean'], v['spearman'],
                                             v['spearman_>=76M'], v['partial_dMACs']))
    print('Saved to %s' % args.out)
