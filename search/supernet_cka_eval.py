# Representation similarity (linear CKA) between paths of a trained FairNAS supernet, measured the same way for any
# supernet (Exp8: without the orthogonality term, Exp9: with it). The checkpoint is only read.
#
# Paths
#  (1) fair : 10 sets of m paths sampled like one FairNAS step (fair_paths: every op of every layer used once per set,
#             layers with fewer ops padded at random), fixed seed -> the same 10 x m paths for every supernet
#  (2a) own : the K models exported by this supernet's NSGA-II (<evo_path>/pareto/arch_XX; export rule checked against
#             their net.config)
#  (2b) common: the 27 Zero-space archs retrained in Exp7 (same archs for every supernet, main comparison); the CKA is
#             also compared with their retrained pairwise normalized disagreement (Exp7/zero_all_analysis.json)
#
# Images (fixed): BN recalibration on 5,000 train images (same as the evolutionary search, seed 0), features of 2,000
# images of the held-out valid split chosen by dataset index (cka_images(); the same images in retrained_cka_eval.py),
# no augmentation; accuracy on the whole valid split (5,000).
#
# BN / feature modes
#  A (main)     : per path, reset BN running stats and recompute them on the 5,000 train images, then eval mode; CKA
#                 over the 2,000 features centered over the 2,000 images
#  B (reference): train mode, BN normalized by the statistics of each batch of 250 of the same 2,000 images (as in
#                 supernet training); CKA per batch (centered within the batch), averaged over the 8 batches
# CKA: linear CKA as in the training loss (nas_manager.linear_cka, centered features) and its debiased version
# (unbiased HSIC estimator of Song et al. 2012 on centered features, as in the reference code of Kornblith et al. 2019).
#
# usage: cd search && uv run python supernet_cka_eval.py --supernet_path ../Exp8/fairnas_zero --evo_path ../Exp8/evo_zero \
#            --out ../Exp8/cka_eval_zero.json
import argparse
import hashlib
import itertools
import json
import os

import numpy as np
import torch

from cifar10_fairnas_evo import build_super_net, to_normal_net, SupernetEvaluator
from data_providers.cifar10 import get_cifar_provider
from cifar100_diversity_proxy import spearman, partial
from modules.mix_op import MixedEdge
from nas_manager import linear_cka, debiased_linear_cka  # the same functions as the training loss / log

parser = argparse.ArgumentParser()
parser.add_argument('--supernet_path', type=str, required=True)
parser.add_argument('--checkpoint', type=str, default=None, help='default: <supernet_path>/checkpoint/warmup.pth.tar')
parser.add_argument('--evo_path', type=str, default=None, help='NSGA-II output of this supernet, for (2a)')
parser.add_argument('--common', type=str, default='../Exp7/zero_all_analysis.json', help='archs for (2b)')
parser.add_argument('--out', type=str, required=True)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--n_fair_sets', type=int, default=10)
parser.add_argument('--n_cka_images', type=int, default=2000)
parser.add_argument('--b_batch', type=int, default=250, help='batch size of mode B')
parser.add_argument('--bn_images', type=int, default=5000)
parser.add_argument('--valid_size', type=int, default=5000)
parser.add_argument('--batch_size', type=int, default=500)
parser.add_argument('--n_worker', type=int, default=4)


def cka_images(dataset, n, seed, valid_size=5000, batch_size=500, n_worker=4):
    """
    the n images used for CKA: a fixed random subset (seed) of the held-out valid split (fixed by
    DataProvider.VALID_SEED, never used for training by the supernets or the retrained models), chosen by dataset
    index so that every script gets exactly the same images in the same order; no augmentation
    """
    provider = get_cifar_provider(dataset)(train_batch_size=batch_size, test_batch_size=batch_size,
                                           valid_size=valid_size, n_worker=n_worker)
    valid_idx = sorted(provider.valid.sampler.indices)
    g = torch.Generator()
    g.manual_seed(seed)
    idx = [valid_idx[i] for i in torch.randperm(len(valid_idx), generator=g)[:n].tolist()]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(provider.valid.dataset, idx), batch_size=batch_size,
                                         shuffle=False, num_workers=n_worker)
    xs, ys = zip(*loader)
    return idx, torch.cat(xs), torch.cat(ys)


def center(f):
    return f - f.mean(0, keepdim=True)


def fair_path_sets(n_choices, n_sets, seed):
    """ same construction as ArchSearchRunManager.fair_paths, with its own fixed random state """
    rng = np.random.RandomState(seed)
    m = max(n_choices)
    sets = []
    for _ in range(n_sets):
        perms = []
        for n in n_choices:
            perm = list(rng.permutation(n)) + list(rng.choice(n, m - n))
            perms.append(perm)
        sets.append([tuple(int(perm[k]) for perm in perms) for k in range(m)])
    return sets


def exported_archs(evo_path, super_net):
    """ archs of <evo_path>/pareto/arch_XX: K evenly spaced (by MACs) on the front, as exported by the NSGA-II """
    cand = json.load(open(os.path.join(evo_path, 'candidates.json')))
    front = sorted(cand['pareto_front'], key=lambda r: r['flops_M'])
    dirs = sorted(d for d in os.listdir(os.path.join(evo_path, 'pareto')) if d.startswith('arch_'))
    picks = [tuple(front[int(round(i))]['arch']) for i in np.linspace(0, len(front) - 1, len(dirs))]
    for d, a in zip(dirs, picks):  # check the mapping against the exported net.config
        exported = json.load(open(os.path.join(evo_path, 'pareto', d, 'net.config')))['blocks']
        rebuilt = to_normal_net(super_net, a).config['blocks']
        assert json.dumps(exported, sort_keys=True) == json.dumps(rebuilt, sort_keys=True), 'export rule mismatch: ' + d
    return picks, [os.path.join(os.path.relpath(evo_path), 'pareto', d) for d in dirs]


@torch.no_grad()
def measure(ev, arch, xs, b_batch):
    """ mode A: BN recalibrated, eval; mode B: train-mode batch statistics. Returns features and valid accuracy """
    MixedEdge.MODE = None
    for e, i in zip(ev.edges, arch):
        e.active_index = [i]
        e.inactive_index = [j for j in range(e.n_choices) if j != i]
    ev.net.unused_modules_off()
    for m in ev.net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    ev.net.train()
    for x in ev.bn_batches:
        ev.net(x)
    ev.net.eval()
    correct = sum((ev.net(x).argmax(1) == y).sum().item() for x, y in zip(ev.valid_x, ev.valid_y))
    acc = 100.0 * correct / ev.n_valid
    feat_a = torch.cat([ev.net(xs[s:s + 500], return_features=True)[1] for s in range(0, len(xs), 500)])
    ev.net.train()  # mode B (running stats are reset again for the next path)
    feat_b = [ev.net(xs[s:s + b_batch], return_features=True)[1] for s in range(0, len(xs), b_batch)]
    ev.net.unused_modules_back()
    return feat_a, feat_b, acc


def pair_cka(fa, fb, i, j):
    a_i, a_j = center(fa[i]), center(fa[j])
    return {
        'A': linear_cka(a_i, a_j).item(),
        'A_debiased': debiased_linear_cka(a_i, a_j).item(),
        'B': float(np.mean([linear_cka(center(x), center(y)).item() for x, y in zip(fb[i], fb[j])])),
        'B_debiased': float(np.mean([debiased_linear_cka(center(x), center(y)).item() for x, y in zip(fb[i], fb[j])])),
    }


def summarize(pairs):
    return {k: {'mean': float(np.mean([p[k] for p in pairs])), 'std': float(np.std([p[k] for p in pairs])),
                'min': float(np.min([p[k] for p in pairs])), 'max': float(np.max([p[k] for p in pairs]))}
            for k in pairs[0]}


if __name__ == '__main__':
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    # same images / augmentation of the BN images / kernels on every run
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda:0')
    ckpt = args.checkpoint or os.path.join(args.supernet_path, 'checkpoint/warmup.pth.tar')
    out_abs = os.path.abspath(args.out)
    assert out_abs != os.path.abspath(ckpt) and not out_abs.startswith(os.path.abspath(args.supernet_path) + os.sep), \
        '--out must be outside the supernet directory (the checkpoint is read only)'
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    ckpt_sha = sha(ckpt)
    cfg = json.load(open(os.path.join(args.supernet_path, 'supernet.config')))
    net = build_super_net(cfg)
    sd = net.state_dict()
    sd.update(torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict'])  # read only
    net.load_state_dict(sd)
    ev_args = argparse.Namespace(dataset=cfg.get('dataset', 'cifar10'), batch_size=args.batch_size,
                                 valid_size=args.valid_size, n_worker=args.n_worker, manual_seed=args.seed,
                                 bn_images=args.bn_images)
    ev = SupernetEvaluator(net, ev_args, device)
    cka_idx, cka_x, _ = cka_images(ev_args.dataset, args.n_cka_images, args.seed, args.valid_size, args.batch_size,
                                   args.n_worker)
    cka_x = cka_x.to(device)
    n_choices = [e.n_choices for e in ev.edges]

    groups = {'fair': [a for s in fair_path_sets(n_choices, args.n_fair_sets, args.seed) for a in s]}
    own_dirs = None
    if args.evo_path:
        groups['own'], own_dirs = exported_archs(args.evo_path, net.cpu())
        net.to(device)
    common = json.load(open(args.common))
    groups['common'] = [tuple(a) for a in common['archs']]
    for name, archs in groups.items():
        assert all(len(a) == len(n_choices) and all(i < n for i, n in zip(a, n_choices)) for a in archs), name

    out = {'supernet_path': args.supernet_path, 'checkpoint': ckpt, 'args': vars(args), 'cka_image_idx': cka_idx,
           'supernet_config': cfg.get('training', {}), 'n_choices': n_choices}
    cache = {}
    for name, archs in groups.items():
        for a in archs:
            if a not in cache:
                cache[a] = measure(ev, a, cka_x, args.b_batch)
        fa = {a: cache[a][0] for a in archs}
        fb = {a: cache[a][1] for a in archs}
        r = {'archs': [list(a) for a in archs], 'supernet_acc': [cache[a][2] for a in archs]}
        if name == 'fair':
            m = max(n_choices)
            sets = [archs[s * m:(s + 1) * m] for s in range(args.n_fair_sets)]
            per_set = [summarize([pair_cka(fa, fb, x, y) for x, y in itertools.combinations(s, 2)]) for s in sets]
            r['per_set_mean'] = {k: [p[k]['mean'] for p in per_set] for k in per_set[0]}
            r['summary'] = {k: {'mean': float(np.mean(v)), 'std_over_sets': float(np.std(v))}
                            for k, v in r['per_set_mean'].items()}
        else:
            pairs = list(itertools.combinations(range(len(archs)), 2))
            pc = [pair_cka(fa, fb, archs[i], archs[j]) for i, j in pairs]
            r['pairs'] = [[i, j] for i, j in pairs]
            r['pair_cka'] = {k: [p[k] for p in pc] for k in pc[0]}
            r['summary'] = summarize(pc)
            if name == 'own':
                r['dirs'] = own_dirs
            if name == 'common':
                sup = np.array(r['supernet_acc'])
                flops = np.array(common['flops_M'])
                dF = [abs(flops[i] - flops[j]) for i, j in pairs]
                dQ = [abs(sup[i] - sup[j]) for i, j in pairs]
                mQ = [min(sup[i], sup[j]) for i, j in pairs]
                big = [k for k, (i, j) in enumerate(pairs) if flops[i] >= 76 and flops[j] >= 76]
                r['vs_retrained_ndis'] = {}
                for split in ['valid', 'test']:
                    nd = np.array(common[split]['pair_ndis'])
                    for k, v in r['pair_cka'].items():
                        div = -np.array(v)  # larger = more dissimilar representation
                        r['vs_retrained_ndis']['%s/%s' % (split, k)] = {
                            'spearman': spearman(div, nd), 'partial_size_quality': partial(nd, div, [dF, dQ, mQ]),
                            'spearman_>=76M': spearman(div[big], nd[big]),
                            'partial_>=76M': partial(nd[big], div[big], [np.array(dF)[big], np.array(dQ)[big],
                                                                         np.array(mQ)[big]])}
        out[name] = r

    assert sha(ckpt) == ckpt_sha, 'checkpoint changed during the measurement'
    out['checkpoint_sha256'] = ckpt_sha
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    json.dump(out, open(out_abs, 'w'), indent=1)
    print('supernet %s | %d paths measured' % (args.supernet_path, len(cache)))
    for name in groups:
        s = out[name]['summary']
        print('%-7s %s' % (name, ' | '.join('%s %.4f' % (k, v['mean']) for k, v in s.items())))
    for k, v in out['common']['vs_retrained_ndis'].items():
        print('  common, -CKA vs retrained ndis %-14s Spearman %+.2f partial %+.2f | >=76M Spearman %+.2f partial %+.2f' % (
            k, v['spearman'], v['partial_size_quality'], v['spearman_>=76M'], v['partial_>=76M']))
    print('Saved to %s' % args.out)
