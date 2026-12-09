# Layer-wise linear CKA between supernet paths (Exp8: no orthogonality term, Exp9: with it), to check whether the
# ortho term only separated the last layer (the term is on the pooled penultimate feature, and in a strict-fairness
# step every pair of paths differs in every layer, including the last one).
# No training: the checkpoints are only read (sha256 checked before / after).
#
# Paths: the 17 Zero-space archs >= 76M MACs of Exp7/zero_all_analysis.json, 136 pairs in
#        itertools.combinations order (same as finetune_analysis.py).
# Features (mode A of supernet_cka_eval.py: BN recalibrated on the same 5,000 train images, eval mode, the same
# 2,000 held-out valid images):
#   s1..s6 : output of the last block of each stage (blocks 4, 8, 12, 16, 20, 21), flattened (C*H*W) and
#            spatially averaged (C)
#   final  : pooled penultimate feature (1280), the one used by the ortho term and by cka_eval_zero.json
# CKA from the n x n Gram matrices of centered features (float64): linear CKA (same as nas_manager.linear_cka) and
# the debiased version (same estimator as nas_manager.debiased_linear_cka). The flattened maps have d >> n, where
# the plain estimator is biased upwards, so the debiased value is reported too.
# Checks: 'final' linear CKA and supernet valid accuracy must match <exp>/cka_eval/cka_eval_zero.json.
#
# usage: cd search && uv run python supernet_cka_layers.py --exp Exp8 --out ../Exp10/layer_cka/Exp8.json
import argparse
import hashlib
import itertools
import json
import os

import numpy as np
import torch

from cifar10_fairnas_evo import build_super_net, SupernetEvaluator
from modules.mix_op import MixedEdge
from nas_manager import linear_cka, debiased_linear_cka
from supernet_cka_eval import cka_images, center

parser = argparse.ArgumentParser()
parser.add_argument('--exp', type=str, required=True, help='Exp8 or Exp9 (uses ../<exp>/fairnas_zero)')
parser.add_argument('--out', type=str, required=True)
parser.add_argument('--gpu', type=str, default='0')
# the same values as supernet_cka_eval.py (cka_eval_zero.json); checked against its saved args below
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--n_cka_images', type=int, default=2000)
parser.add_argument('--bn_images', type=int, default=5000)
parser.add_argument('--valid_size', type=int, default=5000)
parser.add_argument('--batch_size', type=int, default=500)
parser.add_argument('--n_worker', type=int, default=4)


def hsic_u(k, l):
    """ unbiased HSIC from Gram matrices (same formula as in nas_manager.debiased_linear_cka) """
    n = k.shape[0]
    k = k - torch.diag_embed(torch.diagonal(k))
    l = l - torch.diag_embed(torch.diagonal(l))
    return ((k * l).sum() + k.sum() * l.sum() / ((n - 1) * (n - 2))
            - 2.0 / (n - 2) * (k.sum(0) @ l.sum(0))) / (n * (n - 3))


def gram_cka(k, l):
    lin = ((k * l).sum() / (k.norm() * l.norm())).item()
    deb = (hsic_u(k, l) / (hsic_u(k, k) * hsic_u(l, l)).clamp_min(1e-30).sqrt()).item()
    return lin, deb


@torch.no_grad()
def measure(ev, arch, xs, stage_ends):
    """ mode A of supernet_cka_eval.measure, plus forward hooks on the last block of each stage """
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
    store = {s: [] for s in range(len(stage_ends))}
    hooks = [ev.net.blocks[b].register_forward_hook(lambda m, i, o, s=s: store[s].append(o.detach()))
             for s, b in enumerate(stage_ends)]
    final = torch.cat([ev.net(xs[s:s + 500], return_features=True)[1] for s in range(0, len(xs), 500)])
    for h in hooks:
        h.remove()
    ev.net.unused_modules_back()
    grams = {}
    for s in range(len(stage_ends)):
        f = torch.cat(store[s])  # n x C x H x W
        for kind, g in (('flat', f.flatten(1)), ('pool', f.mean((2, 3)))):
            g = center(g.double())
            grams['s%d_%s' % (s + 1, kind)] = (g @ g.t()).cpu()
    g = center(final.double())
    grams['final'] = (g @ g.t()).cpu()
    return grams, final.cpu(), acc


if __name__ == '__main__':
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    # the same seeding / construction order as supernet_cka_eval.py, so the BN images (augmented once) are identical
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda:0')
    root = os.path.abspath('..')
    supernet_path = os.path.join(root, args.exp, 'fairnas_zero')
    ckpt = os.path.join(supernet_path, 'checkpoint/warmup.pth.tar')
    out_abs = os.path.abspath(args.out)
    assert not out_abs.startswith(supernet_path + os.sep), '--out must be outside the supernet directory'
    ref = json.load(open(os.path.join(root, args.exp, 'cka_eval/cka_eval_zero.json')))
    for k in ('seed', 'n_cka_images', 'bn_images', 'valid_size', 'batch_size', 'n_worker'):
        assert ref['args'][k] == getattr(args, k), k
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    ckpt_sha = sha(ckpt)
    assert ckpt_sha == ref['checkpoint_sha256']

    cfg = json.load(open(os.path.join(supernet_path, 'supernet.config')))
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
    assert cka_idx == ref['cka_image_idx']
    cka_x = cka_x.to(device)

    n_cells = [int(v) for v in cfg['n_cell_stages'].split(',')]
    assert len(ev.net.blocks) == 1 + sum(n_cells) and len(ev.edges) == sum(n_cells)
    stage_ends = list(np.cumsum(n_cells))  # blocks[0] is the fixed first MBConv
    assert not isinstance(ev.net.blocks[0].mobile_inverted_conv, MixedEdge)

    common = json.load(open(os.path.join(root, 'Exp7/zero_all_analysis.json')))
    sel = [i for i, f in enumerate(common['flops_M']) if f >= 76]
    archs = [tuple(common['archs'][i]) for i in sel]
    assert [list(a) for a in archs] == [ref['common']['archs'][i] for i in sel]
    pairs = list(itertools.combinations(range(len(sel)), 2))

    grams, finals, accs = [], [], []
    for n, a in enumerate(archs):
        g, f, acc = measure(ev, a, cka_x, stage_ends)
        grams.append(g); finals.append(f); accs.append(acc)
        print('%s arch %2d/%d  supernet valid acc %.2f' % (args.exp, n + 1, len(archs), acc), flush=True)

    # checks against cka_eval_zero.json
    ref_acc = [ref['common']['supernet_acc'][i] for i in sel]
    assert np.allclose(accs, ref_acc, atol=1e-6), (accs, ref_acc)
    pos = {tuple(p): k for k, p in enumerate(ref['common']['pairs'])}
    ref_final = np.array([ref['common']['pair_cka']['A'][pos[(sel[i], sel[j])]] for i, j in pairs])

    layers = list(grams[0].keys())
    out = {'exp': args.exp, 'checkpoint': ckpt, 'args': vars(args), 'stage_end_blocks': [int(b) for b in stage_ends],
           'arch_dirs': [common['dirs'][i] for i in sel], 'pairs': [list(p) for p in pairs],
           'supernet_acc': accs, 'linear': {}, 'debiased': {}}
    for L in layers:
        gs = [g[L].to(device) for g in grams]
        vals = [gram_cka(gs[i], gs[j]) for i, j in pairs]
        out['linear'][L] = [v[0] for v in vals]
        out['debiased'][L] = [v[1] for v in vals]
        del gs
    err = np.abs(np.array(out['linear']['final']) - ref_final).max()
    assert err < 1e-4, 'final CKA does not reproduce cka_eval_zero.json: %g' % err
    i, j = pairs[0]  # the Gram-based debiased value is the same function as nas_manager's
    fi, fj = center(finals[i].double()), center(finals[j].double())  # centered in float64, as for the Grams
    d0, l0 = debiased_linear_cka(fi, fj).item(), linear_cka(fi, fj).item()
    print('self-check pair 0: debiased %.8f vs %.8f, linear %.8f vs %.8f'
          % (d0, out['debiased']['final'][0], l0, out['linear']['final'][0]))
    assert abs(d0 - out['debiased']['final'][0]) < 1e-6 and abs(l0 - out['linear']['final'][0]) < 1e-6
    out['check'] = {'final_vs_cka_eval_zero_max_abs_diff': float(err)}

    assert sha(ckpt) == ckpt_sha, 'checkpoint changed during the measurement'
    out['checkpoint_sha256'] = ckpt_sha
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    json.dump(out, open(out_abs, 'w'), indent=1)
    print('final CKA reproduces cka_eval_zero.json (max |diff| %.2e)' % err)
    for L in layers:
        print('%-8s linear %.3f  debiased %.3f' % (L, np.mean(out['linear'][L]), np.mean(out['debiased'][L])))
    print('Saved to', out_abs)
