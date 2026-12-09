# Ensemble accuracy of supernet paths (Exp8: no orthogonality term, Exp9: with it) on the held-out valid split, to
# check whether the low feature CKA under the constraint (pairs whose last searchable layer differs) changes the
# accuracy of softmax-average ensembles of the paths, or only the part of the feature the classifier ignores.
# No training: the checkpoints are only read (sha256 checked before / after).
#
# Paths / BN: as supernet_output_diversity.py (17 archs >= 76M MACs, mode A = BN recalibrated on the same 5,000 train
# images, eval mode). Evaluation on the whole valid split (5,000).
# Saved: per-path softmax probabilities on valid (float32) and the labels, so pair / subset ensembles can be
# recomputed without the GPU; per-pair ensemble accuracy (136 pairs, itertools.combinations order).
# Checks: supernet valid accuracy reproduces <exp>/cka_eval/cka_eval_zero.json.
#
# usage: cd search && uv run python supernet_ensemble_acc.py --exp Exp8 --out ../Exp10/supernet_ens/Exp8.pt
import argparse
import hashlib
import itertools
import json
import os

import numpy as np
import torch

from cifar10_fairnas_evo import build_super_net, SupernetEvaluator
from supernet_cka_eval import cka_images
from supernet_output_diversity import measure

parser = argparse.ArgumentParser()
parser.add_argument('--exp', type=str, required=True, help='Exp8 or Exp9 (uses ../<exp>/fairnas_zero)')
parser.add_argument('--out', type=str, required=True)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--n_cka_images', type=int, default=2000)
parser.add_argument('--bn_images', type=int, default=5000)
parser.add_argument('--valid_size', type=int, default=5000)
parser.add_argument('--batch_size', type=int, default=500)
parser.add_argument('--n_worker', type=int, default=4)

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
    # constructed only to keep the random state identical to supernet_cka_eval.py / supernet_output_diversity.py
    cka_idx, cka_x, _ = cka_images(ev_args.dataset, args.n_cka_images, args.seed, args.valid_size, args.batch_size,
                                   args.n_worker)
    assert cka_idx == ref['cka_image_idx']
    cka_x = cka_x.to(device)
    y = torch.cat(ev.valid_y).cpu()

    common = json.load(open(os.path.join(root, 'Exp7/zero_all_analysis.json')))
    sel = [i for i, f in enumerate(common['flops_M']) if f >= 76]
    archs = [tuple(common['archs'][i]) for i in sel]
    assert [list(a) for a in archs] == [ref['common']['archs'][i] for i in sel]
    pairs = list(itertools.combinations(range(len(sel)), 2))

    probs, accs = [], []
    for n, a in enumerate(archs):
        logits, _, _, acc = measure(ev, a, cka_x)
        probs.append(torch.softmax(logits, 1).float().cpu())
        accs.append(acc)
        print('%s arch %2d/%d  supernet valid acc %.2f' % (args.exp, n + 1, len(archs), acc), flush=True)
    ref_acc = [ref['common']['supernet_acc'][i] for i in sel]
    assert np.allclose(accs, ref_acc, atol=1e-6), (accs, ref_acc)

    P = torch.stack(probs)  # 17 x 5000 x 100
    ens = lambda ms: 100.0 * (P[list(ms)].mean(0).argmax(1) == y).double().mean().item()
    pair_ens = [ens(p) for p in pairs]

    assert sha(ckpt) == ckpt_sha, 'checkpoint changed during the measurement'
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    torch.save({'exp': args.exp, 'checkpoint': ckpt, 'checkpoint_sha256': ckpt_sha, 'args': vars(args),
                'arch_dirs': [common['dirs'][i] for i in sel], 'archs': [list(a) for a in archs],
                'pairs': [list(p) for p in pairs], 'supernet_acc': accs, 'labels': y, 'probs': P,
                'pair_ens': pair_ens}, out_abs)
    print('pair ensemble mean %.2f | saved to %s' % (np.mean(pair_ens), out_abs))
