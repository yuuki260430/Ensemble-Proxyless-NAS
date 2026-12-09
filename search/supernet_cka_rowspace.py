# Pooled-feature CKA between supernet paths (Exp8: no orthogonality term, Exp9: with it), split into the part the
# shared classifier reads and the part it ignores. With the classifier weight W (100 x 1280) = U S V^T, Q = the
# right singular vectors of the nonzero singular values (row space of W, r <= 100 directions):
#   row  : f Q          (coordinates in the row space; linear CKA is invariant to orthogonal transforms)
#   perp : f - f Q Q^T  (orthogonal complement, 1280 - r directions; logits do not depend on it)
# Linear CKA (plain, nas_manager.linear_cka) and debiased (nas_manager.debiased_linear_cka) of the centered
# features, plus the share of each path's feature variance that lies in the row space.
# No training: the checkpoints are only read (sha256 checked before / after).
# Paths / images / BN: as supernet_output_diversity.py (17 archs >= 76M, 136 pairs, mode A, the 2,000 CKA images).
# Checks: supernet valid accuracy and the full-feature CKA reproduce <exp>/cka_eval/cka_eval_zero.json; the logits
# equal f W^T + b; row + perp reconstructs f.
#
# usage: cd search && uv run python supernet_cka_rowspace.py --exp Exp8 --out ../Exp10/rowspace_cka/Exp8.json
import argparse
import hashlib
import itertools
import json
import os

import numpy as np
import torch

from cifar10_fairnas_evo import build_super_net, SupernetEvaluator
from nas_manager import linear_cka, debiased_linear_cka
from supernet_cka_eval import cka_images, center
from supernet_output_diversity import measure  # mode A, returns valid logits, CKA features / logits, accuracy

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
    cka_idx, cka_x, _ = cka_images(ev_args.dataset, args.n_cka_images, args.seed, args.valid_size, args.batch_size,
                                   args.n_worker)
    assert cka_idx == ref['cka_image_idx']
    cka_x = cka_x.to(device)

    # row space of the shared classifier
    W = ev.net.classifier.linear.weight.detach().double()
    b = ev.net.classifier.linear.bias.detach().double()
    _, S, Vh = torch.linalg.svd(W, full_matrices=False)
    r = int((S > S.max() * 1e-6).sum())
    Q = Vh[:r].t()  # 1280 x r, orthonormal columns

    common = json.load(open(os.path.join(root, 'Exp7/zero_all_analysis.json')))
    sel = [i for i, f in enumerate(common['flops_M']) if f >= 76]
    archs = [tuple(common['archs'][i]) for i in sel]
    assert [list(a) for a in archs] == [ref['common']['archs'][i] for i in sel]
    pairs = list(itertools.combinations(range(len(sel)), 2))

    feats, accs, share, logit_err, rec_err = [], [], [], 0.0, 0.0
    for n, a in enumerate(archs):
        _, f, logits, acc = measure(ev, a, cka_x)
        logit_err = max(logit_err, (f @ W.t() + b - logits).abs().max().item())
        fc = center(f)
        row, perp = fc @ Q, fc - fc @ Q @ Q.t()
        rec_err = max(rec_err, (row @ Q.t() + perp - fc).abs().max().item())
        feats.append({'full': fc, 'row': row, 'perp': perp})
        share.append((row.pow(2).sum() / fc.pow(2).sum()).item())
        accs.append(acc)
        print('%s arch %2d/%d  acc %.2f  row-space variance share %.3f' % (args.exp, n + 1, len(archs), acc, share[-1]),
              flush=True)
    ref_acc = [ref['common']['supernet_acc'][i] for i in sel]
    assert np.allclose(accs, ref_acc, atol=1e-6), (accs, ref_acc)
    assert logit_err < 1e-3, 'logits != f W^T + b: %g' % logit_err
    assert rec_err < 1e-8, rec_err

    out = {}
    for part in ('full', 'row', 'perp'):
        out[part] = {'linear': [linear_cka(feats[i][part], feats[j][part]).item() for i, j in pairs],
                     'debiased': [debiased_linear_cka(feats[i][part], feats[j][part]).item() for i, j in pairs]}
    pos = {tuple(p): k for k, p in enumerate(ref['common']['pairs'])}
    ref_feat = np.array([ref['common']['pair_cka']['A'][pos[(sel[i], sel[j])]] for i, j in pairs])
    err = np.abs(np.array(out['full']['linear']) - ref_feat).max()
    assert err < 1e-4, 'full-feature CKA does not reproduce cka_eval_zero.json: %g' % err

    assert sha(ckpt) == ckpt_sha, 'checkpoint changed during the measurement'
    res = {'exp': args.exp, 'checkpoint': ckpt, 'checkpoint_sha256': ckpt_sha, 'args': vars(args),
           'arch_dirs': [common['dirs'][i] for i in sel], 'archs': [list(a) for a in archs],
           'pairs': [list(p) for p in pairs], 'supernet_acc': accs, 'row_rank': r,
           'singular_values': S.tolist(), 'row_variance_share': share,
           'check': {'full_cka_vs_cka_eval_zero_max_abs_diff': float(err), 'logits_max_abs_err': logit_err,
                     'reconstruction_max_abs_err': rec_err},
           'pair_cka': out}
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    json.dump(res, open(out_abs, 'w'), indent=1)
    print('row-space rank %d | checks: full CKA diff %.2e, logits err %.2e, reconstruction err %.2e'
          % (r, err, logit_err, rec_err))
    for part in out:
        print('%-5s linear %.4f  debiased %.4f' % (part, np.mean(out[part]['linear']), np.mean(out[part]['debiased'])))
    print('Saved to', out_abs)
