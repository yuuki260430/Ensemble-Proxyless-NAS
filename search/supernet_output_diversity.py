# Output-level diversity between supernet paths (Exp8: no orthogonality term, Exp9: with it): does the low CKA of
# the pooled feature under the constraint (0.07 for pairs whose last layer differs) also change the predictions of the
# shared classifier, or is it a difference the classifier maps back to the same predictions?
# No training: the checkpoints are only read (sha256 checked before / after).
#
# Paths: the 17 Zero-space archs >= 76M MACs of Exp7/zero_all_analysis.json, 136 pairs in
#        itertools.combinations order (same as finetune_analysis.py). Mode A of supernet_cka_eval.py (BN
#        recalibrated on the same 5,000 train images, eval mode).
# Per pair:
#   on the whole held-out valid split (5,000; the split of the supernet accuracy, never used for training):
#     dis  : fraction of images with different predicted classes
#     ndis : dis / (err_a + err_b)   (same normalization as finetune_analysis.py)
#     tv   : mean total variation distance between the softmax outputs, 0.5 * sum |p - q|
#   on the 2,000 CKA images of cka_eval_zero.json: linear CKA of the pooled feature (check), the logits and the
#     softmax probabilities (centered over the images, float64)
# Checks: supernet valid accuracy and the feature CKA must match <exp>/cka_eval/cka_eval_zero.json.
#
# usage: cd search && uv run python supernet_output_diversity.py --exp Exp8 --out ../Exp10/output_div/Exp8.json
import argparse
import hashlib
import itertools
import json
import os

import numpy as np
import torch

from cifar10_fairnas_evo import build_super_net, SupernetEvaluator
from modules.mix_op import MixedEdge
from nas_manager import linear_cka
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


@torch.no_grad()
def measure(ev, arch, xs):
    """ mode A of supernet_cka_eval.measure; returns valid logits, CKA-image features and logits, accuracy """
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
    logits_valid = torch.cat([ev.net(x) for x in ev.valid_x]).double()
    out = [ev.net(xs[s:s + 500], return_features=True) for s in range(0, len(xs), 500)]
    ev.net.unused_modules_back()
    logits_cka = torch.cat([o[0] for o in out]).double()
    feat_cka = torch.cat([o[1] for o in out]).double()
    acc = 100.0 * (logits_valid.argmax(1) == torch.cat(ev.valid_y)).sum().item() / ev.n_valid
    return logits_valid, feat_cka, logits_cka, acc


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
    y_valid = torch.cat(ev.valid_y)

    common = json.load(open(os.path.join(root, 'Exp7/zero_all_analysis.json')))
    sel = [i for i, f in enumerate(common['flops_M']) if f >= 76]
    archs = [tuple(common['archs'][i]) for i in sel]
    assert [list(a) for a in archs] == [ref['common']['archs'][i] for i in sel]
    pairs = list(itertools.combinations(range(len(sel)), 2))

    M = []
    for n, a in enumerate(archs):
        M.append(measure(ev, a, cka_x))
        print('%s arch %2d/%d  supernet valid acc %.2f' % (args.exp, n + 1, len(archs), M[-1][3]), flush=True)
    accs = [m[3] for m in M]
    ref_acc = [ref['common']['supernet_acc'][i] for i in sel]
    assert np.allclose(accs, ref_acc, atol=1e-6), (accs, ref_acc)

    pred = [m[0].argmax(1) for m in M]
    prob = [torch.softmax(m[0], 1) for m in M]
    wrong = [p != y_valid for p in pred]
    probc = [torch.softmax(m[2], 1) for m in M]
    keys = ('dis', 'ndis', 'tv', 'cka_feature', 'cka_logits', 'cka_probs')
    out = {k: [] for k in keys}
    for i, j in pairs:
        dis = (pred[i] != pred[j]).double().mean().item()
        out['dis'].append(dis)
        out['ndis'].append(dis / (wrong[i].double().mean().item() + wrong[j].double().mean().item()))
        out['tv'].append(0.5 * (prob[i] - prob[j]).abs().sum(1).mean().item())
        out['cka_feature'].append(linear_cka(center(M[i][1]), center(M[j][1])).item())
        out['cka_logits'].append(linear_cka(center(M[i][2]), center(M[j][2])).item())
        out['cka_probs'].append(linear_cka(center(probc[i]), center(probc[j])).item())
    pos = {tuple(p): k for k, p in enumerate(ref['common']['pairs'])}
    ref_feat = np.array([ref['common']['pair_cka']['A'][pos[(sel[i], sel[j])]] for i, j in pairs])
    err = np.abs(np.array(out['cka_feature']) - ref_feat).max()
    assert err < 1e-4, 'feature CKA does not reproduce cka_eval_zero.json: %g' % err

    assert sha(ckpt) == ckpt_sha, 'checkpoint changed during the measurement'
    res = {'exp': args.exp, 'checkpoint': ckpt, 'checkpoint_sha256': ckpt_sha, 'args': vars(args),
           'arch_dirs': [common['dirs'][i] for i in sel], 'archs': [list(a) for a in archs],
           'pairs': [list(p) for p in pairs], 'supernet_acc': accs,
           'check': {'feature_cka_vs_cka_eval_zero_max_abs_diff': float(err)}, 'pair': out}
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    json.dump(res, open(out_abs, 'w'), indent=1)
    print('feature CKA reproduces cka_eval_zero.json (max |diff| %.2e)' % err)
    for k in keys:
        print('%-12s mean %.4f' % (k, np.mean(out[k])))
    print('Saved to', out_abs)
