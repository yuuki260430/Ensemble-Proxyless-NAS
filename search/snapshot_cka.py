# Path CKA during fine-tuning from inherited supernet weights, every 10 epochs (Exp10/snap/<exp>/<arch>, written by
# snap_queue.sh with cifar10_run_exp.py --snapshot_every 10). Epoch 0 = the inherited weights (init).
# Per epoch and per pair of the 4 archs (6 pairs; 2 with the same last searchable layer, 4 with different ones):
#   CKA of the pooled final feature on the 2,000 CKA images (as finetune_analysis.py: eval mode with the model's own
#   BN statistics, centered, plain linear_cka and debiased_linear_cka), and normalized disagreement on test.
# Per epoch and model: test accuracy, CKA to its own epoch-0 feature, CKA to the final model of Exp10/main (the run
# used in all earlier results).
# Checks: epoch-100 snapshot == checkpoint/checkpoint.pth.tar of the same run; epoch 0 == Exp10/main init.
# No training; checkpoints are only read.
#
# usage: cd search && uv run python snapshot_cka.py --exp exp9 --out ../Exp10/snap/snapshot_cka_exp9.json
import argparse
import itertools
import json
import os

import numpy as np
import torch

from cifar10_ensemble_eval import run_setting, build_loader, predict
from models.normal_nets.proxyless_nets import ProxylessNASNets
from nas_manager import linear_cka, debiased_linear_cka
from supernet_cka_eval import cka_images, center

parser = argparse.ArgumentParser()
parser.add_argument('--exp', type=str, required=True, help='exp8 or exp9')
parser.add_argument('--out', type=str, required=True)
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
device = torch.device('cuda:0')
ROOT = os.path.abspath('..')
ARCHS = ['even6_min76_arch_02', 'near_front_arch_05', 'near_front_arch_02', 'near_front_arch_01']
EPOCHS = list(range(0, 101, 10))
dirs = {a: os.path.join(ROOT, 'Exp10/snap', args.exp, a) for a in ARCHS}
main = {a: os.path.join(ROOT, 'Exp10/main', args.exp, a) for a in ARCHS}
for a in ARCHS:
    assert os.path.isfile(os.path.join(dirs[a], 'output')), 'run not finished: ' + dirs[a]
common = json.load(open(os.path.join(ROOT, 'Exp7/zero_all_analysis.json')))
last = {}
for a in ARCHS:
    src = json.load(open(os.path.join(dirs[a], 'inherited.json')))['source_dir']
    last[a] = common['archs'][common['dirs'].index(src)][20]
pairs = list(itertools.combinations(range(len(ARCHS)), 2))


def state(a, e):
    p = os.path.join(dirs[a], 'init') if e == 0 else os.path.join(dirs[a], 'checkpoint', 'snap_e%03d.pth.tar' % e)
    sd = torch.load(p, map_location='cpu', weights_only=False)
    if e:
        assert sd['epoch'] == e
    return sd.get('state_dict', sd)


def build(a, sd):
    net = ProxylessNASNets.build_from_config(json.load(open(os.path.join(dirs[a], 'net.config'))))
    net.load_state_dict(sd)
    return net.to(device).eval()


dataset, vs = run_setting(list(dirs.values()))
loader = build_loader('test', 500, 4, dataset, vs)
ds = loader.dataset
y = torch.tensor(ds.dataset.targets)[ds.indices] if hasattr(ds, 'indices') else torch.tensor(ds.targets)
idx, xs, _ = cka_images(dataset, 2000, 0)
xs = xs.to(device)


@torch.no_grad()
def feature(net):
    return center(torch.cat([net(xs[s:s + 500], return_features=True)[1] for s in range(0, len(xs), 500)]).double())


# checks against the files of the same run and of Exp10/main
for a in ARCHS:
    s100, ck = state(a, 100), torch.load(os.path.join(dirs[a], 'checkpoint/checkpoint.pth.tar'), map_location='cpu',
                                         weights_only=False)['state_dict']
    assert all(torch.equal(s100[k], ck[k]) for k in ck), 'epoch-100 snapshot != checkpoint.pth.tar: ' + a
    m0 = torch.load(os.path.join(main[a], 'init'), map_location='cpu', weights_only=False)
    m0 = m0.get('state_dict', m0)
    assert all(torch.equal(state(a, 0)[k], m0[k]) for k in m0), 'init differs from Exp10/main: ' + a

main_feat, main_acc = {}, {}
for a in ARCHS:
    net = build(a, torch.load(os.path.join(main[a], 'checkpoint/checkpoint.pth.tar'), map_location='cpu',
                              weights_only=False)['state_dict'])
    main_feat[a] = feature(net)
    main_acc[a] = 100 * (predict(net, loader, device).argmax(1) == y).float().mean().item()

res = {'exp': args.exp, 'archs': ARCHS, 'last_op': [last[a] for a in ARCHS], 'pairs': [list(p) for p in pairs],
       'same_last': [last[ARCHS[i]] == last[ARCHS[j]] for i, j in pairs], 'epochs': EPOCHS, 'cka_image_idx_n': len(idx),
       'main_test_acc': [main_acc[a] for a in ARCHS], 'main_pair_cka': [linear_cka(main_feat[ARCHS[i]],
                                                                                 main_feat[ARCHS[j]]).item()
                                                                      for i, j in pairs],
       'by_epoch': []}
f0 = {}
for e in EPOCHS:
    feats, preds, acc = {}, {}, {}
    for a in ARCHS:
        net = build(a, state(a, e))
        feats[a] = feature(net)
        preds[a] = predict(net, loader, device).argmax(1)
        acc[a] = 100 * (preds[a] == y).float().mean().item()
    if e == 0:
        f0 = feats
    err = {a: 1 - acc[a] / 100 for a in ARCHS}
    row = {'epoch': e, 'test_acc': [acc[a] for a in ARCHS],
           'pair_cka': [linear_cka(feats[ARCHS[i]], feats[ARCHS[j]]).item() for i, j in pairs],
           'pair_cka_debiased': [debiased_linear_cka(feats[ARCHS[i]], feats[ARCHS[j]]).item() for i, j in pairs],
           'pair_ndis': [(preds[ARCHS[i]] != preds[ARCHS[j]]).float().mean().item() / (err[ARCHS[i]] + err[ARCHS[j]])
                         for i, j in pairs],
           'cka_to_init': [linear_cka(feats[a], f0[a]).item() for a in ARCHS],
           'cka_to_main_final': [linear_cka(feats[a], main_feat[a]).item() for a in ARCHS]}
    res['by_epoch'].append(row)
    sm = np.array(res['same_last'])
    pc = np.array(row['pair_cka'])
    print('epoch %3d  acc %s  CKA same %.3f diff %.3f  ndis %.3f  to-init %.3f' % (
        e, ' '.join('%.2f' % v for v in row['test_acc']), pc[sm].mean(), pc[~sm].mean(), np.mean(row['pair_ndis']),
        np.mean(row['cka_to_init'])), flush=True)
pc = np.array(res['main_pair_cka'])
print('Exp10/main final: acc %s  CKA same %.3f diff %.3f' % (' '.join('%.2f' % v for v in res['main_test_acc']),
                                                              pc[sm].mean(), pc[~sm].mean()))
json.dump(res, open(os.path.abspath(args.out), 'w'), indent=1)
print('Saved to', os.path.abspath(args.out))
