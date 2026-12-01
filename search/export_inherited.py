# Export inherited weights of given archs from a trained FairNAS supernet, for fine-tuning with cifar10_run_exp.py
# (which loads <dir>/init when it exists). The checkpoint is only read.
# Per arch: fix the path, recalibrate BN on the same 5,000 train images as the evolutionary search / supernet_cka_eval.py
# (SupernetEvaluator), convert to a standalone net and save its state_dict as <out>/<name>/init, with the net.config
# of the retrained Exp7 model (blocks checked against the converted net, so the scratch and fine-tuned models are the
# same network). Check: the standalone net in eval mode gives the same valid accuracy as the supernet path.
# usage: cd search && uv run python export_inherited.py --supernet_path ../Exp8/fairnas_zero --out ../Exp10/init/exp8 \
#            --dirs Exp7/evo_zero/even6_min76/arch_02 Exp7/evo_zero/near_front/arch_05
import argparse
import copy
import hashlib
import json
import os
import shutil

import numpy as np
import torch

from cifar10_fairnas_evo import build_super_net, to_normal_net, SupernetEvaluator
from models.normal_nets.proxyless_nets import ProxylessNASNets

parser = argparse.ArgumentParser()
parser.add_argument('--supernet_path', type=str, required=True)
parser.add_argument('--checkpoint', type=str, default=None, help='default: <supernet_path>/checkpoint/warmup.pth.tar')
parser.add_argument('--analysis', type=str, default='../Exp7/zero_all_analysis.json', help='dirs -> archs')
parser.add_argument('--dirs', type=str, nargs='+', required=True, help='Exp7 model dirs (relative to the repo root)')
parser.add_argument('--out', type=str, required=True)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--manual_seed', type=int, default=0, help='BN images (same as the evolutionary search)')
parser.add_argument('--valid_size', type=int, default=5000)
parser.add_argument('--bn_images', type=int, default=5000)
parser.add_argument('--batch_size', type=int, default=500)
parser.add_argument('--n_worker', type=int, default=4)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def dir_name(d):
    return d.replace('Exp7/evo_zero/', '').replace('/', '_')


if __name__ == '__main__':
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    torch.manual_seed(args.manual_seed)
    np.random.seed(args.manual_seed)
    device = torch.device('cuda:0')
    root = os.path.abspath('..')
    assert not os.path.abspath(args.out).startswith(os.path.abspath(args.supernet_path)), 'do not write into the supernet'

    cfg = json.load(open(os.path.join(args.supernet_path, 'supernet.config')))
    args.dataset = cfg.get('dataset', 'cifar10')
    ckpt_path = args.checkpoint or os.path.join(args.supernet_path, 'checkpoint', 'warmup.pth.tar')
    sha_before = sha256(ckpt_path)
    super_net = build_super_net(cfg)
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    assert not checkpoint.get('warmup', False), 'supernet training is not finished'
    model_dict = super_net.state_dict()
    model_dict.update(checkpoint['state_dict'])
    super_net.load_state_dict(model_dict)
    ev = SupernetEvaluator(super_net, args, device)

    res = json.load(open(args.analysis))
    arch_of = {d: tuple(a) for d, a in zip(res['dirs'], res['archs'])}
    summary = []
    for d in args.dirs:
        arch = arch_of[d]
        net_config = json.load(open(os.path.join(root, d, 'net.config')))
        sup_acc = ev.accuracy(arch)  # leaves the recalibrated BN statistics in the supernet
        converted = to_normal_net(ev.net, arch)  # deep copy, BN statistics included
        assert json.dumps(converted.config['blocks'], sort_keys=True) == \
            json.dumps(net_config['blocks'], sort_keys=True), 'net.config mismatch: ' + d
        net = ProxylessNASNets.build_from_config(copy.deepcopy(net_config))  # build_from_config pops keys
        net.load_state_dict(converted.state_dict())  # strict: every key of the scratch net is inherited
        net = net.to(device).eval()
        with torch.no_grad():
            correct = sum((net(x).argmax(1) == y).sum().item() for x, y in zip(ev.valid_x, ev.valid_y))
        acc = 100.0 * correct / ev.n_valid
        assert abs(acc - sup_acc) < 0.05, 'standalone %.2f vs supernet path %.2f: %s' % (acc, sup_acc, d)
        out_dir = os.path.join(args.out, dir_name(d))
        os.makedirs(out_dir, exist_ok=True)
        torch.save({'state_dict': net.cpu().state_dict()}, os.path.join(out_dir, 'init'))
        shutil.copyfile(os.path.join(root, d, 'net.config'), os.path.join(out_dir, 'net.config'))  # identical file
        info = {'source_dir': d, 'arch': list(arch), 'supernet_path': args.supernet_path, 'checkpoint': ckpt_path,
                'checkpoint_sha256': sha_before, 'supernet_acc': sup_acc, 'standalone_valid_acc': acc}
        json.dump(info, open(os.path.join(out_dir, 'inherited.json'), 'w'), indent=1)
        summary.append(info)
        print('%-28s supernet path %.2f | standalone %.2f -> %s' % (d, sup_acc, acc, out_dir))
    assert sha256(ckpt_path) == sha_before, 'checkpoint changed'
    print('checkpoint unchanged (sha %s)' % sha_before[:12])
