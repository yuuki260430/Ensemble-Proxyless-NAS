# Poster figures: effect of the CKA orthogonality constraint, by the number of differing layers (Hamming distance).
# Pairs: the 136 pairs of the 17 archs >= 76M (same pairs and order as finetune_analysis.py).
#  ortho_cka_by_hamming     : supernet path CKA, Exp8 (no constraint) vs Exp9 (ortho constraint)
#  ortho_ndis_by_hamming    : normalized test disagreement after fine-tuning (100 epochs) from Exp8 / Exp9 weights
# Hamming values are binned (low values have few pairs); lines = bin means with +-1 SE, dots = individual pairs.
# Reads only: Exp7/zero_all_analysis.json, Exp{8,9}/cka_eval/cka_eval_zero.json, Exp10/finetune_analysis.json.
# Usage (from search/): uv run --with matplotlib --with matplotlib-fontja python plot_ortho_by_hamming.py
import itertools
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401
import numpy as np

ROOT = os.path.abspath('..')
OUT = os.path.join(ROOT, 'Exp10/figures')
BINS = [(1, 1), (6, 9), (10, 11), (12, 13), (14, 15), (16, 17), (18, 20)]

res = json.load(open(os.path.join(ROOT, 'Exp7/zero_all_analysis.json')))
sel = [i for i, f in enumerate(res['flops_M']) if f >= 76]
archs = [tuple(res['archs'][i]) for i in sel]
pairs = list(itertools.combinations(range(len(sel)), 2))
ham = np.array([sum(x != y for x, y in zip(archs[i], archs[j])) for i, j in pairs])


def supernet_cka(exp):
    r = json.load(open(os.path.join(ROOT, exp, 'cka_eval/cka_eval_zero.json')))
    pos = {tuple(p): k for k, p in enumerate(r['common']['pairs'])}
    return np.array([r['common']['pair_cka']['A'][pos[(sel[i], sel[j])]] for i, j in pairs])


fa = json.load(open(os.path.join(ROOT, 'Exp10/finetune_analysis.json')))
assert fa['arch_dirs'] == [res['dirs'][i] for i in sel]
cka = {'none': supernet_cka('Exp8'), 'ortho': supernet_cka('Exp9')}
ndis = {'none': np.array(fa['ft8']['stats']['test']['pair_ndis']),
        'ortho': np.array(fa['ft9']['stats']['test']['pair_ndis'])}
assert all(len(v) == len(pairs) for v in list(cka.values()) + list(ndis.values()))
assert np.isin(ham, [h for lo, hi in BINS for h in range(lo, hi + 1)]).all()

bin_of = np.array([next(b for b, (lo, hi) in enumerate(BINS) if lo <= h <= hi) for h in ham])
nbin = np.bincount(bin_of, minlength=len(BINS))
labels = ['%d' % lo if lo == hi else '%d–%d' % (lo, hi) for lo, hi in BINS]

TEXT, TEXT2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
STYLE = {'none': dict(color='#257de0', marker='o', ls='-', label='制約なし'),
         'ortho': dict(color='#f47230', marker='s', ls='--', label='直交制約あり')}
plt.rcParams.update({'font.size': 14, 'axes.edgecolor': AXIS, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'text.color': TEXT, 'axes.linewidth': 0.8})
rng = np.random.default_rng(0)
jit = rng.uniform(-0.12, 0.12, len(pairs))


def plot(values, ylabel, title, fname, ylim):
    fig, ax = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
    x = np.arange(len(BINS))
    print(fname)
    for k, off in (('none', -0.06), ('ortho', 0.06)):
        v, st = values[k], STYLE[k]
        ax.scatter(bin_of + jit + off, v, s=14, color=st['color'], alpha=0.22, linewidths=0, zorder=2)
        m = np.array([v[bin_of == b].mean() for b in range(len(BINS))])
        se = np.array([v[bin_of == b].std(ddof=1) / np.sqrt(nbin[b]) if nbin[b] > 1 else 0 for b in range(len(BINS))])
        ax.errorbar(x, m, yerr=se, color=st['color'], marker=st['marker'], ls=st['ls'], lw=2.2, ms=8,
                    capsize=3, mec='white', mew=1.0, label=st['label'], zorder=3)
        print('  %-6s' % k, ' '.join('%.3f' % t for t in m))
    ax.set_xticks(x, ['%s\n(%d 組)' % (l, n) for l, n in zip(labels, nbin)], fontsize=11.5)
    ax.set_xlabel('違う層の数（21 層中）')
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=15, pad=10)
    ax.grid(True, axis='y', color=GRID, lw=0.8, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc='lower left' if 'cka' in fname else 'lower right', fontsize=13)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(os.path.join(OUT, fname + '.' + ext), dpi=300, facecolor='white')
    plt.close(fig)


os.makedirs(OUT, exist_ok=True)
plot(cka, '経路間 CKA（1 に近いほど表現が似ている）', '学習前：supernet 上の経路どうしの似かた',
     'ortho_cka_by_hamming', (-0.03, 1.05))
plot(ndis, '予測の食い違い（正規化、test）', 'ファインチューニング後：モデルどうしの食い違い',
     'ortho_ndis_by_hamming', (0.30, 0.48))
print('Saved to', OUT)
