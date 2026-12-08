# Poster draft: the supernet (ProxylessNAS search space for CIFAR, Zero omitted) and FairNAS strict fairness.
# 21 searchable layers in series (6 stages); each layer holds 6 MBConv candidates; 6 colored paths show one
# strict-fairness step (each candidate of each layer is used by exactly one path).
# Usage (from search/): uv run --with matplotlib --with matplotlib-fontja python plot_supernet_diagram.py
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = os.path.abspath('../Exp10/figures')
STAGES = [(24, 4, '32×32'), (40, 4, '16×16'), (80, 4, '8×8'), (96, 4, '8×8'), (192, 4, '4×4'), (320, 1, '4×4')]
CANDS = ['3×3 MBConv3', '3×3 MBConv6', '5×5 MBConv3', '5×5 MBConv6', '7×7 MBConv3', '7×7 MBConv6']
PATH_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']  # categorical slots 1-6
TEXT, TEXT2, EDGE, CELL, FIXED = '#191919', '#666666', '#8c8c8c', '#f2f2f2', '#e3ecf7'
N = len(CANDS)
CH, H = 0.30, 0.30 * 6  # cell height, layer box height
LW, GAP_IN, GAP_ST, BW = 0.5, 0.32, 0.75, 1.75  # layer width, gaps inside / between stages, fixed-box width

plt.rcParams.update({'font.size': 11, 'text.color': TEXT, 'svg.fonttype': 'none'})
fig, ax = plt.subplots(figsize=(19, 7.6))
ax.set_aspect('equal')
ax.axis('off')


def fixed_box(x, label, w=BW, fc=FIXED):
    ax.add_patch(FancyBboxPatch((x, 0), w, H, boxstyle='round,pad=0,rounding_size=0.08', fc=fc, ec=EDGE, lw=1))
    ax.text(x + w / 2, H / 2, label, ha='center', va='center', fontsize=10, linespacing=1.35)
    return x + w


def arrow(x0, x1, y=H / 2):
    ax.annotate('', xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle='-|>', color=TEXT2, lw=1.2,
                                                                 shrinkA=0, shrinkB=0))


# fixed front part
x = 0
x = fixed_box(x, '入力\n32×32×3', fc='white')
arrow(x, x + 0.45); x += 0.45
x = fixed_box(x, 'stem\n3×3 conv\n32ch')
arrow(x, x + 0.45); x += 0.45
x = fixed_box(x, 'MBConv1\n3×3, 16ch\n（固定）')
front_end = x

# searchable layers
rng = np.random.default_rng(3)
layers = []  # (x_left, perm) ; perm[p] = cell index used by path p
x += GAP_ST
for si, (ch, n, res) in enumerate(STAGES):
    x0 = x
    for li in range(n):
        layers.append((x, rng.permutation(N)))
        ax.add_patch(Rectangle((x, 0), LW, H, fc='white', ec=EDGE, lw=1, zorder=1))
        for c in range(N):
            ax.add_patch(Rectangle((x + 0.05, c * CH + 0.04), LW - 0.1, CH - 0.08, fc=CELL, ec='#c8c8c8', lw=0.6,
                                   zorder=2))
        x += LW + (GAP_IN if li < n - 1 else 0)
    # stage label with a bracket
    ax.plot([x0, x0, x, x], [H + 0.12, H + 0.2, H + 0.2, H + 0.12], color=TEXT2, lw=1)
    ax.text((x0 + x) / 2, H + 0.32, '段%d\n%dch・%s' % (si + 1, ch, res), ha='center', va='bottom', fontsize=11,
            linespacing=1.35)
    if si < len(STAGES) - 1:
        x += GAP_ST
layers_end = x
x += GAP_ST
head_start = x
x = fixed_box(x, '1×1 conv\n1280ch')
arrow(x, x + 0.45); x += 0.45
x = fixed_box(x, 'global\naverage\npooling')
arrow(x, x + 0.45); x += 0.45
x = fixed_box(x, '全結合\n100 クラス')
right = x

# the 6 paths of one strict-fairness step
yc = lambda c: c * CH + CH / 2
for p in range(N):
    xs, ys = [front_end], [H / 2]
    for xl, perm in layers:
        xs += [xl + 0.05, xl + LW - 0.05]
        ys += [yc(perm[p])] * 2
    xs.append(head_start); ys.append(H / 2)
    ax.plot(xs, ys, color=PATH_COLORS[p], lw=1.7, zorder=3, solid_capstyle='round', solid_joinstyle='round')

# zoom: one layer expanded (first layer of stage 2)
zl = layers[4][0]
ix, iy, iw, ih = 3.2, -5.0, 5.2, 3.9
ax.plot([zl, ix], [0, iy + ih], color=EDGE, lw=0.9, ls='--')
ax.plot([zl + LW, ix + iw], [0, iy + ih], color=EDGE, lw=0.9, ls='--')
ax.add_patch(Rectangle((ix, iy), iw, ih, fc='white', ec=EDGE, lw=1.2))
ch_ = (ih - 0.5) / N
for c in range(N):
    yy = iy + 0.25 + c * ch_
    ax.add_patch(FancyBboxPatch((ix + 0.9, yy + 0.07), iw - 1.8, ch_ - 0.14, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=CELL, ec='#c8c8c8', lw=0.8))
    ax.text(ix + iw / 2, yy + ch_ / 2, CANDS[c], ha='center', va='center', fontsize=10.5)
    ax.plot([ix + 0.2, ix + 0.9], [iy + ih / 2, yy + ch_ / 2], color=TEXT2, lw=0.8)
    ax.plot([ix + iw - 0.9, ix + iw - 0.2], [yy + ch_ / 2, iy + ih / 2], color=TEXT2, lw=0.8)
ax.text(ix + iw / 2, iy - 0.25, '1 つの層：6 つの候補から 1 つを使う', ha='center', va='top', fontsize=11.5)

# explanation and path legend
tx = ix + iw + 1.6
ax.text(tx, iy + ih, 'FairNAS（strict fairness）の 1 ステップ', ha='left', va='top', fontsize=14)
steps = ['1.  各層で 6 つの候補をランダムな順に並べる',
         '2.  各層の k 番目の候補をつないだものを経路 k とし、6 本の経路を作る',
         '3.  6 本を順に学習して勾配をため、最後に 1 回だけ重みを更新する',
         '→  1 ステップで、どの層のどの候補もちょうど 1 回ずつ学習される']
for i, s in enumerate(steps):
    ax.text(tx, iy + ih - 0.75 - i * 0.55, s, ha='left', va='top', fontsize=12)
ly = iy + ih - 3.15
for p in range(N):
    lx = tx + p * 2.35
    ax.plot([lx, lx + 0.6], [ly, ly], color=PATH_COLORS[p], lw=2.5, solid_capstyle='round')
    ax.text(lx + 0.75, ly, '経路 %d' % (p + 1), ha='left', va='center', fontsize=11)
ax.text(tx, iy + 0.05, '※ 実験では層の省略（Zero）も候補に含めた（段の 2 層目以降は 7 候補、1 ステップ 7 経路）。図では省略',
        ha='left', va='bottom', fontsize=10, color=TEXT2)

ax.set_xlim(-0.2, right + 0.2)
ax.set_ylim(iy - 0.8, H + 1.1)
os.makedirs(OUT, exist_ok=True)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(os.path.join(OUT, 'supernet_diagram.' + ext), dpi=300, bbox_inches='tight', facecolor='white')
print('Saved to', os.path.join(OUT, 'supernet_diagram.{png,pdf,svg}'))
