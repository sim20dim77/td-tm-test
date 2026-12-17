"""Рисование сцены на осях matplotlib. Общий код для настольной и веб-версии."""
import math

import matplotlib
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, Polygon as MplPolygon, Rectangle

from scene import LINE_SOURCES, region_outline, source_segment


def draw_scene(ax, scene, selected=None, poly_pts=(), poly_cursor=None, view=None):
    """Очищает оси и рисует сцену. view — ((x0, x1), (y0, y1)) или None (вся сцена).

    Возвращает область видимости, которая установлена на осях.
    """
    ax.clear()
    W, H = scene.width, scene.height
    regions = scene.regions
    eps_max = max([scene.eps_bg] + [o.params['n'] ** 2 for o in regions] + [1.5])
    norm = Normalize(1.0, eps_max)
    cmap = matplotlib.colormaps['Blues']

    ax.add_patch(Rectangle((0, 0), W, H, facecolor=cmap(0.05 + 0.6 * norm(scene.eps_bg)),
                           edgecolor='k', lw=1.2, zorder=0))
    for obj in regions:
        sel = obj is selected
        out = region_outline(obj)
        ax.add_patch(MplPolygon(out, closed=True, zorder=1,
                                facecolor=cmap(0.2 + 0.7 * norm(obj.params['n'] ** 2)),
                                alpha=0.8, edgecolor='#00c000' if sel else '#123',
                                lw=2.5 if sel else 1.0))
        x, y = obj.position()
        ax.text(x, y, f'{obj.params["n"]:g}+{obj.params["kappa"]:g}i', ha='center', va='center',
                fontsize=8, color='k', zorder=2)

    p = scene.pml_um
    if p > 0:
        kw = dict(facecolor=(0.5, 0.5, 0.5, 0.18), edgecolor='none', hatch='///', zorder=3)
        for r in [(0, 0, W, p), (0, H - p, W, p), (0, p, p, H - 2 * p),
                  (W - p, p, p, H - 2 * p)]:
            ax.add_patch(Rectangle(r[:2], r[2], r[3], **kw))
        ax.add_patch(Rectangle((p, p), W - 2 * p, H - 2 * p, fill=False, ls='--',
                               edgecolor='gray', lw=0.8, zorder=3))
        ax.text(p / 2, H - p / 2, 'PML', fontsize=7, color='#555', ha='left', va='center',
                zorder=3)

    span = max(W, H)
    for i, obj in enumerate(scene.objects):
        if obj.is_source:
            draw_source(ax, obj, selected is obj, i + 1, span)

    if poly_pts:
        pts = list(poly_pts) + ([poly_cursor] if poly_cursor else [])
        arr = np.array(pts)
        ax.plot(arr[:, 0], arr[:, 1], '--o', color='#e07000', ms=4, lw=1.5, zorder=6)

    ax.set_aspect('equal')
    if view is None:
        m = 0.02 * span
        view = ((-m, W + m), (-m, H + m))
    ax.set_xlim(*view[0])
    ax.set_ylim(*view[1])
    nx, ny = scene.grid_shape()
    ax.set_title(f'Сцена {W:g} × {H:g} мкм   (сетка {nx} × {ny})', fontsize=10)
    ax.set_xlabel('x, мкм')
    ax.set_ylabel('y, мкм')
    return view


def draw_source(ax, obj, sel, num, span):
    col = '#00c000' if sel else ('#ff8c00' if obj.type == 'white' else '#d62728')
    x, y = obj.position()
    p = obj.params
    z = 5
    if obj.type in LINE_SOURCES:
        (x1, y1), (x2, y2) = source_segment(obj)
        ax.plot([x1, x2], [y1, y2], color=col, lw=4 if obj.type == 'beam' else 2.5,
                solid_capstyle='butt', zorder=z)
        a = math.radians(p['angle'])
        L = 0.08 * span
        ax.annotate('', xy=(x + L * math.cos(a), y + L * math.sin(a)), xytext=(x, y),
                    arrowprops=dict(arrowstyle='-|>', color=col, lw=2), zorder=z)
        if obj.type == 'beam' and p['focus'] > 0:
            fx, fy = x + p['focus'] * math.cos(a), y + p['focus'] * math.sin(a)
            ax.plot([fx], [fy], 'x', color=col, ms=9, mew=2, zorder=z)
            ax.plot([x1, fx, x2], [y1, fy, y2], ':', color=col, lw=1, zorder=z)
    elif obj.type == 'point':
        if p['radius'] > 0:
            ax.add_patch(Circle((x, y), p['radius'], fill=False, ls='--', edgecolor=col,
                                lw=1.5, zorder=z))
    elif obj.type == 'dipole':
        a = math.radians(p['angle'])
        L = max(p['length'], 0.05 * span) / 2
        ax.annotate('', xy=(x + L * math.cos(a), y + L * math.sin(a)),
                    xytext=(x - L * math.cos(a), y - L * math.sin(a)),
                    arrowprops=dict(arrowstyle='-|>', color=col, lw=2.5), zorder=z)
    ax.plot([x], [y], marker='*' if obj.type == 'point' else 'o', color=col,
            ms=12 if obj.type == 'point' else 6, mec='k', mew=0.6, zorder=z + 1)
    ax.text(x, y, f'  {num}', color=col, fontsize=8, fontweight='bold', va='bottom',
            zorder=z + 1)
