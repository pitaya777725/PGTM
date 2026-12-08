#!/usr/bin/env python3
"""
Generate ECSD framework flowchart — clean & compact version.
Usage: python generate_ecsd_figure.py
Output: ecsd_framework.png, ecsd_framework.pdf
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ── Color palette ──────────────────────────────────────────────
C = dict(
    main    = '#2980B9',
    ecopsd  = '#C0392B',
    grpo    = '#27AE60',
    skip    = '#95A5A6',
    summary = '#E67E22',
    trsft   = '#8E44AD',
    dark    = '#2C3E50',
    white   = '#FFFFFF',
)


def box(ax, cx, cy, w, h, text, fc, tc='white', fs=10, lw=1.5, zorder=3):
    r = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle="round,pad=0.1",
                       fc=fc, ec=C['dark'], lw=lw, zorder=zorder)
    ax.add_patch(r)
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
            color=tc, fontweight='bold', zorder=zorder + 1, linespacing=1.25)


def arr(ax, x1, y1, x2, y2, color=None, lw=1.5, ls='-'):
    if color is None:
        color = C['dark']
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                linestyle=ls), zorder=2)


def bg(ax, x, y, w, h, color, alpha=0.08, label=None, fs=9):
    r = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2",
                       fc=color, ec=color, alpha=alpha, lw=1.5,
                       linestyle='--', zorder=0)
    ax.add_patch(r)
    if label:
        ax.text(x + 0.25, y + h - 0.1, label, fontsize=fs,
                color=color, fontweight='bold', fontstyle='italic',
                alpha=0.85, va='top', zorder=1)


def create_figure():
    fig, ax = plt.subplots(figsize=(14, 11))
    ax.set_xlim(-0.5, 14.5)
    ax.set_ylim(-0.5, 11.5)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    # ── Title ───────────────────────────────────────────────
    ax.text(7, 11.2, 'ECSD: Error-Conditioned Self-Distillation',
            ha='center', fontsize=16, fontweight='bold', color=C['dark'])

    # ── Row 1: Student → Rollout → Pass Rate ───────────────
    box(ax, 2, 10.2, 2.6, 0.6, 'Student Model', C['main'], fs=10)
    arr(ax, 3.3, 10.2, 4.7, 10.2)
    box(ax, 6.2, 10.2, 2.6, 0.6, 'k Rollouts', C['main'], fs=10)
    arr(ax, 7.5, 10.2, 8.9, 10.2)
    box(ax, 10.8, 10.2, 3, 0.6, 'Pass Rate\nEstimation', C['main'], fs=9)

    # ── Three-way split ────────────────────────────────────
    arr(ax, 9.3, 10.0, 3, 8.85, C['ecopsd'], lw=2)
    arr(ax, 10.8, 9.88, 7.5, 8.85, C['grpo'], lw=2)
    arr(ax, 12.3, 10.0, 12.5, 8.85, C['skip'], lw=2)

    box(ax, 3, 8.5, 2.4, 0.6, 'pass@k = 0', C['ecopsd'], fs=10)
    box(ax, 7.5, 8.5, 2.8, 0.6, '0<pass@k<1', C['grpo'], fs=10)
    box(ax, 12.5, 8.5, 2.4, 0.6, 'pass@k = 1', C['skip'], fs=10)

    # ═══════════════════════════════════════════════════════
    #  LEFT: EC-OPSD
    # ═══════════════════════════════════════════════════════
    bg(ax, 0.2, 2.6, 5.8, 5.7, C['ecopsd'], alpha=0.05,
       label='EC-OPSD (Core)', fs=9)

    arr(ax, 3, 8.18, 3, 7.65)

    box(ax, 3, 7.3, 3, 0.6, 'Error Trajectory\nSelection', C['ecopsd'], fs=9)
    arr(ax, 3, 6.98, 3, 6.45)

    box(ax, 3, 6.1, 3, 0.6, 'Experience Summary\nGeneration', C['summary'], fs=9)
    arr(ax, 3, 5.78, 3, 5.25)

    box(ax, 3, 4.9, 3, 0.6, 'Teacher  +  Student\n' + r'$p_T(\cdot|x,s)$  vs  $p_S(\cdot|x)$',
        C['ecopsd'], fs=8)
    arr(ax, 3, 4.58, 3, 4.05)

    box(ax, 3, 3.7, 3, 0.6,
        r'$\mathcal{L}_{\mathrm{EC\text{-}OPSD}}$: JSD',
        C['ecopsd'], fs=10)

    # ═══════════════════════════════════════════════════════
    #  CENTER: GRPO
    # ═══════════════════════════════════════════════════════
    bg(ax, 5.5, 4.4, 4.2, 3.9, C['grpo'], alpha=0.05,
       label='GRPO', fs=9)

    arr(ax, 7.5, 8.18, 7.5, 7.65)

    box(ax, 7.5, 7.3, 2.8, 0.6, 'Advantage\nEstimation', C['grpo'], fs=9)
    arr(ax, 7.5, 6.98, 7.5, 6.45)

    box(ax, 7.5, 6.1, 2.8, 0.6, 'Reward Contrast\n(pos vs neg)', C['grpo'], fs=9)
    arr(ax, 7.5, 5.78, 7.5, 5.25)

    box(ax, 7.5, 4.9, 2.8, 0.6,
        r'$\mathcal{L}_{\mathrm{GRPO}}$: PPO-Clip',
        C['grpo'], fs=10)

    # ═══════════════════════════════════════════════════════
    #  RIGHT: Skip
    # ═══════════════════════════════════════════════════════
    arr(ax, 12.5, 8.18, 12.5, 7.65)
    box(ax, 12.5, 7.3, 2.4, 0.6, 'Skip', C['skip'], fs=10)

    # ═══════════════════════════════════════════════════════
    #  Bottom: Convergence → Update → Loop
    # ═══════════════════════════════════════════════════════
    arr(ax, 3, 3.38, 5.5, 2.15, C['ecopsd'], lw=2)
    arr(ax, 7.5, 4.58, 7, 2.15, C['grpo'], lw=2)

    box(ax, 7, 1.8, 3.8, 0.6, 'Update Student Model', C['dark'], fs=10)

    arr(ax, 7, 1.48, 7, 0.85)
    box(ax, 7, 0.5, 3.8, 0.6, 'Re-estimate Pass Rates', C['main'], fs=9)

    # loop-back arrow
    ax.annotate('',
                xy=(13.5, 10.2), xytext=(13.5, 0.5),
                arrowprops=dict(arrowstyle='->', color=C['main'], lw=1.8,
                                linestyle='dashed',
                                connectionstyle='arc3,rad=-0.15'),
                zorder=1)
    ax.text(14.1, 5.5, 'Adaptive\nCurriculum',
            ha='center', va='center', fontsize=8,
            color=C['main'], fontweight='bold', fontstyle='italic',
            rotation=-90, zorder=1)

    # ── Save ───────────────────────────────────────────────
    plt.tight_layout(pad=0.5)
    for fmt in ('png', 'pdf'):
        fig.savefig(f'ecsd_framework.{fmt}', dpi=300,
                    bbox_inches='tight', facecolor='white')
    print("Saved: ecsd_framework.png / ecsd_framework.pdf")
    plt.close(fig)


if __name__ == '__main__':
    create_figure()
