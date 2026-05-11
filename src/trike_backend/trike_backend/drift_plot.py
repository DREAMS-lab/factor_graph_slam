"""Offline drift plotter.

Reads `drift.jsonl` from a run directory and writes `drift_report.pdf` next
to it. Plots: XY overlay with rubber-bands, drift vs time, drift CDF, drift
vs distance travelled, ATE summary (post 2D Umeyama alignment).

Usage:
    python -m trike_backend.drift_plot path/to/run_YYYYMMDD_HHMMSS
    python -m trike_backend.drift_plot path/to/drift.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Tuple

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def _load(path: str):
    if os.path.isdir(path):
        jsonl = os.path.join(path, 'drift.jsonl')
    else:
        jsonl = path
    if not os.path.isfile(jsonl):
        raise SystemExit(f'no drift.jsonl at {jsonl}')

    rows = []
    with open(jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f'{jsonl} is empty')

    # The node may log the same (slam, gps) pair multiple times because the
    # SLAM Path is republished cumulatively. Deduplicate on stamp.
    seen = {}
    for r in rows:
        seen[float(r['stamp'])] = r
    rows = [seen[t] for t in sorted(seen)]

    t = np.array([r['stamp'] for r in rows])
    slam = np.array([r['slam'] for r in rows])
    gps = np.array([r['gps'] for r in rows])
    e2 = np.array([r['err_2d'] for r in rows])
    ez = np.array([r['err_z'] for r in rows])
    e3 = np.array([r['err_3d'] for r in rows])
    return jsonl, t, slam, gps, e2, ez, e3


def _umeyama_2d(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Best 2D rigid (R,t) mapping src to dst, equal weights, no scale."""
    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    s = src - src_c
    d = dst - dst_c
    H = s.T @ d
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = dst_c - R @ src_c
    return R, t


def _ate(slam: np.ndarray, gps: np.ndarray):
    R, t = _umeyama_2d(slam[:, :2], gps[:, :2])
    aligned = (R @ slam[:, :2].T).T + t
    diff = aligned - gps[:, :2]
    err = np.linalg.norm(diff, axis=1)
    return {
        'mean': float(err.mean()),
        'median': float(np.median(err)),
        'p95': float(np.percentile(err, 95)),
        'max': float(err.max()),
        'n': int(err.size),
    }, aligned


def _distance(xy: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def make_report(run_path: str) -> str:
    jsonl, t, slam, gps, e2, ez, e3 = _load(run_path)
    out_dir = os.path.dirname(os.path.abspath(jsonl))
    out_pdf = os.path.join(out_dir, 'drift_report.pdf')

    t0 = t.min()
    t_rel = t - t0
    stats, aligned_xy = _ate(slam, gps)
    dist = _distance(slam[:, :2])

    with PdfPages(out_pdf) as pdf:
        # Page 1: XY overlay
        fig, ax = plt.subplots(figsize=(8.5, 8.0))
        for i in range(0, len(slam), max(1, len(slam) // 200)):
            ax.plot([slam[i, 0], gps[i, 0]], [slam[i, 1], gps[i, 1]],
                    color='0.7', linewidth=0.4)
        ax.plot(slam[:, 0], slam[:, 1], color='tab:green', linewidth=1.4, label='SLAM')
        ax.plot(gps[:, 0], gps[:, 1], color='tab:red', linewidth=1.0, label='GPS')
        ax.plot(aligned_xy[:, 0], aligned_xy[:, 1], color='tab:blue',
                linewidth=0.8, linestyle='--', label='SLAM aligned to GPS')
        ax.set_aspect('equal', 'datalim')
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_title('SLAM vs GPS — XY overlay')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        pdf.savefig(fig); plt.close(fig)

        # Page 2: drift vs time
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        ax.plot(t_rel, e2, label='2D', color='tab:blue')
        ax.plot(t_rel, np.abs(ez), label='|Z|', color='tab:orange')
        ax.plot(t_rel, e3, label='3D', color='tab:red')
        ax.set_xlabel('time [s] since first match')
        ax.set_ylabel('drift [m]')
        ax.set_title('Drift over time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        pdf.savefig(fig); plt.close(fig)

        # Page 3: drift CDF
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        for label, vec, c in [('2D', e2, 'tab:blue'), ('3D', e3, 'tab:red')]:
            s = np.sort(vec)
            y = np.linspace(0.0, 1.0, len(s), endpoint=True)
            ax.plot(s, y, color=c, label=label)
        ax.set_xlabel('drift [m]')
        ax.set_ylabel('CDF')
        ax.set_title('Drift CDF')
        ax.set_xlim(left=0.0)
        ax.legend()
        ax.grid(True, alpha=0.3)
        pdf.savefig(fig); plt.close(fig)

        # Page 4: drift vs distance travelled
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        ax.plot(dist, e2, label='2D', color='tab:blue')
        ax.plot(dist, e3, label='3D', color='tab:red')
        ax.set_xlabel('distance travelled [m]')
        ax.set_ylabel('drift [m]')
        ax.set_title('Drift vs travelled distance')
        ax.legend()
        ax.grid(True, alpha=0.3)
        pdf.savefig(fig); plt.close(fig)

        # Page 5: ATE summary as a table
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.axis('off')
        rows = [
            ['samples', f"{stats['n']}"],
            ['ATE mean   [m]', f"{stats['mean']:.3f}"],
            ['ATE median [m]', f"{stats['median']:.3f}"],
            ['ATE p95    [m]', f"{stats['p95']:.3f}"],
            ['ATE max    [m]', f"{stats['max']:.3f}"],
            ['raw 3D mean [m]', f"{float(e3.mean()):.3f}"],
            ['raw 3D max  [m]', f"{float(e3.max()):.3f}"],
            ['travelled   [m]', f"{float(dist[-1]):.1f}"],
        ]
        tbl = ax.table(cellText=rows, colWidths=[0.4, 0.3], loc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(11)
        tbl.scale(1.0, 1.6)
        ax.set_title('Summary (ATE = post 2D rigid alignment)')
        pdf.savefig(fig); plt.close(fig)

    return out_pdf


def main(argv: List[str] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('run', help='run_* directory or drift.jsonl file')
    args = ap.parse_args(argv if argv is not None else sys.argv[1:])
    out = make_report(args.run)
    print(out)


if __name__ == '__main__':
    main()
