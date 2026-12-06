"""Build compact maps and minimum-curvature racing lines for the known public circuits.

Run offline with the practice simulator installed:
    python -m participants.build_track_maps --output participants/maps/known_tracks.npz
"""

import argparse
from pathlib import Path

import numpy as np

DS_M = 0.25
TRACKS = ("Spielberg", "Silverstone", "Spa", "Zandvoort")


def resample(xs, ys, w_right, w_left, ds=DS_M):
    pts = np.stack([xs, ys], 1)
    seg = np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = cum[-1]
    n = int(round(length / ds))
    s = np.arange(n) * length / n
    closed = lambda a: np.concatenate([a, a[:1]])
    out = [np.interp(s, cum, closed(a)) for a in (xs, ys, w_right, w_left)]
    return s, length, *out


def headings(x, y):
    dx, dy = np.roll(x, -1) - np.roll(x, 1), np.roll(y, -1) - np.roll(y, 1)
    return np.arctan2(dy, dx)


def curvature(x, y, ds):
    psi = np.unwrap(headings(x, y))
    return (np.roll(psi, -1) - np.roll(psi, 1) + np.pi) % (2 * np.pi) - np.pi, psi


def min_curvature_offsets(x, y, nx, ny, lo, hi, step=4):
    """Bounded least squares on second differences of the offset path (coarse grid, then interpolated)."""
    from scipy.optimize import lsq_linear
    from scipy.sparse import diags

    idx = np.arange(0, len(x), step)
    cx, cy, ux, uy = x[idx], y[idx], nx[idx], ny[idx]
    m = len(idx)
    d2 = diags([1.0, -2.0, 1.0, 1.0, 1.0], [-1, 0, 1, m - 1, -(m - 1)], shape=(m, m)).tocsr()
    d2 = d2.copy()
    d2[0, m - 1] = 1.0
    d2[m - 1, 0] = 1.0
    A = __import__("scipy.sparse", fromlist=["vstack"]).vstack([d2 @ diags(ux), d2 @ diags(uy)]).tocsr()
    b = -np.concatenate([d2 @ cx, d2 @ cy])
    result = lsq_linear(A, b, bounds=(lo[idx], hi[idx]), lsmr_tol="auto", max_iter=5000)
    coarse = np.concatenate([result.x, result.x[:1]])
    grid = np.concatenate([idx, [len(x)]])
    return np.clip(np.interp(np.arange(len(x)), grid, coarse), lo, hi)


def build(track, margin):
    from simulation.grand_prix.time_trial import load_track_assets

    cw = load_track_assets(track).centerline_widths
    s, length, x, y, wr, wl = resample(*cw[:, :4].T)
    ds = length / len(s)
    psi = headings(x, y)
    nx, ny = -np.sin(psi), np.cos(psi)
    lo, hi = -(wr - margin), wl - margin
    offset = min_curvature_offsets(x, y, nx, ny, lo, hi)
    lx, ly = x + offset * nx, y + offset * ny
    kappa_line, _ = curvature(lx, ly, ds)
    seg = np.hypot(np.roll(lx, -1) - lx, np.roll(ly, -1) - ly)
    kappa_line = kappa_line / (seg + np.roll(seg, 1))
    return dict(length=length, heading=np.unwrap(psi), offset=offset, kappa=kappa_line, line_ds=seg,
                w_right=wr, w_left=wl)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "maps" / "known_tracks.npz")
    parser.add_argument("--margin", type=float, default=0.30, help="metres kept between line and edge")
    parser.add_argument("--tracks", nargs="+", default=list(TRACKS))
    args = parser.parse_args()
    arrays = {"tracks": np.array(args.tracks), "ds": np.float64(DS_M)}
    for track in args.tracks:
        m = build(track, args.margin)
        for key, value in m.items():
            arrays[f"{track}.{key}"] = np.asarray(value, np.float32 if np.ndim(value) else np.float64)
        print(track, round(m["length"], 1), "line length", round(float(m["line_ds"].sum()), 1),
              "max |offset|", round(float(np.abs(m["offset"]).max()), 2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    main()
