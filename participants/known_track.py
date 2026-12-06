"""Camera localisation on the known public circuits and a map racing-line follower.

The circuit and rough station come from matching the steering-odometry heading history (last 30 m)
against every stored centreline. Each step the camera road centreline (cv_planner) then refines the
station, lateral offset and heading in a small window around the odometry prediction. While the
circuit is identified, tracked and in `line_tracks`, the car follows that circuit's precomputed
minimum-curvature line and speed profile; otherwise the fallback driver steers.
"""

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np

from simulation.grand_prix.policy import Action

from .cv_planner import _centerline

MAPS = Path(__file__).with_name("maps") / "known_tracks.npz"
CAMERA = (102.7, 7.88, 0.216)
DT_S = 0.05
AHEAD_M = 6.0
FIT_DISTANCES = np.arange(1.0, 4.01, 0.25)
MAX_STEER = 0.4189
WHEELBASE_M = 0.39
SCORE_DECAY = 0.97


@dataclass(frozen=True)
class LineConfig:
    lateral_accel: float = 4.5
    braking: float = 4.0
    acceleration: float = 4.0
    max_speed: float = 8.0
    steer_gain: float = 1.0
    lookahead_s: float = 0.22
    lookahead_min: float = 0.8
    lookahead_max: float = 2.2
    brake_preview_s: float = 0.30
    station_margin_m: float = 3.0
    signature_m: float = 30.0
    signature_every: int = 5
    signature_min_turn: float = 0.8
    signature_ratio: float = 3.0
    signature_cost: float = 0.02
    signature_votes: int = 3
    signature_local_m: float = 20.0
    signature_global_lost: int = 40
    max_lost: int = 6
    max_heading_error: float = 0.9
    line_tracks: tuple = ("Spa",)


class TrackMap:
    def __init__(self, data, name: str, ds: float) -> None:
        get = lambda key: np.asarray(data[f"{name}.{key}"], np.float64)
        self.name = name
        self.ds = ds
        self.length = float(data[f"{name}.length"])
        self.heading = get("heading")
        self.offset = get("offset")
        self.kappa_line = get("kappa")
        self.line_ds = get("line_ds")
        self.n = len(self.heading)
        steps = int(round(AHEAD_M / ds))
        idx = (np.arange(self.n)[:, None] + np.arange(steps + 1)[None, :]) % self.n
        unwrap = np.concatenate([self.heading, self.heading[:steps + 1] + (self.heading[-1] - self.heading[0]
                                 + (self.heading[1] - self.heading[0]))])
        rel = unwrap[np.arange(self.n)[:, None] + np.arange(steps + 1)[None, :]] - self.heading[:, None]
        self.rel_heading = rel
        cos_sum = np.cumsum(np.cos(rel), axis=1) * ds
        sin_sum = np.cumsum(np.sin(rel), axis=1) * ds
        self.ahead_x = np.concatenate([np.zeros((self.n, 1)), cos_sum[:, :-1]], axis=1)
        self.ahead_y = np.concatenate([np.zeros((self.n, 1)), sin_sum[:, :-1]], axis=1)
        self.ahead_offset = self.offset[idx]
        turned = np.abs(rel) > 1.2
        self.usable = np.where(turned.any(axis=1), np.maximum(turned.argmax(axis=1), 2), steps + 1)
        k = (np.roll(self.heading, -1) - np.roll(self.heading, 1)) / (2 * ds)
        k[0] = k[1]
        k[-1] = k[-2]
        self.kappa_center = k
        self.speed = None

    def plan_speed(self, cfg: LineConfig) -> None:
        k = np.abs(self.kappa_line)
        k = np.convolve(np.r_[k[-6:], k, k[:6]], np.ones(13) / 13, "same")[6:-6]
        v = np.minimum(cfg.max_speed, np.sqrt(cfg.lateral_accel / np.maximum(k, 1e-4)))
        ds = self.line_ds
        for _ in range(2):
            for i in range(self.n):
                v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * cfg.acceleration * ds[i - 1]))
            for i in range(self.n - 1, -1, -1):
                v[i] = min(v[i], math.sqrt(v[(i + 1) % self.n] ** 2 + 2 * cfg.braking * ds[i]))
        self.speed = v

    def signature(self, back_m: np.ndarray, turn: np.ndarray, stride: int = 2):
        """Best station for an odometry heading history: turn[k] is the heading change since back_m[k] ago."""
        ends = np.arange(0, self.n, stride)
        lag = np.rint(back_m / self.ds).astype(int)
        laps = np.floor_divide(ends[:, None] - lag[None, :], self.n)
        lap_turn = self.heading[-1] - self.heading[0] + (self.heading[1] - self.heading[0])
        past = self.heading[(ends[:, None] - lag[None, :]) % self.n] + laps * lap_turn
        res = (self.heading[ends][:, None] - past) - turn[None, :]
        res -= res.mean(axis=1, keepdims=True)
        sse = np.einsum("ij,ij->i", res, res) / len(turn)
        best = int(np.argmin(sse))
        far = np.abs((ends - ends[best] + self.n // 2) % self.n - self.n // 2) * self.ds > 4.0
        runner = float(sse[far].min()) if far.any() else np.inf
        return float(ends[best] * self.ds), float(sse[best]), runner

    def index(self, s):
        return np.rint(np.asarray(s) / self.ds).astype(int) % self.n


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class TrackFilter:
    """Pose on one map: steering/speed odometry, corrected by the camera centreline and by heading matching."""

    WINDOW = np.arange(-6, 7) * 0.25
    GATE = 0.02
    MISS_COST = 0.03

    def __init__(self, track: TrackMap) -> None:
        self.map = track
        self.reset()

    def reset(self, s: float = 0.0) -> None:
        self.s, self.n = s, 0.0
        self.yaw = float(self.map.heading[self.map.index(s)])
        self.cost = 0.0
        self.total = 0.0
        self.lost = 0

    @property
    def e(self) -> float:
        return float(_wrap(self.yaw - self.map.heading[self.map.index(self.s)]))

    def step(self, distance: float, steer: float, d: np.ndarray | None, y: np.ndarray | None) -> None:
        m = self.map
        e = self.e
        j = int(m.index(self.s))
        self.s = (self.s + distance * math.cos(min(abs(e), 0.5)) / max(0.5, 1 - m.kappa_center[j] * self.n)) % m.length
        self.n += distance * math.sin(e)
        self.yaw += distance * math.tan(steer) / WHEELBASE_M
        widen = 1 + min(self.lost, 15) // 3
        offsets = self.WINDOW * widen
        cands = (self.s + offsets) % m.length
        js = m.index(cands)
        heading_err = _wrap(m.heading[js] + e - self.yaw)
        if d is not None and abs(m.rel_heading[js[len(js) // 2], int(d[-1] / m.ds)]) < 0.8:
            u = np.clip(np.rint(d / m.ds).astype(int), 0, m.ahead_y.shape[1] - 1)
            r = m.ahead_y[js[:, None], u[None, :]] - y[None, :]
            dm = d - d.mean()
            ec = (r - r.mean(axis=1, keepdims=True)) @ dm / float(dm @ dm)
            nc = r.mean(axis=1) - ec * d.mean()
            res = r - nc[:, None] - ec[:, None] * d[None, :]
            sse = np.einsum("ij,ij->i", res, res) / len(d)
            yaw_err = _wrap(m.heading[js] + ec - self.yaw)
            yaw_weight = 0.02 if self.lost <= 6 else 0.0
            cost = sse + yaw_weight * yaw_err ** 2 + 0.02 * (nc - self.n) ** 2 + 0.02 * ec ** 2 + 1e-3 * offsets ** 2
            best = int(np.argmin(cost))
            if cost[best] <= self.GATE:
                self.s = float(cands[best])
                self.n = float(0.7 * nc[best] + 0.3 * self.n)
                self.yaw = float(m.heading[js[best]] + 0.7 * ec[best] + 0.3 * _wrap(self.yaw - m.heading[js[best]]))
                self.cost = float(cost[best])
                self.total = SCORE_DECAY * self.total + self.cost
                self.lost = 0
                return
        if np.ptp(m.heading[js]) > 0.15:
            self.s = float(cands[int(np.argmin(heading_err ** 2 + 1e-3 * offsets ** 2))])
        self.lost += 1
        self.cost = self.MISS_COST
        self.total = SCORE_DECAY * self.total + self.MISS_COST

    def relocate(self, s: float) -> None:
        e = self.e
        self.s = s
        self.yaw = float(self.map.heading[self.map.index(s)]) + e
        self.lost = max(self.lost, 7)


class KnownTrackFollower:
    def __init__(self, cfg: LineConfig = LineConfig(), maps: Path = MAPS) -> None:
        self.cfg = cfg
        data = np.load(maps)
        ds = float(data["ds"])
        self.filters = []
        for name in data["tracks"]:
            track = TrackMap(data, str(name), ds)
            track.plan_speed(cfg)
            self.filters.append(TrackFilter(track))
        self.reset()

    def reset(self) -> None:
        for f in self.filters:
            f.reset()
        self.locked = None
        self.track = None
        self.travelled = 0.0
        self.last_speed = 0.0
        self.odo_yaw = 0.0
        self.history = [(0.0, 0.0)]
        self.ticks = 0
        self.votes = 0
        self.voted = None
        self.centre = (np.zeros(0), np.zeros(0))

    def observe(self, frame: np.ndarray, speed: float, steer: float) -> None:
        distance = 0.5 * (speed + self.last_speed) * DT_S
        self.last_speed = speed
        self.travelled += distance
        cx, cy = _centerline(frame, CAMERA)
        self.centre = (cx, cy)
        self.odo_yaw += distance * math.tan(steer) / WHEELBASE_M
        self.history.append((self.travelled, self.odo_yaw))
        if len(self.history) > 600:
            del self.history[:100]
        self.ticks += 1
        keep = (cx >= FIT_DISTANCES[0]) & (cx <= FIT_DISTANCES[-1])
        d, y = (cx[keep], cy[keep]) if keep.sum() >= 4 else (None, None)
        for f in self.filters:
            f.step(distance, steer, d, y)
        cfg = self.cfg
        if self.ticks % cfg.signature_every == 0 and self.travelled > cfg.signature_m:
            self._check_signature()
        f = self.track
        if f is not None and abs(f.e) > cfg.max_heading_error:
            self.track = f = None
        confident = (f is not None and f.map.name in cfg.line_tracks and f.lost <= cfg.max_lost
                     and abs(f.n) < 1.2)
        self.locked = f if confident else None

    def _turn_history(self):
        dist, yaw = np.array(self.history).T
        back = np.arange(0.0, self.cfg.signature_m, 0.5)
        past_yaw = np.interp(dist[-1] - back, dist, yaw)
        return back, yaw[-1] - past_yaw

    def _check_signature(self) -> None:
        back, turn = self._turn_history()
        if np.ptp(turn) < self.cfg.signature_min_turn:
            return
        fits = [f.map.signature(back, turn) for f in self.filters]
        cost = np.array([c for _, c, _ in fits])
        order = np.argsort(cost)
        best = order[0]
        s_best, c_best, runner = fits[best]
        unique = runner > self.cfg.signature_ratio * c_best and c_best < self.cfg.signature_cost
        others = cost[order[1]] if len(order) > 1 else np.inf
        clear = unique and others > self.cfg.signature_ratio * c_best
        candidate = self.filters[best]
        self.votes = self.votes + 1 if clear and candidate is self.voted else int(clear)
        self.voted = candidate if clear else None
        if self.track is None or (self.track is not candidate and self.votes >= 2):
            if self.votes >= self.cfg.signature_votes:
                self.track = candidate
                candidate.relocate(s_best)
            elif self.track is not None:
                self.track = None
            return
        f = self.track
        s_own, c_own, runner_own = f.map.signature(back, turn) if self.filters[best] is not f else fits[best]
        gap = abs((f.s - s_own + f.map.length / 2) % f.map.length - f.map.length / 2)
        drifting = f.lost > 0 and gap > 2.0 and (gap < self.cfg.signature_local_m or f.lost > self.cfg.signature_global_lost)
        if runner_own > self.cfg.signature_ratio * c_own and c_own < self.cfg.signature_cost and drifting:
            f.relocate(s_own)

    def action(self, speed: float) -> Action:
        """Steer along the camera centreline shifted to the map line offset; take speed from the map profile."""
        f, m, cfg = self.locked, self.locked.map, self.cfg
        ld = float(np.clip(cfg.lookahead_min + cfg.lookahead_s * speed, cfg.lookahead_min, cfg.lookahead_max))
        j = int(m.index(f.s))
        cx, cy = self.centre
        if len(cx) >= 2 and cx[-1] >= 1.0:
            fwd = min(ld, float(cx[-1]))
            u = min(int(round(fwd / m.ds)), m.ahead_offset.shape[1] - 1)
            lat = float(np.interp(fwd, cx, cy)) + m.ahead_offset[j, u]
        else:
            u = min(int(round(ld / m.ds)), m.ahead_x.shape[1] - 1)
            rel, off = m.rel_heading[j, u], m.ahead_offset[j, u]
            tx = m.ahead_x[j, u] - off * math.sin(rel)
            ty = m.ahead_y[j, u] + off * math.cos(rel) - f.n
            c, s = math.cos(f.e), math.sin(f.e)
            fwd, lat = c * tx + s * ty, -s * tx + c * ty
        curvature = 2 * lat / max(fwd * fwd + lat * lat, 1e-6)
        steer = float(np.clip(math.atan(cfg.steer_gain * WHEELBASE_M * curvature), -MAX_STEER, MAX_STEER))
        back = int(cfg.station_margin_m / m.ds)
        ahead = int((max(speed, 1.0) * cfg.brake_preview_s + cfg.station_margin_m) / m.ds) + 1
        target = float(m.speed[(j + np.arange(-back, ahead)) % m.n].min())
        return Action(steer, target)
