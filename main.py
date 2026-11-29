"""Vibration Trend Classification and Onset Estimation (make.fun entry).

Reads each <id>.in in MAKEFUN_INPUT_DIR (JSON {"timestamps": [...],
"values": [...]}), writes <id>.out {"label": ..., "onset_time": ...}
to MAKEFUN_OUTPUT_DIR. Python 3.13 standard library only, deterministic.

Method (v2): work in log space. Split off a low "floor" cluster of
inactive readings when the sorted log-values show a wide gap well below
the main level. Apply the brief's insufficient-data rules A/B on the
remaining active readings. Smooth the active log-series with a rolling
median (robust to glitches and heavy tails) and an upper-quantile track
for two-level (recurring operating mode) series. Compare shapes by
least squares via prefix sums over a grid of split points: flat, step,
hinge (flat then rising to the end), spike (flat, elevated plateau,
back to near flat). Confirm a change only with the brief's pre/post
support; a short unconfirmed tail departure falls under rule C.
"""

import json
import math
import os
from pathlib import Path

INPUT_DIR = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
OUTPUT_DIR = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    i = min(len(s) - 1, max(0, int(q * len(s))))
    return s[i]


def split_floor(ts, vs):
    """Floor = readings below a wide log-gap separating a low cluster
    from the main level."""
    n = len(vs)
    if n < 8:
        return ts, vs
    lv = sorted(math.log(v) for v in vs)
    best = None
    for i in range(n - 1):
        gap = lv[i + 1] - lv[i]
        if gap < 1.0:
            continue
        lower = lv[: i + 1]
        upper = lv[i + 1 :]
        if len(upper) < 4:
            continue
        if median(upper) - median(lower) < math.log(4.0):
            continue
        if best is None or gap > best[0]:
            best = (gap, lv[i])
    if best is None:
        return ts, vs
    cut = best[1]
    ats, avs = [], []
    for t, v in zip(ts, vs):
        if math.log(v) > cut:
            ats.append(t)
            avs.append(v)
    if len(ats) < 4:
        return ts, vs
    return ats, avs


def rolling(ts_lv, half=3, q=None):
    """Rolling median (q=None) or rolling quantile of the log series."""
    n = len(ts_lv)
    out = []
    for i in range(n):
        seg = ts_lv[max(0, i - half) : min(n, i + half + 1)]
        out.append(median(seg) if q is None else quantile(seg, q))
    return out


class Prefix:
    """Prefix sums for O(1) segment mean / linear-fit SSE."""

    def __init__(self, xs, ys):
        n = len(xs)
        self.xs = xs
        self.s1 = [0.0] * (n + 1)
        self.sx = [0.0] * (n + 1)
        self.sy = [0.0] * (n + 1)
        self.sxx = [0.0] * (n + 1)
        self.sxy = [0.0] * (n + 1)
        self.syy = [0.0] * (n + 1)
        for i in range(n):
            x, y = xs[i], ys[i]
            self.s1[i + 1] = self.s1[i] + 1.0
            self.sx[i + 1] = self.sx[i] + x
            self.sy[i + 1] = self.sy[i] + y
            self.sxx[i + 1] = self.sxx[i] + x * x
            self.sxy[i + 1] = self.sxy[i] + x * y
            self.syy[i + 1] = self.syy[i] + y * y

    def mean_sse(self, a, b):
        """SSE of the best constant on [a, b). Returns (mean, sse)."""
        cnt = self.s1[b] - self.s1[a]
        if cnt <= 0:
            return 0.0, 0.0
        sy = self.sy[b] - self.sy[a]
        syy = self.syy[b] - self.syy[a]
        mean = sy / cnt
        return mean, max(0.0, syy - sy * sy / cnt)

    def line_sse(self, a, b):
        """SSE of the best line on [a, b). Returns (slope, sse)."""
        cnt = self.s1[b] - self.s1[a]
        if cnt < 2:
            m, s = self.mean_sse(a, b)
            return 0.0, s
        sx = self.sx[b] - self.sx[a]
        sy = self.sy[b] - self.sy[a]
        sxx = self.sxx[b] - self.sxx[a]
        sxy = self.sxy[b] - self.sxy[a]
        syy = self.syy[b] - self.syy[a]
        den = cnt * sxx - sx * sx
        if den <= 1e-12:
            return 0.0, max(0.0, syy - sy * sy / cnt)
        slope = (cnt * sxy - sx * sy) / den
        sse = syy - sy * sy / cnt - slope * slope * den / cnt
        return slope, max(0.0, sse)


def fit_models(xs, ys):
    """Grid-search flat / step / hinge / spike on one smoothed track.

    Returns dict with best fits:
      flat: (sse, c)
      step: (sse, k, c1, c2) or None
      hinge: (sse, k, c, slope, rise) or None  (k = first post index)
      spike: (sse, k1, k2, c1, cm, c3) or None
    Indices refer to positions in xs/ys.
    """
    n = len(xs)
    pf = Prefix(xs, ys)
    c_all, sse_flat = pf.mean_sse(0, n)
    out = {"flat": (sse_flat, c_all), "step": None, "hinge": None, "spike": None}
    if n < 8:
        return out
    step_grid = max(1, n // 160)
    grid = list(range(3, n - 2, step_grid))
    best_step = None
    best_hinge = None
    for k in grid:
        _, s1 = pf.mean_sse(0, k)
        c2, s2 = pf.mean_sse(k, n)
        if best_step is None or s1 + s2 < best_step[0]:
            c1, _ = pf.mean_sse(0, k)
            best_step = (s1 + s2, k, c1, c2)
        slope, s_post = pf.line_sse(k, n)
        if slope > 0:
            c1, s_pre = pf.mean_sse(0, k)
            rise = slope * (xs[-1] - xs[k])
            if best_hinge is None or s_pre + s_post < best_hinge[0]:
                best_hinge = (s_pre + s_post, k, c1, slope, rise)
    out["step"] = best_step
    out["hinge"] = best_hinge
    # Pure line from the start as a hinge with k=0.
    slope0, sse_line = pf.line_sse(0, n)
    if slope0 > 0:
        rise0 = slope0 * (xs[-1] - xs[0])
        if best_hinge is None or sse_line < best_hinge[0]:
            out["hinge"] = (sse_line, 0, ys[0], slope0, rise0)
    # Spike: two splits on a coarser grid.
    g2 = list(range(3, n - 4, max(1, n // 60)))
    best_spike = None
    for a in range(len(g2)):
        k1 = g2[a]
        c1, s1 = pf.mean_sse(0, k1)
        for b in range(a + 1, len(g2)):
            k2 = g2[b]
            cm, sm = pf.mean_sse(k1, k2)
            if cm <= c1:
                continue
            c3, s3 = pf.mean_sse(k2, n)
            sse = s1 + sm + s3
            if best_spike is None or sse < best_spike[0]:
                best_spike = (sse, k1, k2, c1, cm, c3)
    out["spike"] = best_spike
    return out


def suppress_transients(fts, flv, fvs):
    """Restart transients: right after a long gap (or at the start),
    values jump high and decay back to the local baseline within a
    few readings, the first reading being the peak. Replace those
    readings in the fit copies with the baseline so they cannot pose
    as a spike or a step. A genuine step stays high and a genuine
    spike rises before it falls, so neither is touched."""
    n = len(fts)
    if n < 8:
        return flv, fvs
    clv = list(flv)
    cvs = list(fvs)
    starts = [0]
    for i in range(1, n):
        if fts[i] - fts[i - 1] >= 7.0:
            starts.append(i)
    for s in starts:
        if s >= n:
            continue
        # baseline from the readings just after a candidate run
        run_end = None
        base = None
        for run in range(2, 9):
            e = s + run
            if e + 3 > n:
                break
            cand_base = median(flv[e : e + 5])
            peak = flv[s]
            if peak - cand_base < math.log(1.45):
                break
            seg = flv[s:e]
            if max(seg) > seg[0] + 0.05:
                break  # rises after the first reading: not a transient
            if abs(seg[-1] - cand_base) < math.log(1.25) and all(
                seg[j + 1] <= seg[j] + 0.15 for j in range(len(seg) - 1)
            ):
                run_end = e
                base = cand_base
                break
        if run_end is not None and base is not None:
            for i in range(s, run_end):
                clv[i] = base
                cvs[i] = math.exp(base)
    return clv, cvs


def classify(ts, vs):
    ats, avs = split_floor(ts, vs)
    na = len(ats)
    if na < 15:
        return "insufficient_data", None
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None

    alv = [math.log(v) for v in avs]
    # Subsample very long series for fitting (keeps time cap); the
    # confirmation counts below still use the full active series.
    if na > 1500:
        stride = na // 1500 + 1
        fts = ats[::stride]
        flv = alv[::stride]
        fvs = avs[::stride]
    else:
        fts, flv, fvs = ats, alv, avs
    flv, fvs = suppress_transients(fts, flv, fvs)
    med_track = rolling(flv, half=3)
    hi_track = rolling(flv, half=4, q=0.8)

    # Noise scale per track: bin the track into ~7-reading bins and
    # use the successive differences of the bin medians. (Diffs of the
    # rolling track itself would only measure its smoothness, and raw
    # residuals would punish two-level series on the upper track.)
    def track_sigma(track):
        binned = [median(track[i : i + 7]) for i in range(0, len(track), 7)]
        if len(binned) < 3:
            return 0.1
        d = [abs(binned[i + 1] - binned[i]) for i in range(len(binned) - 1)]
        return max(1.4826 * median(d) / math.sqrt(2.0), 0.02)

    sigma = track_sigma(med_track)
    sigma_hi = track_sigma(hi_track)

    fm = fit_models(fts, med_track)
    fh = fit_models(fts, hi_track)
    sse_flat = fm["flat"][0]
    nf = len(fts)

    def rel(sse):
        return sse / max(sse_flat, 1e-9)

    cands = []  # (penalised_sse, label, onset_index_in_fit_series)
    step = fm["step"]
    if step is not None:
        sse, k, c1, c2 = step
        if c2 - c1 > max(0.12, 2.5 * sigma) and rel(sse) < 0.92:
            cands.append((sse * 1.00, "step_stable", k))
    hinge = fm["hinge"]
    if hinge is not None:
        sse, k, c, slope, rise = hinge
        edge = max(3, nf // 10)
        end_rise = median(med_track[-edge:]) - median(med_track[:edge])
        if (
            rise > max(0.22, 3.0 * sigma)
            and end_rise > max(0.18, 2.5 * sigma)
            and rel(sse) < 0.92
        ):
            cands.append((sse * 1.03, "sustained_rise", k))
    # Spike may show on either track; the hi track sees it when the
    # series alternates between recurring operating levels.
    for f, sig in ((fm, sigma), (fh, sigma_hi)):
        sp = f["spike"]
        if sp is None:
            continue
        sse, k1, k2, c1, cm, c3 = sp
        effect = cm - c1
        if (
            effect > max(0.45, 3.0 * sig)
            and abs(c3 - c1) < 0.5 * effect
            and sse / max(f["flat"][0], 1e-9) < 0.9
        ):
            cands.append((sse * 1.06, "spike_recovery", k1))

    if not cands:
        return "no_change", None
    cands.sort(key=lambda c: c[0])
    _, label, k = cands[0]

    if label == "sustained_rise":
        # Onset refinement in raw space: a gradual rise is a smooth
        # ramp in raw values, so the flat+line hinge localises its
        # start far better there than in log space. Take the earliest
        # split whose SSE is within 8% of the best raw hinge fit.
        raw = rolling(fvs, half=3)
        pf = Prefix(fts, raw)
        nf2 = len(fts)
        scores = []
        for kk in range(3, nf2 - 2):
            _, s_pre = pf.mean_sse(0, kk)
            slope, s_post = pf.line_sse(kk, nf2)
            if slope > 0:
                scores.append((s_pre + s_post, kk))
        if scores:
            best_sse = min(s for s, _ in scores)
            for s, kk in scores:
                if s <= 1.05 * best_sse:
                    k = kk
                    break

    # Map the fit index back to an onset time on the active series:
    # midpoint between the readings bracketing the split.
    if k <= 0:
        onset = ats[0]
    else:
        # locate the fit-series time in the full active series
        t_split = fts[k] if k < len(fts) else ats[-1]
        idx = 0
        while idx < na and ats[idx] < t_split:
            idx += 1
        if idx <= 0:
            onset = ats[0]
        elif idx >= na:
            onset = ats[-1]
        else:
            onset = 0.5 * (ats[idx - 1] + ats[idx])

    pre_t = [t for t in ats if t < onset]
    post_t = [t for t in ats if t >= onset]
    pre_ok = len(pre_t) >= 6 and (pre_t[-1] - pre_t[0] >= 10.0 if pre_t else False)
    post_ok = len(post_t) >= 7 and (post_t[-1] - post_t[0] >= 14.0 if post_t else False)

    if not (pre_ok and post_ok):
        if 2 <= len(post_t) <= 5 and pre_t:
            mid = 0.5 * (pre_t[-1] + post_t[0])
            if ats[-1] - mid < 7.0:
                return "insufficient_data", None
        if not pre_ok:
            return "no_change", None
        if len(post_t) <= 6 or (post_t and post_t[-1] - post_t[0] < 14.0):
            return "insufficient_data", None
        return "no_change", None

    return label, onset


def solve(ts, vs):
    try:
        label, onset = classify(ts, vs)
    except Exception:
        label, onset = "no_change", None
    if label in CHANGE_LABELS:
        onset = min(max(float(onset), ts[0]), ts[-1])
        return {"label": label, "onset_time": onset}
    return {"label": label, "onset_time": None}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(INPUT_DIR.glob("*.in")):
        data = json.loads(path.read_text(encoding="utf-8"))
        out = solve(data["timestamps"], data["values"])
        target = OUTPUT_DIR / (path.stem + ".out")
        target.write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
