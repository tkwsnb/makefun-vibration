import bisect
import json
import math
import os


def _median(arr):
    n = len(arr)
    if n == 0:
        return 0.0
    s = sorted(arr)
    m = n >> 1
    if n & 1:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _quantile_sorted(s, q):
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _mad(arr, med=None):
    if len(arr) < 2:
        return 0.0
    if med is None:
        med = _median(arr)
    return 1.4826 * _median([abs(x - med) for x in arr])


def _theil_sen(ts, ys):
    n = len(ts)
    if n < 2:
        return 0.0
    if n > 40:
        step = (n - 1) / 39.0
        idxs = [int(round(k * step)) for k in range(40)]
        ts = [ts[i] for i in idxs]
        ys = [ys[i] for i in idxs]
        n = len(ts)
    slopes = []
    for i in range(n):
        ti = ts[i]
        yi = ys[i]
        for j in range(i + 1, n):
            dt = ts[j] - ti
            if dt > 1e-9:
                slopes.append((ys[j] - yi) / dt)
    if not slopes:
        return 0.0
    return _median(slopes)


def _grid_indices(lo, hi, max_pts):
    if hi <= lo:
        return []
    n = hi - lo
    if n <= max_pts:
        return list(range(lo, hi))
    step = (n - 1) / (max_pts - 1)
    out = []
    prev = -1
    for k in range(max_pts):
        idx = lo + int(round(k * step))
        if idx != prev and lo <= idx < hi:
            out.append(idx)
            prev = idx
    return out


def _extract_active(ts, vs):
    """Separate active readings from low inactive floor readings."""
    n = len(vs)
    lvs = [math.log(v) for v in vs]
    if n < 4:
        return list(ts), list(vs), [False] * n

    order = sorted(range(n), key=lvs.__getitem__)
    slv = [lvs[i] for i in order]
    lo_lv = slv[0]
    hi_lv = slv[-1]
    if hi_lv - lo_lv < 0.7:
        return list(ts), list(vs), [False] * n

    # Collect candidate split indices k (low = slv[:k], high = slv[k:])
    cand_ks = {}

    # 1. Largest consecutive gaps in sorted log-values
    gaps = []
    for k in range(1, n - 1):  # require len(H) >= 2
        g = slv[k] - slv[k - 1]
        if g >= 0.35:
            gaps.append((g, k))
    gaps.sort(reverse=True)
    for g, k in gaps[:12]:
        cand_ks[k] = max(cand_ks.get(k, 0.0), g)

    # 2. Histogram valley detection for dense series with spin-up points in the gap
    if n >= 40 and hi_lv - lo_lv >= 1.1:
        nbins = 96
        bw = (hi_lv - lo_lv) / nbins
        hist = [0] * nbins
        for lv in slv:
            b = int((lv - lo_lv) / bw)
            if b >= nbins:
                b = nbins - 1
            hist[b] += 1
        # Smooth histogram slightly (3-bin moving average)
        sh = [0.0] * nbins
        for b in range(nbins):
            s = hist[b]
            c = 1
            if b > 0:
                s += hist[b - 1]
                c += 1
            if b + 1 < nbins:
                s += hist[b + 1]
                c += 1
            sh[b] = s / c
        # Find local peaks
        peaks = []
        for b in range(nbins):
            left = sh[b - 1] if b > 0 else -1.0
            right = sh[b + 1] if b + 1 < nbins else -1.0
            if sh[b] >= left and sh[b] >= right and hist[b] >= max(2, int(0.005 * n)):
                peaks.append(b)
        if len(peaks) >= 2:
            # Find highest-mode peak in upper half and lower-mode peaks well below it
            p75_lv = slv[(3 * n) // 4]
            upper_peaks = [b for b in peaks if lo_lv + (b + 0.5) * bw >= p75_lv - 0.6]
            if upper_peaks:
                hi_pk = max(upper_peaks, key=lambda b: sh[b])
                for lo_pk in peaks:
                    if lo_pk >= hi_pk:
                        continue
                    sep = (hi_pk - lo_pk) * bw
                    if sep < 1.1:
                        continue
                    # Deepest valley between lo_pk and hi_pk
                    vb = min(range(lo_pk + 1, hi_pk), key=lambda b: sh[b])
                    geom = math.sqrt(max(1e-9, sh[lo_pk] * sh[hi_pk]))
                    if sh[vb] <= 0.12 * geom:
                        # Find the largest actual gap inside the valley between lo_pk and hi_pk
                        v_lo_lv = lo_lv + (lo_pk + 0.5) * bw
                        v_hi_lv = lo_lv + (hi_pk + 0.5) * bw
                        k_lo = max(1, bisect.bisect_left(slv, v_lo_lv))
                        k_hi = min(n - 1, bisect.bisect_right(slv, v_hi_lv))
                        best_vk = None
                        best_vg = -1.0
                        for vk in range(k_lo, k_hi):
                            g = slv[vk] - slv[vk - 1]
                            if g > best_vg:
                                best_vg = g
                                best_vk = vk
                        if best_vk is not None and best_vg >= 0.35:
                            cand_ks[best_vk] = max(cand_ks.get(best_vk, 0.0), best_vg)
                        else:
                            # Dense bridged valley: use valley minimum with conservative score
                            thresh = lo_lv + (vb + 0.5) * bw
                            k = bisect.bisect_right(slv, thresh)
                            if 1 <= k <= n - 2:
                                eff_gap = max(slv[k] - slv[k - 1], 0.35 * sep)
                                cand_ks[k] = max(cand_ks.get(k, 0.0), eff_gap)

    if not cand_ks:
        return list(ts), list(vs), [False] * n

    best_score = -1.0
    best_thresh = None

    for k, eff_gap in cand_ks.items():
        thresh = 0.5 * (slv[k - 1] + slv[k])
        med_L = slv[(k - 1) >> 1]
        nH = n - k
        p25_H = slv[k + (nH >> 2)]
        med_H = slv[k + (nH >> 1)]
        ratio_p25 = math.exp(med_L - p25_H)
        ratio_med = math.exp(med_L - med_H)
        if ratio_p25 > 0.34 or ratio_med > 0.34:
            continue

        # Inspect time structure of L vs H
        n_switches = 0
        n_H_runs = 0
        n_L_runs = 0
        max_H_run = 0
        cur_H_run = 0
        prev_is_L = None
        first_H_t = None
        last_H_t = None
        for i in range(n):
            is_L = lvs[i] <= thresh
            if not is_L:
                if first_H_t is None:
                    first_H_t = ts[i]
                last_H_t = ts[i]
                cur_H_run += 1
                if cur_H_run > max_H_run:
                    max_H_run = cur_H_run
            else:
                cur_H_run = 0
            if prev_is_L is None:
                if is_L:
                    n_L_runs = 1
                else:
                    n_H_runs = 1
            elif is_L != prev_is_L:
                n_switches += 1
                if is_L:
                    n_L_runs += 1
                else:
                    n_H_runs += 1
            prev_is_L = is_L

        # Reject isolated upward glitches masquerading as the "active" cluster
        if nH <= 5 and nH < 0.12 * n and max_H_run <= 1:
            continue

        starts_L = lvs[0] <= thresh
        ends_L = lvs[-1] <= thresh
        span_H = (last_H_t - first_H_t) if first_H_t is not None else 0.0

        valid = False
        if n_switches == 1 and starts_L and not ends_L:
            # Single L -> H transition: distinguish initial inactive floor from abrupt step_stable
            if span_H < 14.0 or nH < 7:
                if ratio_p25 <= 0.30 and eff_gap >= 0.55:
                    valid = True
            else:
                if ratio_p25 <= 0.15 and eff_gap >= 0.95:
                    valid = True
        elif n_switches == 1 and not starts_L and ends_L:
            # Single H -> L transition: shutdown at end
            if ratio_p25 <= 0.25 and eff_gap >= 0.55:
                valid = True
        elif n_switches == 2 and starts_L and ends_L and n_H_runs == 1:
            # L -> H -> L: distinguish brief active run inside floor from spike_recovery
            if ratio_p25 <= 0.12 and eff_gap >= 1.1:
                valid = True
            elif span_H < 14.0 and ratio_p25 <= 0.18 and eff_gap >= 0.9:
                valid = True
        else:
            # H -> L -> H (shutdown in middle) or >= 3 switches (interleaved floor)
            if n_switches >= 3 and ratio_p25 > 0.28:
                if ratio_p25 <= 0.33 and eff_gap >= 0.40:
                    valid = True
            else:
                if ratio_p25 <= 0.33 and eff_gap >= 0.35:
                    valid = True

        if valid:
            # Prefer larger gap and stronger floor separation
            score = eff_gap + 0.4 * max(0.0, 0.35 - ratio_p25)
            if score > best_score:
                best_score = score
                best_thresh = thresh

    if best_thresh is None:
        return list(ts), list(vs), [False] * n

    t_act = []
    v_act = []
    had_floor_before = []
    saw_floor = False
    for i in range(n):
        if lvs[i] <= best_thresh:
            saw_floor = True
        else:
            t_act.append(ts[i])
            v_act.append(vs[i])
            had_floor_before.append(saw_floor)
            saw_floor = False
    return t_act, v_act, had_floor_before


def _remove_glitches(t_act, v_act, had_floor_before):
    """Detect and exclude isolated sensor glitches on active readings."""
    m = len(t_act)
    y = [math.log(v) for v in v_act]
    diffs = [abs(y[i] - y[i - 1]) for i in range(1, m)]
    sigma_diff = max(_median(diffs) / 0.9539, 0.02)

    is_glitch = [False] * m

    # Interior isolated glitches
    for i in range(1, m - 1):
        dl = y[i] - y[i - 1]
        dr = y[i] - y[i + 1]
        if dl * dr <= 0.0:
            continue
        min_d = min(abs(dl), abs(dr))
        if min_d <= 0.35:
            continue
        lo = max(0, i - 4)
        hi = min(m, i + 5)
        nb = y[lo:i] + y[i + 1:hi]
        med_nb = _median(nb)
        mad_nb = _mad(nb, med_nb)
        scale = max(sigma_diff, mad_nb, 0.03)
        thr = max(4.5 * scale, 0.42)
        if min_d > thr and abs(y[i] - med_nb) > thr:
            is_glitch[i] = True

    # Endpoint lone glitches (first and last active readings)
    if m >= 6:
        # First reading
        nb0 = [y[j] for j in range(1, min(m, 8)) if not is_glitch[j]]
        if len(nb0) >= 3:
            med0 = _median(nb0)
            scale0 = max(sigma_diff, _mad(nb0, med0), 0.03)
            d_adj = y[0] - y[1]
            d_med = y[0] - med0
            thr0 = max(5.5 * scale0, 0.40)
            if d_adj * d_med > 0.0 and abs(d_adj) > thr0 and abs(d_med) > thr0:
                is_glitch[0] = True

        # Last reading (careful not to flag genuine steep sustained rise)
        nb_end = [y[j] for j in range(max(0, m - 8), m - 1) if not is_glitch[j]]
        if len(nb_end) >= 3:
            med_e = _median(nb_end)
            scale_e = max(sigma_diff, _mad(nb_end, med_e), 0.03)
            d_adj = y[m - 1] - y[m - 2]
            d_med = y[m - 1] - med_e
            thr_e = max(5.5 * scale_e, 0.35)
            if d_adj * d_med > 0.0 and abs(d_adj) > thr_e and abs(d_med) > thr_e:
                # Check if extrapolated local trend already predicts this jump
                t_sub = [t_act[j] for j in range(max(0, m - 6), m - 1) if not is_glitch[j]]
                y_sub = [y[j] for j in range(max(0, m - 6), m - 1) if not is_glitch[j]]
                sl = _theil_sen(t_sub, y_sub) if len(t_sub) >= 3 else 0.0
                extrap = y[m - 2] + sl * (t_act[m - 1] - t_act[m - 2])
                if abs(y[m - 1] - extrap) > thr_e:
                    is_glitch[m - 1] = True

    t_c = []
    v_c = []
    y_c = []
    floor_c = []
    carry_floor = False
    for i in range(m):
        if is_glitch[i]:
            if had_floor_before[i]:
                carry_floor = True
        else:
            t_c.append(t_act[i])
            v_c.append(v_act[i])
            y_c.append(y[i])
            floor_c.append(had_floor_before[i] or carry_floor)
            carry_floor = False

    # Compute restart flags (after inactive floor or genuine long shutdown gap)
    mc = len(t_c)
    dts = [t_c[i] - t_c[i - 1] for i in range(1, mc)]
    med_dt = _median(dts) if dts else 1.0
    gap_thr = max(5.0, 6.0 * med_dt)
    is_restart = [False] * mc
    for i in range(mc):
        if floor_c[i]:
            is_restart[i] = True
        elif i > 0 and (t_c[i] - t_c[i - 1]) >= gap_thr:
            is_restart[i] = True

    return t_c, v_c, y_c, is_restart, floor_c


def _build_bins(t_c, v_c, y_c, is_restart):
    """Aggregate dense bursts into time-ordered median bins."""
    n = len(t_c)
    span = t_c[-1] - t_c[0]
    if span <= 365.0:
        dt_bin = 0.35
    elif span <= 1000.0:
        dt_bin = 0.5
    else:
        dt_bin = 1.0

    bins = []
    i = 0
    while i < n:
        start_t = t_c[i]
        lo = i
        rst = is_restart[i]
        j = i + 1
        while j < n and (t_c[j] - start_t) < dt_bin and not is_restart[j]:
            j += 1
        tb_i = _median(t_c[lo:j])
        vb_i = _median(v_c[lo:j])
        yb_i = math.log(vb_i)
        bins.append((tb_i, vb_i, yb_i, lo, j - 1, rst))
        i = j

    tb = [b[0] for b in bins]
    vb = [b[1] for b in bins]
    yb = [b[2] for b in bins]
    raw_lo = [b[3] for b in bins]
    raw_hi = [b[4] for b in bins]
    bin_rst = [b[5] for b in bins]
    return tb, vb, yb, raw_lo, raw_hi, bin_rst


def _build_prefixes(tb, yb):
    B = len(tb)
    p_y = [0.0] * (B + 1)
    p_y2 = [0.0] * (B + 1)
    p_t = [0.0] * (B + 1)
    p_t2 = [0.0] * (B + 1)
    p_ty = [0.0] * (B + 1)
    for i in range(B):
        t = tb[i]
        y = yb[i]
        p_y[i + 1] = p_y[i] + y
        p_y2[i + 1] = p_y2[i] + y * y
        p_t[i + 1] = p_t[i] + t
        p_t2[i + 1] = p_t2[i] + t * t
        p_ty[i + 1] = p_ty[i] + t * y
    return p_y, p_y2, p_t, p_t2, p_ty


def _eval_ramp_step(i, j, tb, p_y, p_y2, p_t, p_t2, p_ty, B, sum_y, sum_y2):
    """Exact O(1) SSE for y = c0 + s * clip(t - t0, 0, t1 - t0) with s > 0."""
    t0 = tb[i]
    t1 = tb[j]
    d = t1 - t0
    if d <= 1e-9:
        return None
    n_mid = j - i
    n_hi = B - j

    # u = clip(t - t0, 0, d)
    st_m = p_t[j] - p_t[i]
    st2_m = p_t2[j] - p_t2[i]
    sty_m = p_ty[j] - p_ty[i]
    sy_m = p_y[j] - p_y[i]
    sy_h = p_y[B] - p_y[j]

    su = (st_m - n_mid * t0) + n_hi * d
    su2 = (st2_m - 2.0 * t0 * st_m + n_mid * t0 * t0) + n_hi * d * d
    suy = (sty_m - t0 * sy_m) + d * sy_h

    mu = su / B
    my = sum_y / B
    s_uu = su2 - B * mu * mu
    s_uy = suy - B * mu * my
    if s_uu <= 1e-12 or s_uy <= 0.0:
        return None
    s = s_uy / s_uu
    c0 = my - s * mu
    c1 = c0 + s * d
    sse = max(0.0, (sum_y2 - B * my * my) - s * s_uy)
    return sse, c0, c1, s


def _eval_two_slope(i, j, tb, p_y, p_y2, p_t, p_t2, p_ty, B, sum_y, sum_y2):
    """Exact O(1) SSE for y = c0 + s1 * clip(t-t0,0,t1-t0) + s2 * max(0, t-t1)."""
    t0 = tb[i]
    t1 = tb[j]
    d = t1 - t0
    if d <= 1e-9:
        return None
    n_mid = j - i
    n_hi = B - j
    if n_hi < 2:
        return None

    st_m = p_t[j] - p_t[i]
    st2_m = p_t2[j] - p_t2[i]
    sty_m = p_ty[j] - p_ty[i]
    sy_m = p_y[j] - p_y[i]

    st_h = p_t[B] - p_t[j]
    st2_h = p_t2[B] - p_t2[j]
    sty_h = p_ty[B] - p_ty[j]
    sy_h = p_y[B] - p_y[j]

    su1 = (st_m - n_mid * t0) + n_hi * d
    su1_2 = (st2_m - 2.0 * t0 * st_m + n_mid * t0 * t0) + n_hi * d * d
    su1y = (sty_m - t0 * sy_m) + d * sy_h

    su2 = st_h - n_hi * t1
    su2_2 = st2_h - 2.0 * t1 * st_h + n_hi * t1 * t1
    su2y = sty_h - t1 * sy_h

    su1u2 = d * su2

    m1 = su1 / B
    m2 = su2 / B
    my = sum_y / B

    a11 = su1_2 - B * m1 * m1
    a12 = su1u2 - B * m1 * m2
    a22 = su2_2 - B * m2 * m2
    b1 = su1y - B * m1 * my
    b2 = su2y - B * m2 * my

    det = a11 * a22 - a12 * a12
    if det <= 1e-12:
        return None
    s1 = (a22 * b1 - a12 * b2) / det
    s2 = (-a12 * b1 + a11 * b2) / det
    if s1 <= 0.0 or s2 <= 0.0:
        return None
    # Prevent zero-initial-slope sliding into pre-onset noise or mimicking a short ramp-step
    if s1 < 0.25 * s2:
        return None
    if s2 < 0.08 * s1:
        return None
    total_rise = s1 * d + s2 * (tb[-1] - t1)
    if total_rise <= 1e-6:
        return None
    if s2 * (tb[-1] - t1) < 0.22 * total_rise:
        return None
    c0 = my - s1 * m1 - s2 * m2
    syy = sum_y2 - B * my * my
    sse = max(0.0, syy - (s1 * b1 + s2 * b2))
    return sse, c0, s1, s2


def _fit_lin_v_gn(t0, tb, vb, yb, idx_hint):
    """Gauss-Newton fit of y = log(v0 + s * max(0, t - t0)) minimizing log-SSE."""
    B = len(tb)
    v0 = _median(vb[: max(1, idx_hint)])
    span_post = max(1.0, tb[-1] - t0)
    s = max(1e-6, (vb[-1] - v0) / span_post)
    for _ in range(8):
        a11 = a12 = a22 = b1 = b2 = 0.0
        for k in range(B):
            z = tb[k] - t0
            if z < 0.0:
                z = 0.0
            pv = v0 + s * z
            if pv < 1e-6:
                pv = 1e-6
            r = yb[k] - math.log(pv)
            inv = 1.0 / pv
            g2 = z * inv
            a11 += inv * inv
            a12 += inv * g2
            a22 += g2 * g2
            b1 += inv * r
            b2 += g2 * r
        det = a11 * a22 - a12 * a12
        if det <= 1e-18:
            break
        dv = (a22 * b1 - a12 * b2) / det
        ds = (-a12 * b1 + a11 * b2) / det
        v0 = max(1e-6, v0 + 0.7 * dv)
        s = max(0.0, s + 0.7 * ds)
    if s <= 0.0:
        return None
    sse = 0.0
    for k in range(B):
        z = tb[k] - t0
        if z < 0.0:
            z = 0.0
        pv = max(1e-6, v0 + s * z)
        d = yb[k] - math.log(pv)
        sse += d * d
    return sse, v0, s


def _fit_sqrt_hinge(t0, tb, yb, sum_y, sum_y2):
    """Exact OLS fit of y = c0 + s * sqrt(max(0, t - t0))."""
    B = len(tb)
    su = su2 = suy = 0.0
    for k in range(B):
        dt = tb[k] - t0
        if dt > 0.0:
            u = math.sqrt(dt)
            su += u
            su2 += dt
            suy += u * yb[k]
    mu = su / B
    my = sum_y / B
    s_uu = su2 - B * mu * mu
    s_uy = suy - B * mu * my
    if s_uu <= 1e-12 or s_uy <= 0.0:
        return None
    s = s_uy / s_uu
    c0 = my - s * mu
    sse = max(0.0, (sum_y2 - B * my * my) - s * s_uy)
    return sse, c0, s


def _lag1_autocorr(res):
    n = len(res)
    if n < 6:
        return 0.0
    # Winsorize residuals at +/- 2.5*MAD so isolated transients don't distort rho
    med = _median(res)
    sc = max(_mad(res, med), 0.02)
    cap = 2.5 * sc
    w = [max(med - cap, min(med + cap, x)) for x in res]
    m = sum(w) / n
    num = 0.0
    den = 0.0
    for i in range(n):
        d = w[i] - m
        den += d * d
        if i > 0:
            num += (w[i - 1] - m) * d
    if den <= 1e-12:
        return 0.0
    return max(-0.9, min(0.9, num / den))


def _winsorized_sse(res, ref_scale):
    cap = max(3.0 * ref_scale, 0.12)
    s = 0.0
    for r in res:
        c = max(-cap, min(cap, r))
        s += c * c
    return max(1e-12, s)


def _is_restart_transient_segment(i_start, j_end, tb, yb, bin_rst, y_pre, delta_y):
    """Check if elevated segment [i_start, j_end) looks like a decaying restart transient."""
    if not bin_rst[i_start]:
        return False
    # If the signal was already rising immediately before i_start, it is not a restart jump
    if i_start > 0 and (yb[i_start - 1] - y_pre) > 0.25 * delta_y:
        return False
    dur = tb[j_end - 1] - tb[i_start]
    if dur > 7.5:
        return False
    seg_y = yb[i_start:j_end]
    seg_t = tb[i_start:j_end]
    if not seg_y:
        return False
    pk_idx = max(range(len(seg_y)), key=seg_y.__getitem__)
    pk_val = seg_y[pk_idx]
    pk_h = pk_val - y_pre
    if pk_h <= 1e-6:
        return True
    first_h = seg_y[0] - y_pre
    last_h = seg_y[-1] - y_pre
    # Classic restart transient: jumps immediately at restart and decays noticeably
    if (seg_t[pk_idx] - seg_t[0]) <= max(1.6, 0.30 * max(dur, 1.0)) and first_h >= 0.55 * pk_h:
        if len(seg_y) <= 2 or last_h <= 0.78 * pk_h:
            return True
    # Also if very short (<= 3.5 days) right after restart and ends lower than start
    if dur <= 3.5 and seg_y[-1] < seg_y[0] - 0.05:
        return True
    return False


def _is_returning_high_regime(pre_y, pre_t, post_y, y_elev, y_pre, delta_y, pre_rst=None):
    """Check if post-onset elevation merely matches a recurring high regime seen in pre-onset."""
    if len(pre_y) < 8:
        return False
    # Exclude brief restart transients (up to 3.5 days right after a restart) from pre_y
    if pre_rst is not None:
        filt_y = []
        last_rst_t = -1e18
        for idx, (t, y) in enumerate(zip(pre_t, pre_y)):
            if pre_rst[idx]:
                last_rst_t = t
            if (t - last_rst_t) <= 3.5 and y > y_pre + 0.5 * delta_y:
                continue
            filt_y.append(y)
        if len(filt_y) >= 8:
            pre_y = filt_y
    s_pre = sorted(pre_y)
    pre_p88 = _quantile_sorted(s_pre, 0.88)
    pre_p92 = _quantile_sorted(s_pre, 0.92)
    s_post = sorted(post_y)
    post_p85 = _quantile_sorted(s_post, 0.85)
    # If post upper envelope clearly exceeds pre upper envelope, it's a genuine shift
    if post_p85 > pre_p92 + max(0.08, 0.25 * delta_y):
        return False
    if y_elev > pre_p88 + max(0.06, 0.20 * delta_y):
        return False
    # Count distinct sustained runs in pre_y that reached near y_elev
    thr = y_pre + 0.65 * delta_y
    n_runs = 0
    in_run = False
    n_high = 0
    for v in pre_y:
        if v >= thr:
            n_high += 1
            if not in_run:
                n_runs += 1
                in_run = True
        else:
            in_run = False
    frac_high = n_high / len(pre_y)
    if n_runs >= 2 and frac_high >= 0.12:
        return True
    if n_runs >= 3 and frac_high >= 0.08:
        return True
    return False


def _refine_abrupt_onset(t0_bin, t_c, y_c, t_act):
    """Refine abrupt step onset on raw clean active readings around t0_bin."""
    n = len(t_c)
    lo_t = t0_bin - 20.0
    hi_t = t0_bin + 20.0
    w_lo = bisect.bisect_left(t_c, lo_t)
    w_hi = bisect.bisect_right(t_c, hi_t)
    # Limit search splits to within +/- 5 days of t0_bin
    s_lo = max(w_lo + 1, bisect.bisect_left(t_c, t0_bin - 5.0))
    s_hi = min(w_hi - 1, bisect.bisect_right(t_c, t0_bin + 5.0))
    if s_lo >= s_hi:
        return t0_bin
    # Build local time-weighted prefix sums so dense bursts don't bias split
    ws = []
    for k in range(w_lo, w_hi):
        dl = (t_c[k] - t_c[k - 1]) if k > w_lo else 0.5
        dr = (t_c[k + 1] - t_c[k]) if k + 1 < w_hi else 0.5
        w = min(2.0, max(0.05, 0.5 * (dl + dr)))
        ws.append(w)
    m = w_hi - w_lo
    pw = [0.0] * (m + 1)
    pwy = [0.0] * (m + 1)
    pwy2 = [0.0] * (m + 1)
    for idx in range(m):
        w = ws[idx]
        yv = y_c[w_lo + idx]
        pw[idx + 1] = pw[idx] + w
        pwy[idx + 1] = pwy[idx] + w * yv
        pwy2[idx + 1] = pwy2[idx] + w * yv * yv

    best_sse = 1e30
    best_k = None
    tot_w = pw[m]
    tot_wy = pwy[m]
    tot_wy2 = pwy2[m]
    for k in range(s_lo, s_hi + 1):
        # Respect confirmed-change count/span loosely
        if k < 6 or (n - k) < 6:
            continue
        loc = k - w_lo
        w1 = pw[loc]
        w2 = tot_w - w1
        if w1 <= 1e-9 or w2 <= 1e-9:
            continue
        m1 = pwy[loc] / w1
        m2 = (tot_wy - pwy[loc]) / w2
        if m2 <= m1:
            continue
        sse = tot_wy2 - w1 * m1 * m1 - w2 * m2 * m2
        if sse < best_sse:
            best_sse = sse
            best_k = k

    if best_k is None:
        return t0_bin
    return 0.5 * (t_c[best_k - 1] + t_c[best_k])


def _refine_spike_onset(i_spk, j_spk, tb, yb, t_c, y_c, raw_lo, raw_hi):
    """Refine spike onset for both abrupt spikes and smooth tent/bell spikes."""
    # Find peak bin inside [i_spk, j_spk)
    pk_b = max(range(i_spk, j_spk), key=yb.__getitem__)
    t_pk = tb[pk_b]
    # Compare abrupt step vs linear ramp-up on bins [0, pk_b]
    m = pk_b + 1
    if m < 5:
        return _refine_abrupt_onset(tb[i_spk], t_c, y_c, t_c)

    sub_t = tb[:m]
    sub_y = yb[:m]
    p_y, p_y2, p_t, p_t2, p_ty = _build_prefixes(sub_t, sub_y)
    sum_y = p_y[m]
    sum_y2 = p_y2[m]

    # Best abrupt step on [0, pk_b] near i_spk
    lo_b = max(2, i_spk - 8)
    hi_b = min(pk_b, i_spk + 4)
    best_step = (1e30, i_spk)
    for k in range(lo_b, hi_b + 1):
        m1 = p_y[k] / k
        m2 = (sum_y - p_y[k]) / (m - k)
        if m2 <= m1:
            continue
        sse = max(0.0, sum_y2 - k * m1 * m1 - (m - k) * m2 * m2)
        if sse < best_step[0]:
            best_step = (sse, k)

    # Best linear ramp-up on [k, pk_b] (hinge y = c0 + s * max(0, t - t0))
    best_ramp = (1e30, i_spk)
    for k in range(max(2, i_spk - 12), max(3, pk_b)):
        t0 = sub_t[k]
        if t_pk - t0 < 1.5:
            continue
        n_hi = m - k
        st = p_t[m] - p_t[k]
        st2 = p_t2[m] - p_t2[k]
        sty = p_ty[m] - p_ty[k]
        sy = p_y[m] - p_y[k]
        su = st - n_hi * t0
        su2 = st2 - 2.0 * t0 * st + n_hi * t0 * t0
        suy = sty - t0 * sy
        mu = su / m
        my = sum_y / m
        s_uu = su2 - m * mu * mu
        s_uy = suy - m * mu * my
        if s_uu <= 1e-12 or s_uy <= 0.0:
            continue
        sse = max(0.0, (sum_y2 - m * my * my) - (s_uy * s_uy) / s_uu)
        if sse < best_ramp[0]:
            best_ramp = (sse, k)

    # Prefer ramp only if it meaningfully reduces SSE over abrupt step
    if best_ramp[0] < 0.72 * best_step[0] and (t_pk - sub_t[best_ramp[1]]) >= 2.0:
        k_win = best_ramp[1]
        r_idx = raw_lo[k_win]
        if r_idx > 0:
            return 0.5 * (t_c[r_idx - 1] + t_c[r_idx])
        return sub_t[k_win]

    # Abrupt spike: refine locally on raw points
    return _refine_abrupt_onset(tb[best_step[1]], t_c, y_c, t_c)


def _check_rule_c(t_act, t_c, y_c, is_restart):
    """Apply Rule C (brief clear upward departure only at the very end)."""
    mc = len(t_c)
    if mc < 10:
        return False

    # Estimate robust baseline from the bulk before the last 5 readings
    base_y = y_c[:-5]
    med_base = _median(base_y)
    mad_base = _mad(base_y, med_base)
    diffs = [abs(base_y[i] - base_y[i - 1]) for i in range(1, len(base_y))]
    sig_diff = _median(diffs) / 0.9539 if diffs else 0.02
    scale_base = max(mad_base, sig_diff, 0.025)

    # Check maximal elevated suffix k in 2..6 (if k >= 6, it's not Rule C's 2..5)
    elev_thr = med_base + max(2.6 * scale_base, 0.14)
    k = 0
    while k < min(7, mc - 6) and y_c[mc - 1 - k] > elev_thr:
        k += 1

    if k < 2 or k > 5:
        return False

    tail_t = t_c[mc - k:]
    tail_y = y_c[mc - k:]
    pre_t = t_c[:mc - k]
    pre_y = y_c[:mc - k]

    # Recompute exact pre baseline
    med_pre = _median(pre_y)
    mad_pre = _mad(pre_y, med_pre)
    scale_pre = max(mad_pre, sig_diff, 0.025)
    med_tail = _median(tail_y)
    min_tail = min(tail_y)
    delta_tail = med_tail - med_pre

    # Clear upward departure gate
    if delta_tail < max(3.5 * scale_pre, 0.22):
        return False
    if (min_tail - med_pre) < max(2.3 * scale_pre, 0.13):
        return False

    # Time calculation using FULL active timestamps before removing glitches
    t_first_tail = tail_t[0]
    pos_first = bisect.bisect_left(t_act, t_first_tail)
    if pos_first <= 0:
        return False
    t_last_pre_full = t_act[pos_first - 1]
    mid = 0.5 * (t_last_pre_full + t_first_tail)
    if (t_act[-1] - mid) >= 7.0:
        return False

    # Exclusion 1: Restart transient right at the end (must actually decay after restart)
    first_tail_idx = mc - k
    if is_restart[first_tail_idx]:
        decay_thr = max(0.08, 0.20 * delta_tail)
        if tail_y[-1] < tail_y[0] - decay_thr:
            return False
        if k >= 3 and tail_y[0] >= max(tail_y[1:]) and tail_y[-1] < tail_y[0] - 0.05:
            return False
        # Check if earlier restarts in pre_y showed similar temporary elevation
        earlier_rst_peaks = []
        for idx in range(1, first_tail_idx):
            if is_restart[idx]:
                earlier_rst_peaks.append(y_c[idx] - med_pre)
        if earlier_rst_peaks and max(earlier_rst_peaks) >= 0.70 * delta_tail:
            return False

    # Exclusion 2: Return to an earlier high operating regime
    if _is_returning_high_regime(pre_y, pre_t, tail_y, med_tail, med_pre, delta_tail, is_restart[:mc - k]):
        return False

    return True


def classify_series(ts, vs):
    """Classify a single vibration time series and estimate onset_time."""
    if len(ts) < 4:
        return "insufficient_data", None

    # Stage 1: Extract active readings (remove low inactive floor)
    t_act, v_act, had_floor = _extract_active(ts, vs)

    # Stage 2: Rules A and B (using full active readings before glitch removal)
    if len(t_act) < 15:
        return "insufficient_data", None
    if (t_act[-1] - t_act[0]) < 14.0 - 1e-9:
        return "insufficient_data", None

    # Stage 3: Remove isolated sensor glitches
    t_c, v_c, y_c, is_restart, _ = _remove_glitches(t_act, v_act, had_floor)
    if len(t_c) < 12:
        return "insufficient_data", None

    # Stage 4: Build time-binned representative series
    tb, vb, yb, raw_lo, raw_hi, bin_rst = _build_bins(t_c, v_c, y_c, is_restart)
    B = len(tb)
    if B < 6:
        if _check_rule_c(t_act, t_c, y_c, is_restart):
            return "insufficient_data", None
        return "no_change", None

    # Determine valid bin indices for confirmed change onset
    # Spec: >= 6 active strictly before onset (>= 10d), >= 7 at/after onset (>= 14d)
    # Use small tolerance (9.0d / 12.0d) safely inside excluded buffer [7, 14)
    valid_bins = []
    for i in range(1, B - 1):
        ti = tb[i]
        n_pre = bisect.bisect_left(t_act, ti)
        n_post = len(t_act) - n_pre
        if n_pre < 6 or n_post < 7:
            continue
        t_pre_last = t_act[n_pre - 1]
        if (ti - t_act[0]) < 9.0 or (t_pre_last - t_act[0]) < 8.0:
            continue
        if (t_act[-1] - ti) < 12.0:
            continue
        valid_bins.append(i)

    if not valid_bins:
        if _check_rule_c(t_act, t_c, y_c, is_restart):
            return "insufficient_data", None
        return "no_change", None

    v_lo = valid_bins[0]
    v_hi = valid_bins[-1] + 1

    # Prefix sums and null model
    p_y, p_y2, p_t, p_t2, p_ty = _build_prefixes(tb, yb)
    sum_y = p_y[B]
    sum_y2 = p_y2[B]
    mean_y = sum_y / B
    sse_0 = max(1e-12, sum_y2 - B * mean_y * mean_y)

    bin_diffs = [abs(yb[k] - yb[k - 1]) for k in range(1, B)]
    sigma_local = max(_median(bin_diffs) / 0.9539 if bin_diffs else 0.02, 0.02)
    logB = math.log(max(B, 2))

    # --- Model 1: H_step (abrupt step + ramp-step) ---
    best_abrupt = None  # (sse, i, c0, c1)
    for i in valid_bins:
        m1 = p_y[i] / i
        m2 = (sum_y - p_y[i]) / (B - i)
        if m2 <= m1:
            continue
        sse = max(1e-12, sum_y2 - i * m1 * m1 - (B - i) * m2 * m2)
        if best_abrupt is None or sse < best_abrupt[0]:
            best_abrupt = (sse, i, m1, m2)

    # Ramp-step coarse + fine search
    best_ramp = None  # (sse, i, j, c0, c1)
    coarse_i = _grid_indices(v_lo, v_hi, 85)
    coarse_j = _grid_indices(v_lo + 1, B - 2, 85)
    for i in coarse_i:
        ti = tb[i]
        post_span = tb[-1] - ti
        min_plat = max(5.0, 0.30 * post_span)
        for j in coarse_j:
            if j <= i or (B - j) < 3:
                continue
            if (tb[-1] - tb[j]) < min_plat:
                continue
            res = _eval_ramp_step(i, j, tb, p_y, p_y2, p_t, p_t2, p_ty, B, sum_y, sum_y2)
            if res is not None:
                sse, c0, c1, _ = res
                if best_ramp is None or sse < best_ramp[0]:
                    best_ramp = (max(1e-12, sse), i, j, c0, c1)
    if best_ramp is not None:
        ci, cj = best_ramp[1], best_ramp[2]
        for i in range(max(v_lo, ci - 8), min(v_hi, ci + 9)):
            ti = tb[i]
            post_span = tb[-1] - ti
            min_plat = max(5.0, 0.30 * post_span)
            for j in range(max(i + 1, cj - 8), min(B - 2, cj + 9)):
                if (B - j) < 3 or (tb[-1] - tb[j]) < min_plat:
                    continue
                res = _eval_ramp_step(i, j, tb, p_y, p_y2, p_t, p_t2, p_ty, B, sum_y, sum_y2)
                if res is not None:
                    sse, c0, c1, _ = res
                    if sse < best_ramp[0]:
                        best_ramp = (max(1e-12, sse), i, j, c0, c1)

    step_model = None
    if best_abrupt is not None:
        bic_ab = B * math.log(best_abrupt[0] / B) + 3.0 * logB
        step_model = ("abrupt", bic_ab, best_abrupt[0], best_abrupt[1], best_abrupt[1], best_abrupt[2], best_abrupt[3])
    if best_ramp is not None:
        bic_rm = B * math.log(best_ramp[0] / B) + 4.8 * logB
        if step_model is None or bic_rm < step_model[1]:
            step_model = ("ramp", bic_rm, best_ramp[0], best_ramp[1], best_ramp[2], best_ramp[3], best_ramp[4])

    # --- Model 2: H_rise (exp, lin_v, sqrt, constrained 2-slope) ---
    rise_candidates = []

    # 2a. Exponential (linear in log-space): exact O(B)
    best_exp = None
    for i in valid_bins:
        t0 = tb[i]
        n_hi = B - i
        st = p_t[B] - p_t[i]
        st2 = p_t2[B] - p_t2[i]
        sty = p_ty[B] - p_ty[i]
        sy = p_y[B] - p_y[i]
        su = st - n_hi * t0
        su2 = st2 - 2.0 * t0 * st + n_hi * t0 * t0
        suy = sty - t0 * sy
        mu = su / B
        s_uu = su2 - B * mu * mu
        s_uy = suy - B * mu * mean_y
        if s_uu <= 1e-12 or s_uy <= 0.0:
            continue
        s = s_uy / s_uu
        c0 = mean_y - s * mu
        sse = max(1e-12, sse_0 - s * s_uy)
        if best_exp is None or sse < best_exp[0]:
            best_exp = (sse, i, c0, s)
    if best_exp is not None:
        bic = B * math.log(best_exp[0] / B) + 3.0 * logB
        rise_candidates.append(("exp", bic, best_exp[0], best_exp[1], best_exp))

    # 2b. Linear in v (minimizing log-SSE via Gauss-Newton)
    # Downsample coarse view when B > 300 for <200ms performance on 3650d series
    best_linv = None
    if B > 300:
        ds_idxs = _grid_indices(0, B, 220)
        tb_ds = [tb[k] for k in ds_idxs]
        vb_ds = [vb[k] for k in ds_idxs]
        yb_ds = [yb[k] for k in ds_idxs]
        grid_lv = _grid_indices(v_lo, v_hi, 55)
        best_ds = None
        for i in grid_lv:
            pos_ds = bisect.bisect_left(ds_idxs, i)
            res = _fit_lin_v_gn(tb[i], tb_ds, vb_ds, yb_ds, pos_ds)
            if res is not None and (best_ds is None or res[0] < best_ds[0]):
                best_ds = (res[0], i)
        if best_ds is not None:
            # 2-stage zoom refinement on full bins
            ci = best_ds[1]
            span_step = max(8, (v_hi - v_lo) // 50)
            med_grid = _grid_indices(max(v_lo, ci - span_step), min(v_hi, ci + span_step + 1), 15)
            for i in med_grid:
                res = _fit_lin_v_gn(tb[i], tb, vb, yb, i)
                if res is not None and (best_linv is None or res[0] < best_linv[0]):
                    best_linv = (max(1e-12, res[0]), i, res[1], res[2])
            if best_linv is not None:
                ci2 = best_linv[1]
                rad2 = max(4, (2 * span_step) // 14 + 2)
                for i in range(max(v_lo, ci2 - rad2), min(v_hi, ci2 + rad2 + 1)):
                    res = _fit_lin_v_gn(tb[i], tb, vb, yb, i)
                    if res is not None and res[0] < best_linv[0]:
                        best_linv = (max(1e-12, res[0]), i, res[1], res[2])
    else:
        grid_lv = _grid_indices(v_lo, v_hi, 65)
        for i in grid_lv:
            res = _fit_lin_v_gn(tb[i], tb, vb, yb, i)
            if res is not None:
                sse, v0, s = res
                if best_linv is None or sse < best_linv[0]:
                    best_linv = (max(1e-12, sse), i, v0, s)
        if best_linv is not None:
            ci = best_linv[1]
            for i in range(max(v_lo, ci - 6), min(v_hi, ci + 7)):
                res = _fit_lin_v_gn(tb[i], tb, vb, yb, i)
                if res is not None:
                    sse, v0, s = res
                    if sse < best_linv[0]:
                        best_linv = (max(1e-12, sse), i, v0, s)
    if best_linv is not None:
        bic = B * math.log(best_linv[0] / B) + 3.0 * logB
        rise_candidates.append(("lin_v", bic, best_linv[0], best_linv[1], best_linv))

    # 2c. Decelerating sqrt in log-space
    best_sqrt = None
    if B > 300:
        sy_ds = sum(yb_ds)
        sy2_ds = sum(y * y for y in yb_ds)
        best_sq_ds = None
        for i in grid_lv:
            res = _fit_sqrt_hinge(tb[i], tb_ds, yb_ds, sy_ds, sy2_ds)
            if res is not None and (best_sq_ds is None or res[0] < best_sq_ds[0]):
                best_sq_ds = (res[0], i)
        if best_sq_ds is not None:
            ci = best_sq_ds[1]
            span_step = max(8, (v_hi - v_lo) // 50)
            for i in _grid_indices(max(v_lo, ci - span_step), min(v_hi, ci + span_step + 1), 15):
                res = _fit_sqrt_hinge(tb[i], tb, yb, sum_y, sum_y2)
                if res is not None and (best_sqrt is None or res[0] < best_sqrt[0]):
                    best_sqrt = (max(1e-12, res[0]), i, res[1], res[2])
            if best_sqrt is not None:
                ci2 = best_sqrt[1]
                for i in range(max(v_lo, ci2 - 6), min(v_hi, ci2 + 7)):
                    res = _fit_sqrt_hinge(tb[i], tb, yb, sum_y, sum_y2)
                    if res is not None and res[0] < best_sqrt[0]:
                        best_sqrt = (max(1e-12, res[0]), i, res[1], res[2])
    else:
        for i in grid_lv:
            res = _fit_sqrt_hinge(tb[i], tb, yb, sum_y, sum_y2)
            if res is not None:
                sse, c0, s = res
                if best_sqrt is None or sse < best_sqrt[0]:
                    best_sqrt = (max(1e-12, sse), i, c0, s)
        if best_sqrt is not None:
            ci = best_sqrt[1]
            for i in range(max(v_lo, ci - 5), min(v_hi, ci + 6)):
                res = _fit_sqrt_hinge(tb[i], tb, yb, sum_y, sum_y2)
                if res is not None:
                    sse, c0, s = res
                    if sse < best_sqrt[0]:
                        best_sqrt = (max(1e-12, sse), i, c0, s)
    if best_sqrt is not None:
        bic = B * math.log(best_sqrt[0] / B) + 3.0 * logB
        rise_candidates.append(("sqrt", bic, best_sqrt[0], best_sqrt[1], best_sqrt))

    # 2d. Constrained 2-slope monotone rise
    best_2s = None
    c2_i = _grid_indices(v_lo, v_hi, 75)
    c2_j = _grid_indices(v_lo + 2, B - 2, 75)
    for i in c2_i:
        ti = tb[i]
        post_span = tb[-1] - ti
        for j in c2_j:
            if j <= i + 1:
                continue
            if (tb[j] - ti) < max(4.0, 0.20 * post_span):
                continue
            if (tb[-1] - tb[j]) < 0.25 * post_span:
                continue
            res = _eval_two_slope(i, j, tb, p_y, p_y2, p_t, p_t2, p_ty, B, sum_y, sum_y2)
            if res is not None:
                sse, c0, s1, s2 = res
                if best_2s is None or sse < best_2s[0]:
                    best_2s = (max(1e-12, sse), i, j, c0, s1, s2)
    if best_2s is not None:
        ci, cj = best_2s[1], best_2s[2]
        for i in range(max(v_lo, ci - 6), min(v_hi, ci + 7)):
            ti = tb[i]
            post_span = tb[-1] - ti
            for j in range(max(i + 2, cj - 6), min(B - 2, cj + 7)):
                if (tb[j] - ti) < max(4.0, 0.20 * post_span):
                    continue
                if (tb[-1] - tb[j]) < 0.25 * post_span:
                    continue
                res = _eval_two_slope(i, j, tb, p_y, p_y2, p_t, p_t2, p_ty, B, sum_y, sum_y2)
                if res is not None:
                    sse, c0, s1, s2 = res
                    if sse < best_2s[0]:
                        best_2s = (max(1e-12, sse), i, j, c0, s1, s2)
        bic = B * math.log(best_2s[0] / B) + 7.5 * logB
        rise_candidates.append(("two_slope", bic, best_2s[0], best_2s[1], best_2s))

    rise_model = min(rise_candidates, key=lambda x: x[1]) if rise_candidates else None

    # --- Model 3: H_spike (shared-baseline boxcar + recovery & restart checks) ---
    best_spike = None  # (sse_shared, i, j, c_base, c_spk)
    sp_i_set = set(_grid_indices(v_lo, v_hi, 85))
    sp_j_set = set(_grid_indices(v_lo + 1, B, 85))
    # Seed spike grid with local peaks so narrow spikes in long series are never skipped
    if B > 100:
        # 3-bin running mean peaks inside valid range
        win3 = []
        for k in range(v_lo, min(v_hi + 20, B - 1)):
            lo3 = max(0, k - 1)
            hi3 = min(B, k + 2)
            win3.append((sum(yb[lo3:hi3]) / (hi3 - lo3), k))
        win3.sort(reverse=True)
        picked_peaks = []
        for _, pk in win3:
            if all(abs(pk - prev_pk) > 8 for prev_pk in picked_peaks):
                picked_peaks.append(pk)
                if len(picked_peaks) >= 10:
                    break
        for pk in picked_peaks:
            for d in (-16, -10, -6, -4, -2, -1, 0):
                ii = pk + d
                if v_lo <= ii < v_hi:
                    sp_i_set.add(ii)
            for d in (1, 2, 4, 6, 10, 16, 24):
                jj = pk + d
                if v_lo + 1 <= jj < B:
                    sp_j_set.add(jj)
    sp_i = sorted(sp_i_set)
    sp_j = sorted(sp_j_set)
    for i in sp_i:
        for j in sp_j:
            if j <= i or j >= B:
                continue
            n_spk = j - i
            n_out = B - n_spk
            if n_out < 3:
                continue
            # Raw readings in spike: at least 2 readings spanning >= 1.0 day
            r_lo = raw_lo[i]
            r_hi = raw_hi[j - 1]
            if (r_hi - r_lo + 1) < 2:
                continue
            if (t_c[r_hi] - t_c[r_lo]) < 0.95:
                continue
            # Raw readings in recovery: at least 2
            if (len(t_c) - 1 - r_hi) < 2:
                continue
            s_spk = p_y[j] - p_y[i]
            m_spk = s_spk / n_spk
            m_out = (sum_y - s_spk) / n_out
            if m_spk <= m_out + 0.12:
                continue
            sse = max(1e-12, sum_y2 - n_spk * m_spk * m_spk - n_out * m_out * m_out)
            if best_spike is None or sse < best_spike[0]:
                best_spike = (sse, i, j, m_out, m_spk)

    if best_spike is not None:
        ci, cj = best_spike[1], best_spike[2]
        for i in range(max(v_lo, ci - 8), min(v_hi, ci + 9)):
            for j in range(max(i + 1, cj - 8), min(B, cj + 9)):
                n_spk = j - i
                n_out = B - n_spk
                if n_out < 3:
                    continue
                r_lo = raw_lo[i]
                r_hi = raw_hi[j - 1]
                if (r_hi - r_lo + 1) < 2 or (t_c[r_hi] - t_c[r_lo]) < 0.95:
                    continue
                if (len(t_c) - 1 - r_hi) < 2:
                    continue
                s_spk = p_y[j] - p_y[i]
                m_spk = s_spk / n_spk
                m_out = (sum_y - s_spk) / n_out
                if m_spk <= m_out + 0.12:
                    continue
                sse = max(1e-12, sum_y2 - n_spk * m_spk * m_spk - n_out * m_out * m_out)
                if sse < best_spike[0]:
                    best_spike = (sse, i, j, m_out, m_spk)

    # Validate best_spike structurally
    spike_valid = None
    if best_spike is not None:
        sse_sp, si, sj, c_base, c_spk = best_spike
        pre_y = yb[:si]
        spk_y = yb[si:sj]
        rec_y = yb[sj:]
        y_pre = _median(pre_y)
        y_spk = _median(spk_y)
        y_spk_hi = _quantile_sorted(sorted(spk_y), 0.80)
        # Recovery tail: second half of recovery (or all of rec_y if short)
        tail_start = len(rec_y) // 2 if len(rec_y) >= 4 else 0
        y_rec_tail = _median(rec_y[tail_start:])
        y_rec = _median(rec_y)
        h_med = y_spk - y_pre
        h_hi = y_spk_hi - y_pre
        rec_frac_med = (y_spk - y_rec_tail) / max(1e-9, h_med)
        rec_frac_hi = (y_spk_hi - y_rec_tail) / max(1e-9, h_hi)

        # Unconstrained 3-level SSE (allows slight partial recovery)
        m1 = p_y[si] / si
        m2 = (p_y[sj] - p_y[si]) / (sj - si)
        m3 = (sum_y - p_y[sj]) / (B - sj)
        sse_sp3 = max(1e-12, sum_y2 - si * m1 * m1 - (sj - si) * m2 * m2 - (B - sj) * m3 * m3)

        is_ok = (
            h_med >= 0.16
            and h_hi >= 0.22
            and rec_frac_med >= 0.45
            and rec_frac_hi >= 0.55
            and (y_rec_tail - y_pre) <= 0.45 * h_med
            and not _is_restart_transient_segment(si, sj, tb, yb, bin_rst, y_pre, h_med)
            and not _is_returning_high_regime(pre_y, tb[:si], spk_y, y_spk, y_pre, h_med, bin_rst[:si])
        )
        # Also verify recovery segment isn't rising into a sustained_rise
        if is_ok and len(rec_y) >= 4:
            if _median(rec_y[-2:]) > y_pre + 0.65 * h_med:
                is_ok = False
        if is_ok:
            # Residuals of 3-level model for autocorrelation/scale check
            res_sp = [yb[k] - (m1 if k < si else (m2 if k < sj else m3)) for k in range(B)]
            bic_sp = B * math.log(sse_sp / B) + 4.0 * logB
            spike_valid = (bic_sp, sse_sp, sse_sp3, si, sj, h_med, y_pre, res_sp)

    # --- Helper to evaluate residuals & significance of a candidate model ---
    med_y_all = _median(yb)
    null_res = [y - med_y_all for y in yb]

    def _has_pre_tail_elevation(i_on, y_pre, pre_scale, delta_y):
        """Ensure a persistent change did not cheat by grabbing flat points before a <=5-pt / <7d tail."""
        r_start = raw_lo[i_on]
        t_cut = t_act[-1] - 7.0
        thr_e = y_pre + max(1.8 * pre_scale, 0.10, 0.28 * delta_y)
        elev_idxs = [k for k in range(r_start, len(t_c)) if y_c[k] >= thr_e]
        if len(elev_idxs) < 6:
            return False
        # Require genuine sustained elevation BEFORE the last 7 days (not a lone noisy blip)
        pre_tail_all = [y_c[k] for k in range(r_start, len(t_c)) if t_c[k] < t_cut]
        if not pre_tail_all:
            return False
        pre_tail_elev = [k for k in elev_idxs if t_c[k] < t_cut]
        if len(pre_tail_elev) < 2:
            # Allow a single pre-tail point only if total pre-tail points <= 2 and it is strongly elevated
            if not (len(pre_tail_elev) == 1 and len(pre_tail_all) <= 2 and y_c[pre_tail_elev[0]] >= y_pre + max(3.0 * pre_scale, 0.18)):
                return False
        # Check second half of pre-tail post-onset segment or consecutive elevated points
        half_pt = pre_tail_all[len(pre_tail_all) // 2:]
        has_consec = any(pre_tail_elev[m] == pre_tail_elev[m - 1] + 1 for m in range(1, len(pre_tail_elev)))
        if _median(half_pt) < y_pre + max(1.4 * pre_scale, 0.08) and not (has_consec and len(pre_tail_elev) >= 2):
            return False
        # Span from the first sustained elevated point (or 2nd elevated if 1st was isolated) must be >= 8.5d
        first_sust = pre_tail_elev[0]
        if len(pre_tail_elev) >= 2 and (pre_tail_elev[1] - pre_tail_elev[0]) > 4:
            first_sust = pre_tail_elev[1]
        t_first_e = t_c[first_sust]
        pos_fe = bisect.bisect_left(t_act, t_first_e)
        t_prev_e = t_act[pos_fe - 1] if pos_fe > 0 else t_first_e
        mid_e = 0.5 * (t_prev_e + t_first_e)
        if (t_act[-1] - mid_e) < 8.5:
            return False
        return True

    def _model_passes_gates(sse_m, n_params, res_m, i_on, delta_y, post_y, y_elev, is_spike=False):
        if delta_y < 0.15:
            return False
        pre_y = yb[:i_on]
        y_pre = _median(pre_y)
        pre_scale = max(_mad(pre_y, y_pre), sigma_local, 0.025)
        res_mad = max(_mad(res_m, 0.0), 0.02)
        res_rms = math.sqrt(sse_m / B)
        res_scale = max(res_mad, 0.65 * res_rms, 0.02)
        # Compute both raw R2 and Winsorized R2 (protects against isolated early/restart transients)
        r2_raw = 1.0 - sse_m / sse_0
        w_sse_0 = _winsorized_sse(null_res, max(pre_scale, res_mad))
        w_sse_m = _winsorized_sse(res_m, max(pre_scale, res_mad))
        r2_win = 1.0 - w_sse_m / w_sse_0
        r2 = max(r2_raw, r2_win)
        min_r2 = 0.20 if is_spike else 0.26
        if r2 < min_r2:
            return False
        rho = _lag1_autocorr(res_m)
        rho_pos = max(0.0, min(0.65, rho))
        b_eff = max(6.0, B * (1.0 - rho_pos) / (1.0 + rho_pos))
        ratio_sse = max(sse_0 / max(1e-12, sse_m), w_sse_0 / max(1e-12, w_sse_m))
        delta_k = max(1.0, n_params - 1.0)
        delta_bic = b_eff * math.log(max(1.0, ratio_sse)) - delta_k * math.log(max(b_eff, 4.0))
        if delta_bic < 5.0:
            return False
        # Allow slightly lower pre_scale SNR when recurring regimes inflate pre_mad yet R2 & BIC are strong
        strong_fit = (r2 >= 0.45 and delta_bic >= 12.0)
        min_snr_pre = 1.8 if (strong_fit and not is_spike) else (2.4 if is_spike else 2.5)
        min_snr_res = 1.8 if (strong_fit and not is_spike) else 2.2
        if delta_y / pre_scale < min_snr_pre:
            return False
        if delta_y / res_scale < min_snr_res:
            return False
        if not is_spike:
            if not _has_pre_tail_elevation(i_on, y_pre, pre_scale, delta_y):
                return False
            if _is_returning_high_regime(pre_y, tb[:i_on], post_y, y_elev, y_pre, delta_y, bin_rst[:i_on]):
                return False
        return True

    # Build residuals for step_model and rise_model
    step_ok = False
    step_info = None
    if step_model is not None:
        kind, bic_s, sse_s, si, sj, c0, c1 = step_model
        res_s = []
        t0, t1 = tb[si], tb[sj]
        d = t1 - t0
        for k in range(B):
            if k < si:
                pred = c0
            elif kind == "abrupt" or k >= sj or d <= 1e-9:
                pred = c1
            else:
                pred = c0 + (c1 - c0) * (tb[k] - t0) / d
            res_s.append(yb[k] - pred)
        pre_y = yb[:si]
        plat_y = yb[sj:] if sj < B else yb[si:]
        delta_s = _median(plat_y) - _median(pre_y)
        n_p = 3.0 if kind == "abrupt" else 4.5
        step_ok = _model_passes_gates(sse_s, n_p, res_s, si, delta_s, yb[si:], _median(plat_y), False)
        step_info = (kind, bic_s, sse_s, si, sj, delta_s, res_s)

    rise_ok = False
    rise_info = None
    if rise_model is not None:
        rkind, bic_r, sse_r, ri, rdata = rise_model
        res_r = []
        t0 = tb[ri]
        if rkind == "exp":
            _, _, c0, s = rdata
            for k in range(B):
                res_r.append(yb[k] - (c0 + s * max(0.0, tb[k] - t0)))
            n_p = 3.0
        elif rkind == "lin_v":
            _, _, v0, s = rdata
            for k in range(B):
                res_r.append(yb[k] - math.log(max(1e-6, v0 + s * max(0.0, tb[k] - t0))))
            n_p = 3.0
        elif rkind == "sqrt":
            _, _, c0, s = rdata
            for k in range(B):
                res_r.append(yb[k] - (c0 + s * math.sqrt(max(0.0, tb[k] - t0))))
            n_p = 3.0
        else:
            _, _, rj, c0, s1, s2 = rdata
            t1 = tb[rj]
            d = t1 - t0
            for k in range(B):
                tk = tb[k]
                if tk <= t0:
                    pred = c0
                elif tk <= t1:
                    pred = c0 + s1 * (tk - t0)
                else:
                    pred = c0 + s1 * d + s2 * (tk - t1)
                res_r.append(yb[k] - pred)
            n_p = 5.0
        pre_y = yb[:ri]
        post_y = yb[ri:]
        tail_n = max(2, len(post_y) // 4)
        y_end_rob = _median(post_y[-tail_n:])
        delta_r = y_end_rob - _median(pre_y)
        rise_ok = _model_passes_gates(sse_r, n_p, res_r, ri, delta_r, post_y, y_end_rob, False)
        rise_info = (rkind, bic_r, sse_r, ri, delta_r, res_r)

    spike_ok = False
    if spike_valid is not None:
        bic_sp, sse_sp, sse_sp3, si, sj, h_med, y_pre, res_sp = spike_valid
        spike_ok = _model_passes_gates(sse_sp, 4.0, res_sp, si, h_med, yb[si:sj], y_pre + h_med, True)

    # --- Decision among spike_recovery, step_stable, sustained_rise ---
    # 1. Check if spike_recovery wins
    if spike_ok:
        bic_sp, sse_sp, sse_sp3, si, sj, h_med, y_pre, res_sp = spike_valid
        other_best_sse = 1e30
        if step_ok:
            other_best_sse = min(other_best_sse, step_info[2])
        if rise_ok:
            other_best_sse = min(other_best_sse, rise_info[2])
        # Spike wins if no persistent model is valid, or spike explains data better than step/rise
        if (not step_ok and not rise_ok) or sse_sp <= 1.05 * other_best_sse or sse_sp3 <= 0.85 * other_best_sse:
            onset = _refine_spike_onset(si, sj, tb, yb, t_c, y_c, raw_lo, raw_hi)
            onset = max(ts[0], min(ts[-1], onset))
            return "spike_recovery", round(onset, 6)

    # 2. Decide between sustained_rise and step_stable
    if step_ok or rise_ok:
        if rise_ok and not step_ok:
            winner = "sustained_rise"
        elif step_ok and not rise_ok:
            winner = "step_stable"
        else:
            # Both valid: combine BIC comparison with direct post-onset persistence checks
            kind_s, bic_s, sse_s, si, sj, delta_s, res_s = step_info
            rkind, bic_r, sse_r, ri, delta_r, res_r = rise_info

            # Evaluate continued rise in the second half of post-onset
            t0_ref = tb[ri] if bic_r < bic_s else tb[si]
            i_ref = ri if bic_r < bic_s else si
            post_t = tb[i_ref:]
            post_y = yb[i_ref:]
            post_span = post_t[-1] - post_t[0]
            y_pre_ref = _median(yb[:i_ref])

            # Exclude initial abrupt jump/short ramp: examine t >= t0 + 0.30 * post_span
            t_mid_cut = post_t[0] + 0.30 * post_span
            late_idx = bisect.bisect_left(post_t, t_mid_cut)
            if late_idx > len(post_t) - 3:
                late_idx = max(0, len(post_t) - 3)
            late_t = post_t[late_idx:]
            late_y = post_y[late_idx:]
            slope_late = _theil_sen(late_t, late_y)
            late_span = max(1e-6, late_t[-1] - late_t[0])
            late_gain = slope_late * late_span

            # Compare early/mid/end post-onset quantiles (time-based thirds)
            q_a = [y for t, y in zip(post_t, post_y) if t <= post_t[0] + post_span / 3.0]
            q_b = [y for t, y in zip(post_t, post_y) if post_t[0] + post_span / 3.0 < t <= post_t[0] + 2.0 * post_span / 3.0]
            q_c = [y for t, y in zip(post_t, post_y) if t > post_t[0] + 2.0 * post_span / 3.0]
            if not q_a or not q_b or not q_c:
                m_p = len(post_y)
                q_a = post_y[: max(1, m_p // 3)]
                q_b = post_y[max(1, m_p // 3): max(2, (2 * m_p) // 3)]
                q_c = post_y[max(2, (2 * m_p) // 3):]
            med_a = _median(q_a)
            med_b = _median(q_b)
            med_c = _median(q_c)
            tail_y = post_y[-max(2, len(post_y) // 5):]
            med_end = _median(tail_y)

            total_gain = max(1e-6, med_end - y_pre_ref)
            late_step_gain = med_end - med_b
            late_frac = late_gain / total_gain
            res_sig = max(_mad(res_r, 0.0), _mad(res_s, 0.0), sigma_local, 0.02)

            # Check plateau flatness of step_model
            plat_t = tb[sj:]
            plat_y = yb[sj:]
            plat_slope = _theil_sen(plat_t, plat_y) if len(plat_t) >= 3 else 0.0
            plat_gain = plat_slope * (plat_t[-1] - plat_t[0]) if len(plat_t) >= 2 else 0.0

            # Strong evidence of continued rise through the end
            continued_rise = (
                late_gain >= max(0.11, 1.6 * res_sig)
                and late_frac >= 0.16
                and med_c > med_a + 0.06
                and (med_end >= med_b + 0.05 or late_step_gain >= 0.12 * total_gain)
            )
            # Strong evidence of flat/declining plateau (no continued rise near the end)
            no_late_rise = (
                late_gain <= max(0.06, 0.8 * res_sig)
                and (med_end - med_b) <= max(0.05, 0.7 * res_sig)
            )
            flat_plateau = no_late_rise or (
                plat_gain <= max(0.08, 1.1 * res_sig)
                and late_gain <= max(0.09, 1.2 * res_sig)
                and (med_c - med_b) <= max(0.06, 0.9 * res_sig)
            )

            if flat_plateau and not continued_rise:
                winner = "step_stable"
            elif bic_r < bic_s - 2.0 and not flat_plateau:
                winner = "sustained_rise"
            elif bic_s < bic_r - 2.0 and not continued_rise:
                winner = "step_stable"
            elif continued_rise and not flat_plateau:
                winner = "sustained_rise"
            else:
                winner = "sustained_rise" if bic_r < bic_s else "step_stable"

        if winner == "step_stable":
            kind_s, _, _, si, sj, _, _ = step_info
            if kind_s == "abrupt":
                onset = _refine_abrupt_onset(tb[si], t_c, y_c, t_act)
            else:
                # Ramp-step: onset is start of ramp
                r_idx = raw_lo[si]
                if (tb[sj] - tb[si]) <= 2.5:
                    # Short ramp: local abrupt/ramp midpoint is super close
                    onset = 0.5 * (t_c[r_idx - 1] + t_c[r_idx]) if r_idx > 0 else tb[si]
                else:
                    onset = 0.5 * (t_c[r_idx - 1] + t_c[r_idx]) if r_idx > 0 else tb[si]
            onset = max(ts[0], min(ts[-1], onset))
            return "step_stable", round(onset, 6)
        else:
            rkind, _, sse_r, ri, _, _ = rise_info
            # When two_slope won, prefer best 3-parameter hinge onset unless two_slope cut SSE dramatically
            onset_idx = ri
            if rkind == "two_slope":
                simple_rises = [c for c in rise_candidates if c[0] != "two_slope"]
                if simple_rises:
                    best_simple = min(simple_rises, key=lambda x: x[2])
                    if sse_r > 0.60 * best_simple[2]:
                        onset_idx = best_simple[3]
            onset = tb[onset_idx]
            # Check for a crisp abrupt jump right after onset (e.g., stepped two-stage rise)
            j_end_win = bisect.bisect_right(tb, onset + 8.0)
            if onset_idx >= 4 and j_end_win > onset_idx + 2 and j_end_win + 3 < B:
                pre_med_r = _median(yb[:onset_idx])
                pre_sc_r = max(_mad(yb[:onset_idx], pre_med_r), sigma_local, 0.025)
                best_jmp = None
                for k in range(onset_idx + 1, min(j_end_win, B - 3)):
                    # Segment [onset_idx, k) still flat at pre_med_r, followed by sharp jump at k
                    seg_flat = yb[onset_idx:k]
                    seg_aft = yb[k: min(B, k + 5)]
                    if (
                        len(seg_flat) >= 2
                        and abs(_median(seg_flat) - pre_med_r) <= max(1.0 * pre_sc_r, 0.05)
                        and max(seg_flat) <= pre_med_r + max(2.2 * pre_sc_r, 0.12)
                        and min(seg_aft[:3]) >= pre_med_r + max(3.5 * pre_sc_r, 0.22)
                    ):
                        best_jmp = k
                if best_jmp is not None:
                    onset = _refine_abrupt_onset(tb[best_jmp], t_c, y_c, t_act)
            onset = max(ts[0], min(ts[-1], onset))
            return "sustained_rise", round(onset, 6)

    # Stage 5: No earlier confirmed change -> check Rule C
    if _check_rule_c(t_act, t_c, y_c, is_restart):
        return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for fname in files:
        in_path = os.path.join(in_dir, fname)
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = data["timestamps"]
        vs = data["values"]
        label, onset = classify_series(ts, vs)
        if onset is not None:
            if not math.isfinite(onset):
                onset = ts[0]
            else:
                onset = max(ts[0], min(ts[-1], float(onset)))
        out_obj = {"label": label, "onset_time": onset}
        out_name = fname[:-3] + ".out"
        out_path = os.path.join(out_dir, out_name)
        line = json.dumps(out_obj, separators=(",", ":"), allow_nan=False) + "\n"
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(line)


if __name__ == "__main__":
    main()
