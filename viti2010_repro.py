#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pure-Python Probabilistic Reproduction & Verification of Viti & van Zuylen (2010)
Actuated Signal Control Model
=================================================================================
Implements five self-contained verification experiments:
  - Exp 0 (Closed-Form & Boundary Unit Checks):
      * Vehicle-by-vehicle absorbing Markov chain queue clearance vs. closed-form
        Borel-Tanner PMF (max absolute error < 1e-12).
      * Discrete-time gap-out absorbing chain expected extension vs. continuous-time
        exact expectation E[T] = (exp(a * tau) - 1) / a.
      * Explicit NEMA g_min / passage-timer parallel boundary assertions.
  - Exp 1A (Single-Phase Same-Assumption Numerical Consistency):
      * Exogenous red R = 30 s, normalized arrival rate a_tilde in [0.20, 0.95],
        comparing exact probabilistic recursion against 60,000-cycle Monte Carlo.
      * Explicitly tracks truncation tail mass at q_cap = 160.
  - Exp 1B (Physical Perturbation Sensitivity Stress Tests):
      * Injects (1) 2.0 s start-up lost time or (2) stochastic saturation headway
        jitter (sigma = 0.35 s) into MC to quantify idealized-model sensitivity.
  - Exp 2A (Two-Phase Independent-Convolution Approximation Falsification):
      * Evaluates 5 non-saturated two-phase regimes comparing marginal independent
        convolution against 40,000-cycle truly coupled MC, directly measuring
        cross-cycle overflow-queue / red-duration correlation Corr(Q_O, R).
  - Exp 2B (Two-Phase Qualitative Matrix & Cycle-by-Cycle Overflow Evolution):
      * 6 x 6 demand grid at cycle 25 (q_cap = 200 to avoid truncation artifacts)
        plus 30-cycle E[Q_O] and Std[Q_O] trajectory at (0.5s, 0.3s).
"""

import argparse
import json
import math
import os
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def poisson_pmf_truncated(k_max, lam):
    """Numerically stable Poisson PMF on 0..k_max, folding tail mass (>k_max) into the last bin."""
    k_arr = np.arange(k_max + 1, dtype=np.int64)
    if lam <= 0.0:
        out = np.zeros(k_max + 1, dtype=np.float64)
        out[0] = 1.0
        return out, 0.0
    log_fact = np.array([math.lgamma(int(k) + 1) for k in k_arr], dtype=np.float64)
    pmf = np.exp(k_arr * math.log(lam) - lam - log_fact)
    tail = max(0.0, 1.0 - float(pmf.sum()))
    pmf[-1] += tail
    return pmf, tail


def borel_tanner_pmf(n_arr, m, rho):
    """Closed-form Borel-Tanner PMF for M/D/1 busy-period served vehicles (n >= m)."""
    out = np.zeros_like(n_arr, dtype=np.float64)
    for idx, n in enumerate(n_arr):
        n = int(n)
        if n < m:
            out[idx] = 0.0
            continue
        k = n - m
        if k > 0 and rho > 0:
            log_p = math.log(m) - math.log(n) + k * math.log(n * rho) - n * rho - math.lgamma(k + 1)
        elif k == 0:
            log_p = -n * rho
        else:
            log_p = -1e30
        out[idx] = math.exp(log_p)
    return out


def _load_font(size, bold=False):
    """Cross-platform sans-serif font loader for crisp English figures."""
    candidates = (
        [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_dashed_polyline(draw, pts, fill, width=3, dash=14, gap=8):
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        dx, dy = x2 - x1, y2 - y1
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            continue
        ux, uy = dx / seg_len, dy / seg_len
        pos = 0.0
        while pos < seg_len:
            end = min(pos + dash, seg_len)
            draw.line([(x1 + ux * pos, y1 + uy * pos), (x1 + ux * end, y1 + uy * end)], fill=fill, width=width)
            pos += dash + gap


def _color_ramp_ylgnbu(val, vmin, vmax):
    t = 0.0 if vmax <= vmin else max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
    stops = [(255, 255, 217), (199, 233, 180), (65, 182, 196), (34, 94, 168), (8, 29, 88)]
    idx = min(len(stops) - 2, int(t * (len(stops) - 1)))
    local = t * (len(stops) - 1) - idx
    c0, c1 = stops[idx], stops[idx + 1]
    return tuple(int(c0[k] + (c1[k] - c0[k]) * local) for k in range(3))


def _color_ramp_orrd(val, vmin, vmax):
    t = 0.0 if vmax <= vmin else max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
    stops = [(255, 247, 236), (253, 212, 158), (252, 141, 89), (215, 48, 31), (127, 0, 0)]
    idx = min(len(stops) - 2, int(t * (len(stops) - 1)))
    local = t * (len(stops) - 1) - idx
    c0, c1 = stops[idx], stops[idx + 1]
    return tuple(int(c0[k] + (c1[k] - c0[k]) * local) for k in range(3))


# =============================================================================
# 1. Exact Single-Phase Ideal Actuated Signal Model (Hybrid Two-Stage Grid)
# =============================================================================
class SinglePhaseActuatedExact:
    """
    Exact probabilistic model for an ideal single-phase actuated signal with
    exogenous red duration R, zero start-up lost time, and point detection.

    Hybrid time grid:
      - Queue discharge stage: vehicle-by-vehicle absorbing Markov chain with
        constant saturation headway h_s = 1 / s (e.g., 2.0 s).
      - Free-flow extension stage: discrete dt (e.g., 0.1 s) gap-timer absorbing
        chain enforcing parallel NEMA g_min and g_max truncation.

    Structural boundary:
      - Assumes no premature gap-out occurs before queue clearance (valid under
        ideal zero-error detection). Modeling imperfect presence detection or
        mid-queue dropout requires a full-horizon fine-step state machine.
    """

    def __init__(self, a, s=0.5, g_min=10.0, g_max=60.0, tau=3.0, dt=0.1, q_cap=160):
        self.a = float(a)
        self.s = float(s)
        self.h_s = 1.0 / self.s
        self.g_min = float(g_min)
        self.g_max = float(g_max)
        self.tau = float(tau)
        self.dt = float(dt)
        self.q_cap = int(q_cap)

        self.n_ticks = int(round(self.g_max / self.dt))
        self.t_grid = np.arange(self.n_ticks + 1) * self.dt
        self.min_tick = int(round(self.g_min / self.dt))
        self.tau_ticks = int(round(self.tau / self.dt))
        self.c_max = int(math.floor(self.g_max * self.s + 1e-9))

        self.p_arr_hs, self.p_arr_hs_tail = poisson_pmf_truncated(34, self.a * self.h_s)
        self._build_extension_table()

    def _build_extension_table(self):
        M = self.tau_ticks
        N = self.n_ticks
        p_arr = 1.0 - math.exp(-self.a * self.dt)
        p_no = 1.0 - p_arr

        clear_ticks = sorted(
            set(
                [0]
                + [
                    int(round(k * self.h_s / self.dt))
                    for k in range(1, self.c_max + 1)
                    if k * self.h_s <= self.g_max + 1e-9
                ]
            )
        )
        self.ext_dist = {}

        for tc in clear_ticks:
            g_pmf = np.zeros(N + 1, dtype=np.float64)
            if tc >= N:
                g_pmf[N] = 1.0
                self.ext_dist[tc] = g_pmf
                continue

            state = np.zeros(M + 1, dtype=np.float64)
            state[0] = 1.0
            for t in range(tc + 1, N + 1):
                nxt = np.zeros(M + 1, dtype=np.float64)
                nxt[0] = state.sum() * p_arr
                if M > 1:
                    nxt[1:M] = state[0 : M - 1] * p_no
                if M >= 1:
                    nxt[M] = (state[M - 1] + state[M]) * p_no
                if t >= self.min_tick:
                    g_pmf[t] += nxt[M]
                    nxt[M] = 0.0
                state = nxt

            g_pmf[N] += state.sum()
            self.ext_dist[tc] = g_pmf

    def cycle_step(self, p_q_prev, r_dist):
        if isinstance(r_dist, (int, float)):
            r_dict = {float(r_dist): 1.0}
        else:
            r_dict = r_dist

        q_idx = np.arange(self.q_cap + 1)
        p_ar = np.zeros(self.q_cap + 1, dtype=np.float64)
        for r_val, r_prob in r_dict.items():
            if r_prob <= 0:
                continue
            pmf, _ = poisson_pmf_truncated(self.q_cap, self.a * r_val)
            p_ar += r_prob * pmf

        conv = np.convolve(p_q_prev, p_ar)
        p_q0 = np.zeros(self.q_cap + 1, dtype=np.float64)
        p_q0[: self.q_cap] = conv[: self.q_cap]
        p_q0[self.q_cap] = conv[self.q_cap :].sum()
        trunc_mass = float(conv[self.q_cap + 1 :].sum())

        p_clear = {0: float(p_q0[0])}
        q_state = p_q0.copy()
        q_state[0] = 0.0

        for k in range(1, self.c_max + 1):
            shifted = q_state[1:]
            nxt_conv = np.convolve(shifted, self.p_arr_hs)
            nxt = np.zeros(self.q_cap + 1, dtype=np.float64)
            nxt[: self.q_cap] = nxt_conv[: self.q_cap]
            nxt[self.q_cap] = nxt_conv[self.q_cap :].sum()
            trunc_mass = max(trunc_mass, float(nxt_conv[self.q_cap + 1 :].sum()))

            tc = min(self.n_ticks, int(round(k * self.h_s / self.dt)))
            p_clear[tc] = p_clear.get(tc, 0.0) + float(nxt[0])
            nxt[0] = 0.0
            q_state = nxt

        p_q_next = np.zeros(self.q_cap + 1, dtype=np.float64)
        p_overflow_pos = float(q_state.sum())
        p_q_next[1:] = q_state[1:]
        p_q_next[0] = max(0.0, 1.0 - p_overflow_pos)

        p_g_tot = np.zeros(self.n_ticks + 1, dtype=np.float64)
        for tc, prob in p_clear.items():
            if prob > 0:
                p_g_tot += prob * self.ext_dist[tc]
        p_g_tot[self.n_ticks] += p_overflow_pos

        p_g_tot /= p_g_tot.sum()
        p_q_next /= p_q_next.sum()

        mean_g = float(np.dot(self.t_grid, p_g_tot))
        var_g = float(np.dot((self.t_grid - mean_g) ** 2, p_g_tot))
        mean_qo = float(np.dot(q_idx, p_q_next))
        var_qo = float(np.dot((q_idx - mean_qo) ** 2, p_q_next))

        info = {
            "mean_g": mean_g,
            "std_g": math.sqrt(max(0.0, var_g)),
            "p_max_out": float(p_g_tot[self.n_ticks]),
            "p_min_green": float(p_g_tot[self.min_tick]),
            "mean_qo": mean_qo,
            "std_qo": math.sqrt(max(0.0, var_qo)),
            "p_split_failure": p_overflow_pos,
            "tail_q_cap": float(p_q_next[-1]),
            "max_conv_trunc": trunc_mass,
        }
        return p_g_tot, p_q_next, info

    def solve_steady_state(self, r_val, max_cycles=500, tol=1e-9):
        p_q = np.zeros(self.q_cap + 1, dtype=np.float64)
        p_q[0] = 1.0
        for cyc in range(1, max_cycles + 1):
            p_g, p_q_new, info = self.cycle_step(p_q, r_val)
            diff = float(np.abs(p_q_new - p_q).sum())
            info["cycle"] = cyc
            info["l1_diff"] = diff
            p_q = p_q_new
            if diff < tol and cyc >= 5:
                break
        return p_g, p_q, info


# =============================================================================
# 2. Exp 0: Closed-Form Analytical Checks & NEMA Boundary Assertions
# =============================================================================
def run_experiment_0_closed_form_checks():
    checks = {"borel_tanner": [], "gap_out_closed_form": [], "nema_boundary_assertions": []}

    # (1) Queue clearance PMF vs. closed-form Borel-Tanner distribution
    for m, rho in [(1, 0.3), (5, 0.6), (10, 0.75)]:
        s = 0.5
        a = rho * s
        model = SinglePhaseActuatedExact(a=a, s=s, g_min=0.0, g_max=200.0, tau=3.0, dt=0.1, q_cap=220)
        p_q0 = np.zeros(model.q_cap + 1)
        p_q0[m] = 1.0
        q_state = p_q0.copy()
        q_state[0] = 0.0
        chain_pmf = np.zeros(101)
        for k in range(1, 101):
            shifted = q_state[1:]
            nxt_conv = np.convolve(shifted, model.p_arr_hs)
            nxt = np.zeros(model.q_cap + 1)
            nxt[: model.q_cap] = nxt_conv[: model.q_cap]
            nxt[model.q_cap] = nxt_conv[model.q_cap :].sum()
            chain_pmf[k] = nxt[0]
            nxt[0] = 0.0
            q_state = nxt
        bt_pmf = borel_tanner_pmf(np.arange(101), m, rho)
        max_err = float(np.max(np.abs(chain_pmf[m:] - bt_pmf[m:])))
        checks["borel_tanner"].append(
            {"m": m, "rho": rho, "max_abs_err": max_err, "pass": bool(max_err < 1e-12)}
        )

    # (2) Discrete gap-out chain expectation vs. continuous-time closed form E[T] = (exp(a*tau) - 1)/a
    for a_vph, tau in [(240, 3.0), (480, 3.0), (720, 3.0), (480, 2.0)]:
        a = a_vph / 3600.0
        exact_closed = (math.exp(a * tau) - 1.0) / a
        m_dt01 = SinglePhaseActuatedExact(a=a, s=0.5, g_min=0.0, g_max=180.0, tau=tau, dt=0.1, q_cap=40)
        e_dt01 = float(np.dot(m_dt01.t_grid, m_dt01.ext_dist[0]))
        m_dt002 = SinglePhaseActuatedExact(a=a, s=0.5, g_min=0.0, g_max=180.0, tau=tau, dt=0.02, q_cap=40)
        e_dt002 = float(np.dot(m_dt002.t_grid, m_dt002.ext_dist[0]))
        checks["gap_out_closed_form"].append(
            {
                "a_vph": a_vph,
                "tau": tau,
                "closed_form_E_T": round(exact_closed, 4),
                "chain_dt01_E_T": round(e_dt01, 4),
                "err_dt01_s": round(e_dt01 - exact_closed, 4),
                "chain_dt002_E_T": round(e_dt002, 4),
                "err_dt002_s": round(e_dt002 - exact_closed, 4),
            }
        )

    # (3) Explicit NEMA Minimum Green & Passage Timer parallel boundary assertions
    m_zero = SinglePhaseActuatedExact(a=0.0, s=0.5, g_min=10.0, g_max=60.0, tau=3.0, dt=0.1, q_cap=20)
    p_at_gmin = float(m_zero.ext_dist[0][m_zero.min_tick])
    checks["nema_boundary_assertions"].append(
        {
            "case": "Q_0=0, zero arrivals (a=0, g_min=10s, tau=3s) -> terminates at t=10.0s with prob 1",
            "expected": 1.0,
            "observed": p_at_gmin,
            "pass": bool(abs(p_at_gmin - 1.0) < 1e-12),
        }
    )

    M = 30
    min_tick = 100
    N = 600
    u = 0
    term_t = None
    for t in range(1, N + 1):
        arr = t == 90  # single arrival at t = 9.0 s (g_min - 1 s)
        u = 0 if arr else min(M, u + 1)
        if t >= min_tick and u == M:
            term_t = t * 0.1
            break
    checks["nema_boundary_assertions"].append(
        {
            "case": "Single arrival at t=9.0s (g_min-1s), none after (g_min=10s, tau=3s) -> terminates at t=12.0s",
            "expected": 12.0,
            "observed": term_t,
            "pass": bool(abs(term_t - 12.0) < 1e-9),
        }
    )
    return checks


# =============================================================================
# 3. Single-Phase Monte Carlo (Same-Assumption Validation & Perturbation Tests)
# =============================================================================
def simulate_single_phase_mc(
    a,
    s=0.5,
    r_val=30.0,
    g_min=10.0,
    g_max=60.0,
    tau=3.0,
    n_cycles=60000,
    warmup=3000,
    seed=42,
    startup_loss=0.0,
    headway_std=0.0,
):
    """
    Microscopic event simulation for a single actuated phase:
      - startup_loss=0, headway_std=0: matches exact model assumptions (implementation check).
      - startup_loss>0 or headway_std>0: breaks idealized assumptions to test sensitivity.
    """
    rng = np.random.default_rng(seed)
    h_s = 1.0 / s
    total_cycles = n_cycles + warmup

    greens = np.empty(n_cycles, dtype=np.float64)
    queues = np.empty(n_cycles, dtype=np.int32)
    q_o = 0
    ar_all = rng.poisson(a * r_val, size=total_cycles)

    for cyc in range(total_cycles):
        q = q_o + int(ar_all[cyc])
        t = 0.0
        if q > 0:
            if startup_loss > 0.0:
                t += startup_loss
                q += int(rng.poisson(a * startup_loss))
            if headway_std <= 0.0 and startup_loss <= 0.0:
                c_max = int(math.floor(g_max * s + 1e-9))
                served = 0
                while q > 0 and served < c_max:
                    served += 1
                    q = q - 1 + int(rng.poisson(a * h_s))
                t = served * h_s
            else:
                while q > 0:
                    hs_i = h_s if headway_std <= 0.0 else max(0.8, float(rng.normal(h_s, headway_std)))
                    if t + hs_i > g_max + 1e-9:
                        break
                    t += hs_i
                    q = q - 1 + int(rng.poisson(a * hs_i))

            if q > 0:
                if cyc >= warmup:
                    idx = cyc - warmup
                    greens[idx] = g_max
                    queues[idx] = q
                q_o = q
                continue

        q_o = 0
        if t >= g_max:
            g_tot = g_max
        else:
            last_car = t
            while True:
                gap = rng.exponential(1.0 / a) if a > 0 else 1e9
                next_car = last_car + gap
                gap_out_time = max(g_min, last_car + tau)
                if next_car >= gap_out_time:
                    g_tot = min(g_max, gap_out_time)
                    break
                if next_car >= g_max:
                    g_tot = g_max
                    break
                last_car = next_car

        if cyc >= warmup:
            idx = cyc - warmup
            greens[idx] = g_tot
            queues[idx] = q_o

    return {
        "greens": greens,
        "queues": queues,
        "mean_g": float(greens.mean()),
        "std_g": float(greens.std(ddof=1)),
        "p_max_out": float(np.mean(greens >= g_max - 1e-6)),
        "mean_qo": float(queues.mean()),
        "std_qo": float(queues.std(ddof=1)),
        "p_split_failure": float(np.mean(queues > 0)),
    }


# =============================================================================
# 4. Two-Phase Independent Convolution vs. Truly Coupled Monte Carlo
# =============================================================================
def run_two_phase_independent(
    a_ab, a_cd, s=0.5, g_min=10.0, g_max=60.0, tl=12.0, tau=3.0, r_ab_init=30.0, n_cycles=40, dt=0.2, q_cap=200
):
    """
    Viti (2010) marginal independent-convolution recursion for a two-phase
    intersection (neglecting cross-cycle correlation between Q_O^AB(k-1) and r_AB(k)).
    """
    m_ab = SinglePhaseActuatedExact(a_ab, s=s, g_min=g_min, g_max=g_max, tau=tau, dt=dt, q_cap=q_cap)
    m_cd = SinglePhaseActuatedExact(a_cd, s=s, g_min=g_min, g_max=g_max, tau=tau, dt=dt, q_cap=q_cap)

    pq_ab = np.zeros(q_cap + 1)
    pq_ab[0] = 1.0
    pq_cd = np.zeros(q_cap + 1)
    pq_cd[0] = 1.0
    r_ab_dist = {r_ab_init: 1.0}
    elapsed_mean = 0.0
    trace = []

    for cyc in range(1, n_cycles + 1):
        pg_ab, pq_ab, info_ab = m_ab.cycle_step(pq_ab, r_ab_dist)
        r_cd_dist = {round(m_ab.t_grid[i] + tl, 2): float(pg_ab[i]) for i in range(len(pg_ab)) if pg_ab[i] > 1e-10}
        pg_cd, pq_cd, info_cd = m_cd.cycle_step(pq_cd, r_cd_dist)
        r_ab_dist = {round(m_cd.t_grid[i] + tl, 2): float(pg_cd[i]) for i in range(len(pg_cd)) if pg_cd[i] > 1e-10}

        elapsed_mean += info_ab["mean_g"] + info_cd["mean_g"] + tl
        trace.append(
            {
                "cycle": cyc,
                "elapsed_mean_s": round(elapsed_mean, 1),
                "mean_g_ab": info_ab["mean_g"],
                "std_g_ab": info_ab["std_g"],
                "mean_qo_ab": info_ab["mean_qo"],
                "std_qo_ab": info_ab["std_qo"],
                "p_sf_ab": info_ab["p_split_failure"],
                "tail_ab": info_ab["tail_q_cap"],
                "mean_g_cd": info_cd["mean_g"],
                "std_g_cd": info_cd["std_g"],
                "mean_qo_cd": info_cd["mean_qo"],
                "std_qo_cd": info_cd["std_qo"],
                "p_sf_cd": info_cd["p_split_failure"],
            }
        )
    return info_ab, info_cd, trace


def simulate_two_phase_mc_coupled(
    a_ab, a_cd, s=0.5, g_min=10.0, g_max=60.0, tl=12.0, tau=3.0, n_cycles=40000, warmup=3000, seed=2026
):
    """Truly coupled two-phase Monte Carlo preserving pathwise cross-cycle correlation."""
    rng = np.random.default_rng(seed)
    h_s = 1.0 / s
    c_max = int(math.floor(g_max * s + 1e-9))

    def step_phase(a, q_prev, r_dur):
        q = q_prev + int(rng.poisson(a * r_dur))
        t = 0.0
        if q > 0:
            served = 0
            while q > 0 and served < c_max:
                served += 1
                q = q - 1 + int(rng.poisson(a * h_s))
            t = served * h_s
            if q > 0:
                return g_max, q
        last_car = t
        while True:
            gap = rng.exponential(1.0 / a) if a > 0 else 1e9
            next_car = last_car + gap
            go_t = max(g_min, last_car + tau)
            if next_car >= go_t:
                return min(g_max, go_t), 0
            if next_car >= g_max:
                return g_max, 0
            last_car = next_car

    g_ab_arr = np.empty(n_cycles)
    q_ab_arr = np.empty(n_cycles, dtype=np.int32)
    g_cd_arr = np.empty(n_cycles)
    q_cd_arr = np.empty(n_cycles, dtype=np.int32)
    q_ab = 0
    q_cd = 0
    r_ab = 30.0
    for cyc in range(n_cycles + warmup):
        gab, q_ab = step_phase(a_ab, q_ab, r_ab)
        r_cd = gab + tl
        gcd, q_cd = step_phase(a_cd, q_cd, r_cd)
        r_ab = gcd + tl
        if cyc >= warmup:
            idx = cyc - warmup
            g_ab_arr[idx] = gab
            q_ab_arr[idx] = q_ab
            g_cd_arr[idx] = gcd
            q_cd_arr[idx] = q_cd

    corr_qr = (
        float(np.corrcoef(q_ab_arr[:-1], g_cd_arr[:-1] + tl)[0, 1])
        if q_ab_arr[:-1].std() > 1e-9 and g_cd_arr[:-1].std() > 1e-9
        else 0.0
    )
    return {
        "mean_g_ab": float(g_ab_arr.mean()),
        "std_g_ab": float(g_ab_arr.std(ddof=1)),
        "mean_qo_ab": float(q_ab_arr.mean()),
        "p_sf_ab": float(np.mean(q_ab_arr > 0)),
        "mean_g_cd": float(g_cd_arr.mean()),
        "std_g_cd": float(g_cd_arr.std(ddof=1)),
        "mean_qo_cd": float(q_cd_arr.mean()),
        "p_sf_cd": float(np.mean(q_cd_arr > 0)),
        "corr_qo_r": round(corr_qr, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Reproduce and verify Viti & van Zuylen (2010) actuated signal model")
    parser.add_argument(
        "--out-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
        help="Directory to write JSON results and PNG figures (default: ./outputs)",
    )
    args = parser.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    out = {
        "meta": {
            "version": "1.0.0",
            "seeds": {"exp1a": "100+int(a_tilde*100)", "exp1b": 501, "exp2a": 2026},
        }
    }

    # -------------------------------------------------------------------------
    # Exp 0: Closed-Form Analytical Verification & NEMA Boundary Assertions
    # -------------------------------------------------------------------------
    print("=== Exp 0: Closed-Form Verification & NEMA Boundary Assertions ===")
    exp0 = run_experiment_0_closed_form_checks()
    out["exp0_closed_form"] = exp0
    for r in exp0["borel_tanner"]:
        print(f"  [Borel-Tanner] m={r['m']:2d}, rho={r['rho']:.2f} -> max|dPMF| = {r['max_abs_err']:.2e} (PASS={r['pass']})")
    for r in exp0["gap_out_closed_form"]:
        print(
            f"  [Gap-out E[T]] a={r['a_vph']} vph, tau={r['tau']}s -> exact={r['closed_form_E_T']:.4f}s | "
            f"dt=0.1s: {r['chain_dt01_E_T']:.4f}s (err={r['err_dt01_s']:+.4f}s) | "
            f"dt=0.02s: {r['chain_dt002_E_T']:.4f}s (err={r['err_dt002_s']:+.4f}s)"
        )
    for r in exp0["nema_boundary_assertions"]:
        print(f"  [NEMA Assert] {r['case']} -> obs={r['observed']} (PASS={r['pass']})")
        assert r["pass"], f"NEMA assertion failed: {r['case']}"

    # -------------------------------------------------------------------------
    # Exp 1A: Single-Phase Exogenous-Red Exact vs. 60,000-Cycle MC Consistency
    # -------------------------------------------------------------------------
    s = 0.5
    R = 30.0
    g_min = 10.0
    g_max = 60.0
    tau = 3.0
    a_tilde_list = [0.20, 0.40, 0.60, 0.75, 0.85, 0.90, 0.95]
    exp1a_rows = []
    saved_dists = {}
    print("\n=== Exp 1A: Single-Phase Consistency (Exact vs. 60,000-Cycle MC) ===")
    for at in a_tilde_list:
        a = at * (s * g_max) / (R + g_max)
        ta0 = time.time()
        model = SinglePhaseActuatedExact(a=a, s=s, g_min=g_min, g_max=g_max, tau=tau, dt=0.1, q_cap=160)
        pg, pq, info_ex = model.solve_steady_state(R, max_cycles=500, tol=1e-9)
        t_ex = time.time() - ta0

        mc = simulate_single_phase_mc(
            a=a, s=s, r_val=R, g_min=g_min, g_max=g_max, tau=tau, n_cycles=60000, warmup=3000, seed=100 + int(at * 100)
        )
        cdf_ex = np.cumsum(pg)
        mc_cdf = np.searchsorted(np.sort(mc["greens"]), model.t_grid + 1e-6, side="right") / len(mc["greens"])
        ks_green = float(np.max(np.abs(cdf_ex - mc_cdf)))
        mc_q_hist = np.bincount(np.minimum(mc["queues"], model.q_cap), minlength=model.q_cap + 1) / len(mc["queues"])
        tv_queue = 0.5 * float(np.sum(np.abs(pq - mc_q_hist)))

        row = {
            "a_tilde": at,
            "a_veh_h": round(a * 3600, 1),
            "ex_mean_g": round(info_ex["mean_g"], 3),
            "mc_mean_g": round(mc["mean_g"], 3),
            "err_mean_g": round(info_ex["mean_g"] - mc["mean_g"], 3),
            "ex_std_g": round(info_ex["std_g"], 3),
            "mc_std_g": round(mc["std_g"], 3),
            "ex_mean_qo": round(info_ex["mean_qo"], 3),
            "mc_mean_qo": round(mc["mean_qo"], 3),
            "ex_p_sf": round(info_ex["p_split_failure"], 4),
            "mc_p_sf": round(mc["p_split_failure"], 4),
            "ks_green": round(ks_green, 4),
            "tv_queue": round(tv_queue, 4),
            "tail_q_cap": info_ex["tail_q_cap"],
            "cycles_conv": info_ex["cycle"],
            "t_exact_s": round(t_ex, 3),
        }
        exp1a_rows.append(row)
        print(
            f"  a_tilde={at:.2f} | E[g]={row['ex_mean_g']:6.3f}/{row['mc_mean_g']:6.3f} (err={row['err_mean_g']:+.3f}s) | "
            f"E[Qo]={row['ex_mean_qo']:5.3f}/{row['mc_mean_qo']:5.3f} | "
            f"SF={row['ex_p_sf']*100:5.2f}%/{row['mc_p_sf']*100:5.2f}% | "
            f"KS={ks_green:.4f}, tail(q=160)={info_ex['tail_q_cap']:.2e}"
        )

        if at in (0.40, 0.75, 0.90, 0.95):
            saved_dists[at] = {
                "t_grid": model.t_grid,
                "pg": pg,
                "pq": pq,
                "cdf_ex": cdf_ex,
                "mc_cdf": mc_cdf,
                "mc_q_hist": mc_q_hist,
            }
    out["exp1a_single_phase"] = exp1a_rows

    # -------------------------------------------------------------------------
    # Exp 1B: Physical Perturbation Stress Tests (a_tilde = 0.75 & 0.90)
    # -------------------------------------------------------------------------
    print("\n=== Exp 1B: Physical Perturbation Stress Tests ===")
    exp1b_rows = []
    for at in [0.75, 0.90]:
        a = at * (s * g_max) / (R + g_max)
        base_model = SinglePhaseActuatedExact(a=a, s=s, g_min=g_min, g_max=g_max, tau=tau, dt=0.1, q_cap=160)
        pg_b, _, info_b = base_model.solve_steady_state(R, max_cycles=500, tol=1e-9)
        cdf_b = np.cumsum(pg_b)

        for label, sl, hs_sd in [
            ("Baseline same-assumption MC (sanity check)", 0.0, 0.0),
            ("Perturbation 1: +2.0 s start-up lost time", 2.0, 0.0),
            ("Perturbation 2: stochastic headway jitter (sigma=0.35s)", 0.0, 0.35),
        ]:
            mc_p = simulate_single_phase_mc(
                a=a,
                s=s,
                r_val=R,
                g_min=g_min,
                g_max=g_max,
                tau=tau,
                n_cycles=30000,
                warmup=2000,
                seed=501,
                startup_loss=sl,
                headway_std=hs_sd,
            )
            mc_cdf = np.searchsorted(np.sort(mc_p["greens"]), base_model.t_grid + 1e-6, side="right") / len(mc_p["greens"])
            ks_p = float(np.max(np.abs(cdf_b - mc_cdf)))
            r_p = {
                "a_tilde": at,
                "case": label,
                "base_E_g": round(info_b["mean_g"], 3),
                "mc_E_g": round(mc_p["mean_g"], 3),
                "delta_E_g": round(mc_p["mean_g"] - info_b["mean_g"], 3),
                "base_SF": round(info_b["p_split_failure"], 4),
                "mc_SF": round(mc_p["p_split_failure"], 4),
                "ks_vs_base": round(ks_p, 4),
            }
            exp1b_rows.append(r_p)
            print(
                f"  a_tilde={at:.2f} | {label:55s} | dE[g]={r_p['delta_E_g']:+6.3f}s | "
                f"SF={r_p['base_SF']*100:5.2f}% -> {r_p['mc_SF']*100:5.2f}% | KS={ks_p:.4f}"
            )
    out["exp1b_perturbation"] = exp1b_rows

    # -------------------------------------------------------------------------
    # Exp 2A: Two-Phase Independent-Convolution Falsification
    # -------------------------------------------------------------------------
    print("\n=== Exp 2A: Two-Phase Independence Approximation Falsification ===")
    exp2a_rows = []
    two_phase_cases = [(0.20, 0.20), (0.30, 0.20), (0.40, 0.30), (0.50, 0.20), (0.40, 0.40)]
    for r_ab, r_cd in two_phase_cases:
        a_ab = r_ab * s
        a_cd = r_cd * s
        iab, _, _ = run_two_phase_independent(
            a_ab, a_cd, s=s, g_min=g_min, g_max=g_max, tl=12.0, tau=tau, r_ab_init=30.0, n_cycles=80, dt=0.2, q_cap=160
        )
        mc2 = simulate_two_phase_mc_coupled(
            a_ab, a_cd, s=s, g_min=g_min, g_max=g_max, tl=12.0, tau=tau, n_cycles=40000, warmup=3000, seed=2026
        )
        row2 = {
            "pair": f"({r_ab:.1f}s, {r_cd:.1f}s)",
            "y_sum": round(r_ab + r_cd, 2),
            "ind_g_ab": round(iab["mean_g"], 2),
            "mc_g_ab": round(mc2["mean_g_ab"], 2),
            "err_g_ab": round(iab["mean_g"] - mc2["mean_g_ab"], 2),
            "ind_std_ab": round(iab["std_g"], 2),
            "mc_std_ab": round(mc2["std_g_ab"], 2),
            "ind_qo_ab": round(iab["mean_qo"], 3),
            "mc_qo_ab": round(mc2["mean_qo_ab"], 3),
            "ind_sf_ab": round(iab["p_split_failure"], 4),
            "mc_sf_ab": round(mc2["p_sf_ab"], 4),
            "corr_qo_r": mc2["corr_qo_r"],
        }
        exp2a_rows.append(row2)
        print(
            f"  {row2['pair']} (sum_y={row2['y_sum']:.2f}) | E[g_AB]={row2['ind_g_ab']:5.2f} vs {row2['mc_g_ab']:5.2f} "
            f"(err={row2['err_g_ab']:+.2f}s) | Std={row2['ind_std_ab']:5.2f} vs {row2['mc_std_ab']:5.2f} | "
            f"E[Qo]={row2['ind_qo_ab']:.3f} vs {row2['mc_qo_ab']:.3f} | "
            f"SF={row2['ind_sf_ab']*100:5.2f}% vs {row2['mc_sf_ab']*100:5.2f}% | Corr(Qo,R)={row2['corr_qo_r']:+.4f}"
        )
    out["exp2a_two_phase_falsification"] = exp2a_rows

    # -------------------------------------------------------------------------
    # Exp 2B: Two-Phase 6x6 Qualitative Grid (q_cap=200) & Overflow Trajectory
    # -------------------------------------------------------------------------
    grid_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    mat_g_ab = np.zeros((6, 6))
    mat_qo_ab = np.zeros((6, 6))
    mat_tail_ab = np.zeros((6, 6))
    for i, r_ab in enumerate(grid_ratios):
        for j, r_cd in enumerate(grid_ratios):
            iab, _, _ = run_two_phase_independent(
                r_ab * s, r_cd * s, s=s, g_min=g_min, g_max=g_max, tl=12.0, tau=tau, r_ab_init=30.0, n_cycles=25, dt=0.5, q_cap=200
            )
            mat_g_ab[i, j] = iab["mean_g"]
            mat_qo_ab[i, j] = iab["mean_qo"]
            mat_tail_ab[i, j] = iab["tail_q_cap"]

    _, _, trace_f6 = run_two_phase_independent(
        0.5 * s, 0.3 * s, s=s, g_min=g_min, g_max=g_max, tl=12.0, tau=tau, r_ab_init=30.0, n_cycles=30, dt=0.2, q_cap=200
    )
    out["exp2b_grid"] = {
        "ratios": grid_ratios,
        "n_cycles": 25,
        "q_cap": 200,
        "max_tail_prob": float(mat_tail_ab.max()),
        "mat_g_ab": np.round(mat_g_ab, 2).tolist(),
        "mat_qo_ab": np.round(mat_qo_ab, 2).tolist(),
        "trace_f6_05_03": trace_f6,
    }
    print(f"\n=== Exp 2B: Two-Phase 25-Cycle Grid (q_cap=200) max tail prob = {mat_tail_ab.max():.2e} ===")

    with open(os.path.join(out_dir, "viti2010_repro_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # =========================================================================
    # 5. Render 3 Publication-Style English Verification Figures
    # =========================================================================
    f_suptitle = _load_font(26, bold=True)
    f_title = _load_font(20, bold=True)
    f_label = _load_font(18, bold=False)
    f_tick = _load_font(15, bold=False)
    f_legend = _load_font(15, bold=False)
    f_cell = _load_font(16, bold=True)

    # --- Figure 1: Single-Phase Green Duration CDF Validation (2x2) ---
    W1, H1 = 1800, 1340
    img1 = Image.new("RGB", (W1, H1), (255, 255, 255))
    dr1 = ImageDraw.Draw(img1)
    dr1.text(
        (W1 // 2, 34),
        "Figure 1. Single-Phase Actuated Green Duration CDF Validation (Exact Model vs. 60,000-Cycle MC)",
        fill=(31, 78, 121),
        font=f_suptitle,
        anchor="mm",
    )

    boxes1 = [(110, 115, 860, 595), (980, 115, 1730, 595), (110, 765, 860, 1245), (980, 765, 1730, 1245)]
    for box, at in zip(boxes1, [0.40, 0.75, 0.90, 0.95]):
        x0, y0, x1, y1 = box
        d = saved_dists[at]
        ks_val = float(np.max(np.abs(d["cdf_ex"] - d["mc_cdf"])))
        dr1.rectangle([x0, y0, x1, y1], outline=(70, 85, 105), width=2)
        dr1.text(
            ((x0 + x1) // 2, y0 - 24),
            f"Normalized arrival rate a_tilde = {at:.2f} (KS = {ks_val:.4f})",
            fill=(30, 41, 59),
            font=f_title,
            anchor="mm",
        )
        for xv in [10, 20, 30, 40, 50, 60]:
            px = x0 + (xv - 8.0) / 54.0 * (x1 - x0)
            dr1.line([(px, y0), (px, y1)], fill=(230, 235, 240), width=1)
            dr1.text((px, y1 + 18), str(xv), fill=(60, 70, 85), font=f_tick, anchor="mm")
        for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            py = y1 - yv * (y1 - y0)
            dr1.line([(x0, py), (x1, py)], fill=(230, 235, 240), width=1)
            dr1.text((x0 - 14, py), f"{yv:.1f}", fill=(60, 70, 85), font=f_tick, anchor="rm")
        dr1.text(((x0 + x1) // 2, y1 + 42), "Green duration g (s)", fill=(30, 41, 59), font=f_label, anchor="mm")
        dr1.text((x0 - 58, (y0 + y1) // 2), "CDF", fill=(30, 41, 59), font=f_label, anchor="mm")
        pts_ex = [(x0 + (t - 8.0) / 54.0 * (x1 - x0), y1 - c * (y1 - y0)) for t, c in zip(d["t_grid"], d["cdf_ex"]) if t >= 8.0]
        pts_mc = [(x0 + (t - 8.0) / 54.0 * (x1 - x0), y1 - c * (y1 - y0)) for t, c in zip(d["t_grid"], d["mc_cdf"]) if t >= 8.0]
        dr1.line(pts_ex, fill=(31, 78, 121), width=4)
        _draw_dashed_polyline(dr1, pts_mc[::2], fill=(217, 83, 79), width=3, dash=12, gap=8)
        lx, ly = x1 - 280, y1 - 86
        dr1.rectangle([lx, ly, x1 - 12, y1 - 12], fill=(255, 255, 255), outline=(180, 190, 200), width=1)
        dr1.line([(lx + 12, ly + 22), (lx + 52, ly + 22)], fill=(31, 78, 121), width=4)
        dr1.text((lx + 62, ly + 22), "Exact analytical CDF", fill=(30, 41, 59), font=f_legend, anchor="lm")
        _draw_dashed_polyline(dr1, [(lx + 12, ly + 52), (lx + 52, ly + 52)], fill=(217, 83, 79), width=3, dash=10, gap=6)
        dr1.text((lx + 62, ly + 52), "Monte Carlo (60k cycles)", fill=(30, 41, 59), font=f_legend, anchor="lm")
    img1.save(os.path.join(out_dir, "fig1_green_cdf_validation.png"))

    # --- Figure 2: Single-Phase Steady-State Moments & Overflow Queue PMF ---
    W2, H2 = 2100, 720
    img2 = Image.new("RGB", (W2, H2), (255, 255, 255))
    dr2 = ImageDraw.Draw(img2)
    dr2.text(
        (W2 // 2, 34),
        "Figure 2. Single-Phase Steady-State Metrics Validation and Overflow Queue PMF (a_tilde = 0.95)",
        fill=(31, 78, 121),
        font=f_suptitle,
        anchor="mm",
    )

    # (a) E[g] & Std[g]
    bx0, by0, bx1, by1 = 115, 110, 655, 620
    dr2.rectangle([bx0, by0, bx1, by1], outline=(70, 85, 105), width=2)
    dr2.text(((bx0 + bx1) // 2, by0 - 24), "(a) Mean E[g] and Std[g]", fill=(30, 41, 59), font=f_title, anchor="mm")
    for xv in [0.2, 0.4, 0.6, 0.8, 0.95]:
        px = bx0 + (xv - 0.15) / 0.85 * (bx1 - bx0)
        dr2.line([(px, by0), (px, by1)], fill=(230, 235, 240), width=1)
        dr2.text((px, by1 + 18), f"{xv:.2f}", fill=(60, 70, 85), font=f_tick, anchor="mm")
    for yv in [0, 15, 30, 45, 60]:
        py = by1 - yv / 60.0 * (by1 - by0)
        dr2.line([(bx0, py), (bx1, py)], fill=(230, 235, 240), width=1)
        dr2.text((bx0 - 12, py), str(yv), fill=(60, 70, 85), font=f_tick, anchor="rm")
    dr2.text(((bx0 + bx1) // 2, by1 + 48), "Normalized arrival rate a_tilde", fill=(30, 41, 59), font=f_label, anchor="mm")
    dr2.text((bx0 - 72, (by0 + by1) // 2), "Time (s)", fill=(30, 41, 59), font=f_label, anchor="mm")

    def _pa(x, y):
        return (bx0 + (x - 0.15) / 0.85 * (bx1 - bx0), by1 - y / 60.0 * (by1 - by0))

    dr2.line([_pa(r["a_tilde"], r["ex_mean_g"]) for r in exp1a_rows], fill=(31, 78, 121), width=4)
    _draw_dashed_polyline(dr2, [_pa(r["a_tilde"], r["mc_mean_g"]) for r in exp1a_rows], fill=(217, 83, 79), width=3)
    dr2.line([_pa(r["a_tilde"], r["ex_std_g"]) for r in exp1a_rows], fill=(15, 118, 110), width=3)
    _draw_dashed_polyline(dr2, [_pa(r["a_tilde"], r["mc_std_g"]) for r in exp1a_rows], fill=(230, 126, 34), width=3)
    lx, ly = bx0 + 16, by0 + 14
    dr2.rectangle([lx, ly, lx + 205, ly + 124], fill=(255, 255, 255), outline=(180, 190, 200), width=1)
    for idx_l, (col, dashed, txt) in enumerate(
        [
            ((31, 78, 121), False, "Exact E[g]"),
            ((217, 83, 79), True, "MC E[g]"),
            ((15, 118, 110), False, "Exact Std[g]"),
            ((230, 126, 34), True, "MC Std[g]"),
        ]
    ):
        yy = ly + 18 + idx_l * 28
        if dashed:
            _draw_dashed_polyline(dr2, [(lx + 10, yy), (lx + 46, yy)], fill=col, width=3, dash=8, gap=5)
        else:
            dr2.line([(lx + 10, yy), (lx + 46, yy)], fill=col, width=4)
        dr2.text((lx + 54, yy), txt, fill=(30, 41, 59), font=f_legend, anchor="lm")

    # (b) Mean Overflow Queue & Split Failure Probability
    cx0, cy0, cx1, cy1 = 775, 110, 1320, 620
    dr2.rectangle([cx0, cy0, cx1, cy1], outline=(70, 85, 105), width=2)
    dr2.text(((cx0 + cx1) // 2, cy0 - 24), "(b) Overflow Queue E[Q_O] & Split Failure", fill=(30, 41, 59), font=f_title, anchor="mm")
    max_qo_ax = 8.0
    max_sf_ax = 0.70
    for xv in [0.2, 0.4, 0.6, 0.8, 0.95]:
        px = cx0 + (xv - 0.15) / 0.85 * (cx1 - cx0)
        dr2.line([(px, cy0), (px, cy1)], fill=(230, 235, 240), width=1)
        dr2.text((px, cy1 + 18), f"{xv:.2f}", fill=(60, 70, 85), font=f_tick, anchor="mm")
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        py = cy1 - frac * (cy1 - cy0)
        dr2.line([(cx0, py), (cx1, py)], fill=(230, 235, 240), width=1)
        dr2.text((cx0 - 10, py), f"{frac * max_qo_ax:.1f}", fill=(31, 78, 121), font=f_tick, anchor="rm")
        dr2.text((cx1 + 10, py), f"{int(round(frac * max_sf_ax * 100))}%", fill=(15, 118, 110), font=f_tick, anchor="lm")
    dr2.text(((cx0 + cx1) // 2, cy1 + 48), "Normalized arrival rate a_tilde", fill=(30, 41, 59), font=f_label, anchor="mm")
    dr2.text((cx0 - 46, cy0 - 24), "E[Q_O]", fill=(31, 78, 121), font=f_tick, anchor="mm")
    dr2.text((cx1 + 44, cy0 - 24), "P(SF)", fill=(15, 118, 110), font=f_tick, anchor="mm")

    def _pb1(x, y):
        return (cx0 + (x - 0.15) / 0.85 * (cx1 - cx0), cy1 - (y / max_qo_ax) * (cy1 - cy0))

    def _pb2(x, p):
        return (cx0 + (x - 0.15) / 0.85 * (cx1 - cx0), cy1 - (p / max_sf_ax) * (cy1 - cy0))

    dr2.line([_pb1(r["a_tilde"], r["ex_mean_qo"]) for r in exp1a_rows], fill=(31, 78, 121), width=4)
    _draw_dashed_polyline(dr2, [_pb1(r["a_tilde"], r["mc_mean_qo"]) for r in exp1a_rows], fill=(217, 83, 79), width=3)
    dr2.line([_pb2(r["a_tilde"], r["ex_p_sf"]) for r in exp1a_rows], fill=(15, 118, 110), width=3)
    _draw_dashed_polyline(dr2, [_pb2(r["a_tilde"], r["mc_p_sf"]) for r in exp1a_rows], fill=(230, 126, 34), width=3)
    lx, ly = cx0 + 16, cy0 + 14
    dr2.rectangle([lx, ly, lx + 235, ly + 124], fill=(255, 255, 255), outline=(180, 190, 200), width=1)
    for idx_l, (col, dashed, txt) in enumerate(
        [
            ((31, 78, 121), False, "Exact E[Q_O] (left)"),
            ((217, 83, 79), True, "MC E[Q_O] (left)"),
            ((15, 118, 110), False, "Exact SF rate (right)"),
            ((230, 126, 34), True, "MC SF rate (right)"),
        ]
    ):
        yy = ly + 18 + idx_l * 28
        if dashed:
            _draw_dashed_polyline(dr2, [(lx + 10, yy), (lx + 46, yy)], fill=col, width=3, dash=8, gap=5)
        else:
            dr2.line([(lx + 10, yy), (lx + 46, yy)], fill=col, width=4)
        dr2.text((lx + 54, yy), txt, fill=(30, 41, 59), font=f_legend, anchor="lm")

    # (c) Steady-State Overflow Queue PMF at a_tilde = 0.95
    dx0, dy0, dx1, dy1 = 1485, 110, 2035, 620
    dr2.rectangle([dx0, dy0, dx1, dy1], outline=(70, 85, 105), width=2)
    dr2.text(((dx0 + dx1) // 2, dy0 - 24), "(c) Overflow Queue PMF (a_tilde = 0.95)", fill=(30, 41, 59), font=f_title, anchor="mm")
    d95 = saved_dists[0.95]
    q_max_show = 30
    ymax_pmf = 0.45
    for qv in [0, 5, 10, 15, 20, 25, 30]:
        px = dx0 + (qv + 0.5) / (q_max_show + 1) * (dx1 - dx0)
        dr2.text((px, dy1 + 18), str(qv), fill=(60, 70, 85), font=f_tick, anchor="mm")
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        py = dy1 - frac * (dy1 - dy0)
        dr2.line([(dx0, py), (dx1, py)], fill=(230, 235, 240), width=1)
        dr2.text((dx0 - 10, py), f"{frac * ymax_pmf:.2f}", fill=(60, 70, 85), font=f_tick, anchor="rm")
    dr2.text(((dx0 + dx1) // 2, dy1 + 48), "End-of-green overflow queue q (veh)", fill=(30, 41, 59), font=f_label, anchor="mm")
    bar_step = (dx1 - dx0) / (q_max_show + 1)
    bw = max(2, bar_step * 0.42)
    for q in range(q_max_show + 1):
        cx_b = dx0 + (q + 0.5) * bar_step
        dr2.rectangle([cx_b - bw, dy1 - d95["pq"][q] / ymax_pmf * (dy1 - dy0), cx_b, dy1], fill=(31, 78, 121))
        dr2.rectangle([cx_b, dy1 - d95["mc_q_hist"][q] / ymax_pmf * (dy1 - dy0), cx_b + bw, dy1], fill=(217, 83, 79))
    lx, ly = dx1 - 245, dy0 + 14
    dr2.rectangle([lx, ly, dx1 - 12, ly + 74], fill=(255, 255, 255), outline=(180, 190, 200), width=1)
    dr2.rectangle([lx + 12, ly + 14, lx + 34, ly + 30], fill=(31, 78, 121))
    dr2.text((lx + 42, ly + 22), "Exact P(Q_O = q)", fill=(30, 41, 59), font=f_legend, anchor="lm")
    dr2.rectangle([lx + 12, ly + 44, lx + 34, ly + 60], fill=(217, 83, 79))
    dr2.text((lx + 42, ly + 52), "MC (60k cycles)", fill=(30, 41, 59), font=f_legend, anchor="lm")
    img2.save(os.path.join(out_dir, "fig2_saturation_and_queue.png"))

    # --- Figure 3: Two-Phase Qualitative Matrix & Overflow Dynamics ---
    W3, H3 = 2100, 720
    img3 = Image.new("RGB", (W3, H3), (255, 255, 255))
    dr3 = ImageDraw.Draw(img3)
    dr3.text(
        (W3 // 2, 34),
        "Figure 3. Two-Phase Qualitative Grid (Cycle 25, q_cap = 200) and Overflow Queue Evolution",
        fill=(31, 78, 121),
        font=f_suptitle,
        anchor="mm",
    )

    def draw_hm(x0, y0, x1, y1, mat, title, ramp_fn, vmin, vmax, dark_th):
        dr3.text(((x0 + x1) // 2, y0 - 24), title, fill=(30, 41, 59), font=f_title, anchor="mm")
        nr, nc = mat.shape
        cw = (x1 - x0) / nc
        ch = (y1 - y0) / nr
        for i in range(nr):
            for j in range(nc):
                val = mat[i, j]
                rx0 = x0 + j * cw
                ry0 = y1 - (i + 1) * ch
                dr3.rectangle([rx0, ry0, rx0 + cw, ry0 + ch], fill=ramp_fn(val, vmin, vmax), outline=(255, 255, 255), width=2)
                dr3.text(
                    (rx0 + cw / 2, ry0 + ch / 2),
                    f"{val:.1f}",
                    fill=((255, 255, 255) if val > dark_th else (20, 30, 45)),
                    font=f_cell,
                    anchor="mm",
                )
        dr3.rectangle([x0, y0, x1, y1], outline=(70, 85, 105), width=2)
        for j, r in enumerate(grid_ratios):
            dr3.text((x0 + (j + 0.5) * cw, y1 + 18), f"{int(r * 1800)}", fill=(60, 70, 85), font=f_tick, anchor="mm")
            dr3.text((x0 - 10, y1 - (j + 0.5) * ch), f"{int(r * 1800)}", fill=(60, 70, 85), font=f_tick, anchor="rm")
        dr3.text(((x0 + x1) // 2, y1 + 48), "Conflicting flow a_CD (veh/h)", fill=(30, 41, 59), font=f_label, anchor="mm")
        dr3.text((x0 - 52, y0 - 24), "a_AB", fill=(30, 41, 59), font=f_tick, anchor="mm")

    draw_hm(105, 110, 625, 610, mat_g_ab, "(a) Cycle-25 Mean Green E[g_AB] (s)", _color_ramp_ylgnbu, 10.0, 60.0, 40.0)
    qmax_hm = max(1.0, float(mat_qo_ab.max()))
    draw_hm(
        775, 110, 1295, 610, mat_qo_ab, "(b) Cycle-25 Overflow Queue E[Q_O] (veh)", _color_ramp_orrd, 0.0, qmax_hm, qmax_hm * 0.55
    )

    # (c) Cycle-by-cycle overflow queue mean & std at (0.5s, 0.3s)
    ex0, ey0, ex1, ey1 = 1465, 110, 2015, 610
    dr3.rectangle([ex0, ey0, ex1, ey1], outline=(70, 85, 105), width=2)
    dr3.text(((ex0 + ex1) // 2, ey0 - 24), "(c) AB Overflow Mean & Std (0.5s, 0.3s)", fill=(30, 41, 59), font=f_title, anchor="mm")
    ymax_f6 = max(5.0, max(tr["mean_qo_ab"] + tr["std_qo_ab"] for tr in trace_f6) * 1.15)
    for cv in [0, 5, 10, 15, 20, 25, 30]:
        px = ex0 + cv / 30.0 * (ex1 - ex0)
        dr3.line([(px, ey0), (px, ey1)], fill=(230, 235, 240), width=1)
        dr3.text((px, ey1 + 18), str(cv), fill=(60, 70, 85), font=f_tick, anchor="mm")
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        py = ey1 - frac * (ey1 - ey0)
        dr3.line([(ex0, py), (ex1, py)], fill=(230, 235, 240), width=1)
        dr3.text((ex0 - 10, py), f"{frac * ymax_f6:.1f}", fill=(60, 70, 85), font=f_tick, anchor="rm")
    dr3.text(((ex0 + ex1) // 2, ey1 + 48), "Signal cycle index k", fill=(30, 41, 59), font=f_label, anchor="mm")
    dr3.text((ex0 - 76, (ey0 + ey1) // 2), "Vehicles", fill=(30, 41, 59), font=f_label, anchor="mm")

    def _pc(c, y):
        return (ex0 + c / 30.0 * (ex1 - ex0), ey1 - y / ymax_f6 * (ey1 - ey0))

    pts_m = [_pc(tr["cycle"], tr["mean_qo_ab"]) for tr in trace_f6]
    pts_sd = [_pc(tr["cycle"], tr["std_qo_ab"]) for tr in trace_f6]
    pts_hi = [_pc(tr["cycle"], tr["mean_qo_ab"] + tr["std_qo_ab"]) for tr in trace_f6]
    dr3.line(pts_m, fill=(31, 78, 121), width=4)
    _draw_dashed_polyline(dr3, pts_sd, fill=(217, 83, 79), width=3)
    _draw_dashed_polyline(dr3, pts_hi, fill=(100, 116, 139), width=2, dash=6, gap=6)

    lx, ly = ex1 - 240, ey1 - 215
    dr3.rectangle([lx, ly, lx + 228, ly + 100], fill=(255, 255, 255), outline=(180, 190, 200), width=1)
    dr3.line([(lx + 10, ly + 20), (lx + 46, ly + 20)], fill=(31, 78, 121), width=4)
    dr3.text((lx + 54, ly + 20), "Mean E[Q_O] (veh)", fill=(30, 41, 59), font=f_legend, anchor="lm")
    _draw_dashed_polyline(dr3, [(lx + 10, ly + 50), (lx + 46, ly + 50)], fill=(217, 83, 79), width=3, dash=8, gap=5)
    dr3.text((lx + 54, ly + 50), "Std[Q_O] (veh)", fill=(30, 41, 59), font=f_legend, anchor="lm")
    _draw_dashed_polyline(dr3, [(lx + 10, ly + 80), (lx + 46, ly + 80)], fill=(100, 116, 139), width=2, dash=5, gap=5)
    dr3.text((lx + 54, ly + 80), "E[Q_O] + Std[Q_O]", fill=(30, 41, 59), font=f_legend, anchor="lm")
    img3.save(os.path.join(out_dir, "fig3_viti_two_phase_repro.png"))

    print(f"\nALL VERIFICATION CHECKS COMPLETED in {time.time() - t0:.2f}s. Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
