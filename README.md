# Probabilistic Actuated Signal Control Model — Reproduction & Verification of Viti & van Zuylen (2010)

A self-contained, pure-Python (`NumPy` + `Pillow`) implementation reproducing the discrete-time probabilistic queueing and green-duration model of **Viti & van Zuylen (2010)** for vehicle-actuated traffic signals, together with closed-form unit checks, physical perturbation sensitivity tests, and an empirical falsification of the two-phase independent-convolution approximation.

> **Reference**: Viti, F., & van Zuylen, H. J. (2010). Probabilistic models for queues at fixed and actuated control signals. *Transportation Research Part C: Emerging Technologies*, 18(3), 299–310 (and associated TU Delft working formulations).

---

## Model Overview

For an isolated actuated phase with Poisson arrival rate $a$, saturation flow rate $s = 1/h_s$, minimum green $g_{\min}$, maximum green $g_{\max}$, unit extension (maximum allowable headway) $\tau$, and exogenous red duration $R$:

1. **Queue Discharge Stage**: Modeled as a vehicle-by-vehicle absorbing Markov chain with fixed saturation headway $h_s = 1/s$, explicitly tracking truncation tail mass at capacity $q_{\text{cap}}$ (no silent probability renormalization).
2. **Free-Flow Extension Stage**: Modeled as a fine-step ($\Delta t = 0.1\text{ s}$) absorbing Markov chain for the passage timer $u \in \{0, \dots, \tau/\Delta t\}$, enforcing parallel NEMA minimum-green ($g_{\min}$) and maximum-green ($g_{\max}$) truncation boundaries.
3. **Cycle-to-Cycle Coupling**: Computes both exact steady-state distributions ($P(G=t)$ and overflow queue $P(Q_O=q)$) and coupled two-phase Monte Carlo trajectories to audit where marginal independence breaks down.

---

## Key Verification Findings

### 1. Experiment 0 — Closed-Form Mathematical & NEMA Boundary Checks
- **Queue clearance vs. Borel-Tanner PMF** ($m \in \{1, 5, 10\}$, $\rho \in \{0.30, 0.60, 0.75\}$): maximum absolute PMF error is $\le 3.66 \times 10^{-16}$ (machine precision).
- **Gap-out expectation vs. continuous-time closed form** $E[T] = (e^{a\tau} - 1)/a$: discretization bias shrinks strictly from $+0.011$–$0.041\text{ s}$ at $\Delta t = 0.1\text{ s}$ to $+0.002$–$0.008\text{ s}$ at $\Delta t = 0.02\text{ s}$.
- **NEMA parallel timer assertions**: zero-arrival termination at $t = g_{\min} = 10.0\text{ s}$ and single-arrival termination at $t = 9.0 + 3.0 = 12.0\text{ s}$ both pass exactly.

### 2. Experiment 1A — Single-Phase Consistency (Exact vs. 60,000-Cycle MC)
Parameters: $s = 0.5\text{ veh/s}$, $R = 30\text{ s}$, $g_{\min} = 10\text{ s}$, $g_{\max} = 60\text{ s}$, $\tau = 3.0\text{ s}$, $q_{\text{cap}} = 160$.

| $\tilde{a}$ | Flow (veh/h) | Exact $E[g]$ (s) | MC $E[g]$ (s) | Exact $E[Q_O]$ | MC $E[Q_O]$ | Split Failure (Ex / MC) | KS ($g$ CDF) | Tail at $q=160$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.20 | 240 | 10.958 | 10.955 | 0.000 | 0.000 | 0.00% / 0.00% | 0.0023 | $2.5 \times 10^{-187}$ |
| 0.40 | 480 | 15.450 | 15.455 | 0.000 | 0.000 | 0.00% / 0.00% | 0.0050 | $4.9 \times 10^{-26}$ |
| 0.60 | 720 | 24.306 | 24.305 | 0.006 | 0.006 | 0.26% / 0.26% | 0.0038 | $1.2 \times 10^{-22}$ |
| 0.75 | 900 | 34.267 | 34.270 | 0.154 | 0.159 | 4.79% / 4.91% | 0.0027 | $4.2 \times 10^{-20}$ |
| 0.85 | 1020 | 42.920 | 42.896 | 0.874 | 0.867 | 19.14% / 18.99% | 0.0034 | $6.1 \times 10^{-25}$ |
| 0.90 | 1080 | 47.987 | 47.952 | 2.161 | 2.173 | 34.68% / 34.73% | 0.0017 | $1.8 \times 10^{-17}$ |
| 0.95 | 1140 | 53.645 | 53.665 | 6.727 | 6.754 | 59.95% / 59.97% | 0.0027 | $1.8 \times 10^{-10}$ |

![Figure 1: Single-Phase Green CDF Validation](outputs/fig1_green_cdf_validation.png)
![Figure 2: Single-Phase Steady-State Metrics and Overflow PMF](outputs/fig2_saturation_and_queue.png)

### 3. Experiment 1B — Sensitivity to Microscopic Physical Perturbations
Breaking the idealized zero-loss constant-headway assumption reveals strong asymmetry:
- Adding a **$2.0\text{ s}$ start-up lost time** shifts $E[g]$ by $+3.96\text{ s}$ ($\tilde{a}=0.75$) and $+4.47\text{ s}$ ($\tilde{a}=0.90$), raising split failure probability from $34.68\%$ to $50.97\%$ ($\text{KS} = 0.1614$).
- Adding **zero-mean stochastic headway jitter** ($\sigma = 0.35\text{ s}$) produces a much milder shift ($\Delta E[g] = +0.11$ to $+0.38\text{ s}$, $\text{KS} \le 0.0273$).

### 4. Experiment 2A & 2B — Falsifying the Two-Phase Independent-Convolution Approximation
In a coupled two-phase intersection ($t_L = 12\text{ s}$), convolving marginal distributions ignores the positive cross-cycle correlation between phase AB's overflow queue $Q_O^{AB}(k-1)$ and its subsequent red duration $r_{AB}(k)$:

| Demand Pair $(a_{AB}, a_{CD})$ | $\sum y$ | Indep. $E[Q_O^{AB}]$ | Coupled MC $E[Q_O^{AB}]$ | Split Failure (Indep. / MC) | $\text{Corr}(Q_O^{AB}, R_{AB})$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `(0.2s, 0.2s)` | 0.40 | 0.000 | 0.000 | 0.00% / 0.00% | `+0.0000` |
| `(0.3s, 0.2s)` | 0.50 | 0.000 | 0.000 | 0.00% / 0.00% | `+0.0297` |
| `(0.4s, 0.3s)` | 0.70 | 0.027 | 0.031 | 0.94% / 1.03% | `+0.1184` |
| `(0.5s, 0.2s)` | 0.70 | 0.147 | 0.159 | 4.34% / 4.51% | `+0.1711` |
| `(0.4s, 0.4s)` | 0.80 | 0.225 | 0.297 | 6.28% / 7.18% | **`+0.2259`** |

At high combined flow ratios ($\sum y = 0.80$), positive cross-cycle correlation ($\text{Corr} = +0.2259$) causes the marginal independent-convolution recursion to **underestimate mean overflow queue by ~24%** ($0.225$ vs. $0.297\text{ veh}$), delineating the practical boundary between analytical single-phase queueing models and microscopic multi-phase simulation.

![Figure 3: Two-Phase Qualitative Grid and Overflow Evolution](outputs/fig3_viti_two_phase_repro.png)

---

## Quick Start

```bash
pip install -r requirements.txt
python viti2010_repro.py
```

By default, all numerical results (`viti2010_repro_results.json`) and figures (`fig1_*.png`, `fig2_*.png`, `fig3_*.png`) are written to `./outputs` (override with `--out-dir <path>`). Full execution takes ~6–12 seconds on a standard desktop CPU.

## License

[MIT](LICENSE)
