# PINN replication — Wang et al. 2023, axial piston pump fault severity

Replication of *Physics informed neural networks for fault severity
identification of axial piston pumps* (J. Manufacturing Systems 71, 421–437),
applied to the in-house rig: healthy + 80 / 100 / 180 / 400 µm wear.

Status: pipeline runs end to end. Nothing is converged or validated.

```
pip install -r requirements.txt
python audit_data.py --dir dataset      # gate 1
python simulate.py forward              # gate 2
python simulate.py calibrate <ripple_kPa>
python simulate.py identify             # gate 3  <-- decisive
python run_experiment.py --dir dataset --n 50 --jobs 6
```

---

## Three structural points

### 1. Not a supervised regression

The method fits **one fresh network and one fresh Δ per sample**, then reads Δ
off the converged fit. Fifty fits per class, 250 total. No held-out set,
because nothing generalises — the "prediction" *is* the parameter.

Pooling segments into one shared model breaks this: `phi0` exists to absorb
each segment's own phase, so a single `phi0` across segments is meaningless
and Δ degenerates into a class average.

### 2. Pressure stays in Pascals

`StandardScaler` on the pressure channel rescales `B/V`, `μ`, and every gap
being identified — by a different factor per class, since each class has its
own std. Eq. (15) is dimensional. The affine output head in
`model.PressureNet` keeps the network's output O(1) without touching the
physics.

### 3. Harmonic frequencies are in rad/s

The paper's basis is ω, Zω, 2Zω, 3Zω, 4Zω — at 1470 rpm that is 24.5, 220.5,
441, 661.5, 882 Hz. Writing them as small multiples of π instead
(`sin(2πt)`, `sin(4πt)` …) lands at 1, 2, 4, 8, 16 Hz; over one revolution
(t ∈ [0, 0.041] s) even the fastest completes a quarter cycle, every feature
is near-linear in t, and the basis carries no pump physics at all.

---

## Spectrum of this rig — read before anything else

Z = 9 is **odd**. Verified numerically in `simulate.py`:

| quantity | where it lives |
|---|---|
| healthy kinematic flow ripple (1.53 % pk-pk) | 2Zω, 4Zω, 6Zω = **441, 882, 1323 Hz** — no line at Zω |
| single-worn-piston signature | shaft orders: **24.5, 49, 73.5, 98, 122.5 Hz …** |

Nyquist here is 500 Hz. So:

- **Three of the paper's five frequencies fall above Nyquist** and alias.
- But **97.6 % of the wear-signature power falls below it**, because a
  once-per-revolution asymmetry radiates at low shaft orders.

Hence `basis="shaft_order"` in `config.py`: orders 1…20, spanning the ripple
line (2Zω = order 18) *and* the asymmetry comb. Most consequential deviation
in the repo, and it is derived rather than tuned.

Consequence: `n_rev_per_sample = 5`. One revolution is 41 points — fewer than
the 41 basis functions — so the network would interpolate noise and `dp/dt`
would be meaningless. Five revolutions gives 204 points.

---

## Gate 1 — `audit_data.py`

Four unverified assumptions, any of which can kill the replication.

- **A1/A2** `fs = 1000 Hz`, `Time` in seconds. If `dt ≈ 1.0` the column is a
  sample index.
- **A3** true shaft speed. Nameplate 1470 rpm is synchronous-minus-slip; take
  the 441 Hz ripple peak and divide by 2Z.
- **A4** what the wear labels mean. **Most likely to fail.**

### The A4 problem

Poiseuille leakage through one piston annulus goes as δ³:

| δ₂ | leakage, one piston | as % of total delivery |
|---|---|---|
| 15 µm (healthy) | 0.01 L/min | 0.0 % |
| 80 µm | 1.01 L/min | 3.8 % |
| 100 µm | 1.96 L/min | 7.4 % |
| 180 µm | 11.45 L/min | 43 % |
| **400 µm** | **125.7 L/min** | **475 %** |

A 400 µm radial piston/bore clearance leaks nearly five times what the pump
delivers — it could not hold 6 MPa. So the 400 µm label is almost certainly
**not** a piston/cylinder radial gap. Candidates: diametral rather than
radial, wear depth, a slipper or valve-plate interface, or test hours.

**Decisive test, free:** compare mean discharge pressure across the five
files. A gap leaking >40 % of delivery *must* collapse the mean. Five means
within a few percent of each other ⇒ Eq. (15) is parameterised on the wrong
interface, and identifying δ₂ does not mean what the paper says it means.

---

## Gate 2 — forward model

`simulate.py forward` integrates Eq. (15) with healthy gaps. Its mean and
ripple must resemble the healthy CSV. A forward model that cannot reproduce
the measurement makes the inverse problem hopeless, and no λ tuning rescues it.

The paper never states `V` (outlet control volume) or `Cr·Ar`. Both are
calibrated, in this order:

1. **`Cr·Ar`** — closed form and unique, from the steady-state mean flow
   balance `⟨Q_T − Q_l⟩ = Cr·Ar·√(2p/ρ)`. Gives ≈ 3.75e-6 m² — a ~2.8 mm
   orifice at Cr = 0.62, physically sane.
2. **`B/V`** — 1-D bisection against the measured healthy ripple amplitude.
   B and V are *not* separately identifiable; only the ratio matters.

---

## Gate 3 — `simulate.py identify` — decisive

Plant known gaps → integrate Eq. (15) → anti-alias and decimate to 1 kHz →
hand the result to the PINN → check recovery. Clean data, known ground truth,
the actual sampling rate. Failure here rules out success on real
measurements, and it costs an afternoon instead of 250 fits.

Three outcomes:

- magnitude **and** position recovered → proceed
- position only → still publishable as a **relative severity index**, not an
  absolute gap in µm
- neither → re-acquire at ≥10 kHz, or drop the per-piston Δ and identify a
  **single lumped gap** (Z = 1 effective), far better conditioned and still
  potentially class-separating

> Smoke test at 1.5k epochs (3 % of the paper's budget) did not recover the
> planted gap — everything was still migrating down from the 200 µm
> initialisation. Unproven, not disproven. Needs the full budget.

---

## Eq. (16) is not used

`physics.py` builds the residual from Eq. (15) directly. Eq. (16) as printed
does not reduce to it:

- **A₃ sign.** Expanding Eq. (15), the term linear in δ₂ is
  `+(B/V)·πd ωR tanβ sin(φᵢ)/2`. On the discharge stroke sin φ > 0, so
  v_p > 0, so the Couette term `−πd δ₂ v_p/2` *reduces* outflow and must
  *raise* dp/dt. Positive. Eq. (16) prints it negative.
- **B₁, B₂ missing `B/V`.** Every other term carries the prefactor.
- **B₂ sign.** Eq. (13)–(14) give `dp/dt = (B/V)(… − Q_out)`, so the
  `p^{1/2}` term must be negative. Eq. (16) prints `+B₂p^{1/2}`.

Typesetting slip or PDF-extraction artefact — either way Eq. (15) is what
follows from mass conservation. Re-derive by hand before trusting this.

---

## Deviations from the paper

| # | Paper | Here | Why |
|---|---|---|---|
| 1 | 5 freqs to 4Zω, 11 inputs | shaft orders 1–20, 41 inputs | 3 of 5 above Nyquist; signature is at low orders |
| 2 | 1 revolution (819 pts) | 5 revolutions (204 pts) | 41 pts < basis size → interpolation |
| 3 | δ ∈ [10, 390] µm | [10, 500] µm | the 400 µm class sits outside the paper's box |
| 4 | raw δ, lr 1e-4 | sigmoid-bounded latent, lr 1e-2 | δ ~ 1e-4 m; Adam at 1e-4 moves it 100 %/step |
| 5 | λ_phys = 1e4 | residual ÷ characteristic dp/dt, λ ≈ 1 | their λ is tied to their units — **sweep this** |
| 6 | hard `sign(ReLU(sin φ))` | sigmoid, sharpness annealed 5 → 100 | hard mask gives φ₀ zero gradient a.e. |
| 7 | DeepXDE / TF | PyTorch, **float64, CPU** | MPS has no float64; residual spans decades; 204-point batches are dispatch-bound, so CPU wins on M1 |

Deviation 5 needs the most work. Sweep `lambda_phys ∈ {0.1, 1, 10, 100}` on
the synthetic problem where the answer is known, not on the real data.

To attempt literal replication instead: set `basis = "paper"` and
`n_rev_per_sample = 1`. The code truncates to 2 harmonics and warns, because
3Zω = 661 Hz and 4Zω = 882 Hz are above Nyquist at 1 kHz.

---

## Acceptance criteria

1. **Healthy is the control.** All 9 gaps near-equal, small variance. An
   outlier piston in healthy means the fit is chasing noise.
2. **One gap separates, at the same piston index across samples.** Position
   stability matters more than absolute value.
3. **Monotonicity** of max gap with wear label. The actual claim.
4. **Offset check.** The paper found identified ≈ baseline clearance +
   implanted wear (14 µm healthy → 28/59/92 for 19/39/77 µm). Values landing
   ~15 µm above the labels is the expected pattern; if they do not, revisit A4.

Free diagnostic: volumetric efficiency is printed per fit. Negative η_v means
identified leakage exceeds delivery — that is the A4 problem surfacing
downstream, not a training failure.

---

## Runtime

Benchmarked at ~5 ms/epoch pretrain, ~10 ms/epoch train on 204 points.

| run | command | cost |
|---|---|---|
| shakedown | `--n 3 --wear 0 400 --pretrain 300 --epochs 400 --jobs 4` | ~2 min |
| short pass | `--n 5 --pretrain 2000 --epochs 10000 --jobs 6` | ~8 min |
| full | `--n 50 --jobs 6` | ~6 h |

Full paper budget is 10k + 50k epochs ≈ 9 min per fit, 38 h serial for 250
fits. Fits are independent, so `--jobs` scales near-linearly across cores.

Short runs are for plumbing only — Δ will not have converged, and the numbers
must not be read.

Failure signature worth stopping for: δ frozen at exactly 200.0 µm means no
gradient is reaching Δ.

---

## Files

| | |
|---|---|
| `config.py` | every constant, tagged `[PAPER]` / `[DERIVED]` / `[ASSUMED]` / `[RIG]` |
| `audit_data.py` | gate 1 |
| `data.py` | loading + revolution-locked segmentation, no scaling |
| `physics.py` | Eq. (15) RHS, leakage laws, η_v, calibration |
| `model.py` | feature bases, MLP, sigmoid-bounded Δ |
| `train.py` | losses, two-stage per-sample fit, parallel driver |
| `simulate.py` | gates 2 and 3 |
| `run_experiment.py` | gates 4–5, Table 3 + Figs 13/14/16/19 |

**~15 constants in `config.py` are tagged `[ASSUMED]`** — β, l_max, δ1, δ3,
d_d, l_d, r1, r2, α_f, Rv1–Rv4, μ, ρ, B, V_ctrl. The paper publishes only
Z = 9, d = 12.5 mm and 18 mL/rev. Note that R is `[DERIVED]` *from* β, so it
inherits that guess.

This corrupts absolute gap values in µm. It leaves criteria 2 and 3 above —
which piston separates, and monotonicity with wear label — largely intact,
and those are the paper's actual claim.

The geometry back-out is at least self-consistent: 18 mL/rev with Z = 9 and
d = 12.5 mm gives a 16.30 mm stroke; β = 17.5° gives R = 25.84 mm; that
reproduces the textbook 1.527 % flow ripple for a 9-piston pump.
