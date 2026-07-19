"""
Stages 2-3: forward model, calibration, and the experiment that decides
whether the replication is feasible on this rig.

Runs before the real CSVs are touched.

  python simulate.py forward     # does Eq. (15) give a realistic ripple?
  python simulate.py calibrate   # pin Cr*Ar and B/V
  python simulate.py identify    # can the PINN recover gaps it was GIVEN?

`identify` is the decisive one. It plants known gaps, integrates Eq. (15) to
build a pressure signal, samples that signal at the rig's fs, and asks the
PINN to recover the planted gaps. Failure on clean synthetic data at 41
samples/rev rules out success on noisy measurements, and no amount of tuning
against the real data recovers from it.
"""
import math
import sys
import numpy as np
import torch

from config import CFG
from physics import dpdt_rhs, calibrate_CrAr


# ----------------------------------------------------------------------
def integrate(cfg, delta2_um, n_rev=6, dt=2e-6, phi0=0.0, p0=None):
    """RK4 integration of Eq. (15). Returns (t, p) in SI at the fine step."""
    d2 = torch.tensor(np.asarray(delta2_um, float) * 1e-6, dtype=torch.float64)
    phi0_t = torch.tensor(float(phi0), dtype=torch.float64)
    p = float(cfg.p_load if p0 is None else p0)

    def f(tt, pp):
        return float(dpdt_rhs(torch.tensor([[tt]], dtype=torch.float64),
                              torch.tensor([[pp]], dtype=torch.float64),
                              d2, phi0_t, cfg))

    n = int(n_rev * cfg.T_rev / dt)
    ts = np.arange(n) * dt
    ps = np.empty(n)
    for i, tt in enumerate(ts):
        ps[i] = p
        k1 = f(tt, p)
        k2 = f(tt + dt / 2, p + dt * k1 / 2)
        k3 = f(tt + dt / 2, p + dt * k2 / 2)
        k4 = f(tt + dt, p + dt * k3)
        p += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return ts, ps


def sample_at_fs(t, p, cfg, drop_rev=2, noise_pa=0.0, rng=None):
    """Anti-alias, decimate to cfg.fs, drop the startup transient, one rev."""
    fine_fs = 1.0 / (t[1] - t[0])
    # 4th-order Butterworth at 0.4*fs, forward-backward (zero phase)
    try:
        from scipy.signal import butter, filtfilt
        b, a = butter(4, 0.4 * cfg.fs / (fine_fs / 2), btype="low")
        p = filtfilt(b, a, p)
    except ImportError:
        print("[warn] scipy missing - no anti-alias filter applied")
    step = int(round(fine_fs / cfg.fs))
    t_s, p_s = t[::step], p[::step]
    i0 = int(drop_rev * cfg.T_rev * cfg.fs)
    i1 = i0 + cfg.sample_len
    t_s, p_s = t_s[i0:i1] - t_s[i0], p_s[i0:i1]
    if noise_pa:
        rng = rng or np.random.default_rng(0)
        p_s = p_s + rng.normal(0, noise_pa, p_s.shape)
    return t_s, p_s


# ----------------------------------------------------------------------
def cmd_forward():
    cfg = CFG
    print(f"Cr*Ar (calibrated from mean balance) = {calibrate_CrAr(cfg):.4e} m^2 "
          f"(config has {cfg.CrAr:.4e})")
    t, p = integrate(cfg, [15.0] * cfg.Z, n_rev=5)
    tail = p[len(p) // 2:]
    print(f"mean {tail.mean()/1e6:.4f} MPa   ripple pk-pk {np.ptp(tail)/1e3:.1f} kPa "
          f"({100*np.ptp(tail)/tail.mean():.2f}%)")
    print("SANITY: a 9-piston pump has ~1.5% kinematic flow ripple. If the "
          "measured ripple is far from the simulated one, fix B/V (see "
          "`calibrate`) before anything else.")
    n = len(tail)
    P = np.abs(np.fft.rfft((tail - tail.mean()) * np.hanning(n))) / n
    f = np.fft.rfftfreq(n, d=t[1] - t[0])
    top = np.argsort(P[1:])[::-1][:4] + 1
    print("dominant lines:", ", ".join(f"{f[i]:.0f} Hz" for i in sorted(top)),
          f"| expected {2*cfg.f_piston:.0f} Hz and EVEN multiples of Z*omega")
    print("NOTE: Z=9 is odd, so the healthy ripple lives at 2Zw, 4Zw, 6Zw ... "
          "There is no line at Zw. A worn piston adds a comb at SHAFT orders.")


def cmd_calibrate(target_ripple_kpa=None):
    """
    Two unknowns the paper never states, pinned in the right order:
      1. Cr*Ar  from the mean flow balance (closed form, unique)
      2. B/V    from the ripple amplitude (1-D bisection)
    Takes the measured healthy pk-pk ripple in kPa.
    """
    cfg = CFG
    cfg.CrAr = calibrate_CrAr(cfg)
    print(f"[1] Cr*Ar = {cfg.CrAr:.4e} m^2")
    if target_ripple_kpa is None:
        print("[2] needs the measured healthy ripple, e.g.:  "
              "python simulate.py calibrate 180")
        return
    lo, hi = 1e12, 1e15
    for _ in range(30):
        mid = math.sqrt(lo * hi)
        cfg.V_ctrl = cfg.B_bulk / mid
        _, p = integrate(cfg, [15.0] * cfg.Z, n_rev=4)
        r = np.ptp(p[len(p) // 2:]) / 1e3
        lo, hi = (mid, hi) if r < target_ripple_kpa else (lo, mid)
    print(f"[2] B/V = {mid:.3e} Pa/m^3  ->  V_ctrl = {cfg.B_bulk/mid*1e6:.1f} mL "
          f"(with B = {cfg.B_bulk:.2e} Pa)")
    print("    V_ctrl goes into config.py. B and V are not separately "
          "identifiable here - only the ratio matters.")


def cmd_identify(noise_pa=2000.0):
    """THE DECISIVE TEST."""
    from train import fit_sample
    cfg = CFG
    truth = np.array([15, 15, 15, 15, 15, 15, 15, 15, 100.0])   # one worn piston
    print(f"planted gaps [um]: {truth}")
    t, p = integrate(cfg, truth, n_rev=5, phi0=0.7)
    ts, ps = sample_at_fs(t, p, cfg, noise_pa=noise_pa)
    print(f"sampled {len(ts)} points at {cfg.fs:g} Hz "
          f"({cfg.samples_per_rev:.1f} per revolution; the paper had 819)")
    r = fit_sample(ts, ps, cfg, verbose=True)
    est = r["delta2_um"]
    print(f"\nrecovered [um]: {np.round(est, 1)}")
    print(f"truth     [um]: {truth}")
    print(f"worn-piston error: {abs(est.max() - truth.max()):.1f} um   "
          f"argmax {'HIT' if est.argmax() == truth.argmax() else 'MISS'}   "
          f"converged {r['converged']}")
    print("""
READ THE RESULT LITERALLY:
  magnitude AND position recovered -> proceed to real data
  position only -> usable as a RANKING; report a relative severity index,
      not an absolute gap in um
  neither -> the sampling rate cannot resolve the ripple content carrying the
      gap signature. Options: re-acquire at >=10 kHz, or drop the per-piston
      Delta and identify a SINGLE lumped gap (Z=1 effective), which is far
      better conditioned.""")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "forward"
    if cmd == "forward":
        cmd_forward()
    elif cmd == "calibrate":
        cmd_calibrate(float(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif cmd == "identify":
        cmd_identify()
    else:
        print(__doc__)
