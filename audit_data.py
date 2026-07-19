"""
Stage 0 - runs before any model code.

Four assumptions sit underneath everything downstream. Any one of them can
invalidate the replication:

  A1  the sampling rate is fs
  A2  the Time column is seconds and uniformly sampled
  A3  the true shaft speed is rpm (nameplate speeds carry slip)
  A4  the wear labels are piston/cylinder radial gap clearances in um

A4 is the one most likely to fail - see feasibility_check().

    python audit_data.py --dir dataset
"""
import argparse
import math
import numpy as np
import pandas as pd

from config import CFG


def load_raw(path, drop_tail=3):
    df = pd.read_csv(path)
    return df.iloc[:-drop_tail].reset_index(drop=True) if drop_tail else df


def audit_one(name, df, cfg):
    print(f"\n{'=' * 68}\n{name}\n{'=' * 68}")
    print("columns :", list(df.columns))
    print("rows    :", len(df))
    print("nan     :", int(df.isna().sum().sum()))

    # ---- A2: time axis ------------------------------------------------
    t = df[cfg.time_col].to_numpy(float)
    dt = np.diff(t)
    print(f"\n[A2] Time: first={t[0]:.6g} last={t[-1]:.6g} span={t[-1] - t[0]:.6g}")
    print(f"     dt: median={np.median(dt):.6g}  min={dt.min():.6g}  max={dt.max():.6g}"
          f"  jitter={np.std(dt) / np.median(dt):.2%}")
    if np.median(dt) > 0.9 and np.median(dt) < 1.1:
        print("     >> dt ~ 1.0 : Time is a SAMPLE INDEX, not seconds. Set time_to_s = 1/fs.")
    elif 0.5e-3 < np.median(dt) < 2e-3:
        print("     >> dt ~ 1 ms : consistent with fs = 1000 Hz in seconds.")
    fs_hat = 1.0 / (np.median(dt) * cfg.time_to_s)
    print(f"\n[A1] fs from data = {fs_hat:.2f} Hz   (config says {cfg.fs:.1f} Hz)")

    # ---- pressure -----------------------------------------------------
    p = df[cfg.pressure_col].to_numpy(float)
    print(f"\n     {cfg.pressure_col}: mean={p.mean():.4g} std={p.std():.4g} "
          f"min={p.min():.4g} max={p.max():.4g}  pk-pk={np.ptp(p):.4g}")
    print(f"     -> as Pa: mean={p.mean() * cfg.pressure_to_pa / 1e6:.3f} MPa, "
          f"ripple pk-pk={np.ptp(p) * cfg.pressure_to_pa / 1e3:.1f} kPa")

    # ---- A3: true shaft speed from the spectrum -----------------------
    p_ac = p - p.mean()
    n = len(p_ac)
    P = np.abs(np.fft.rfft(p_ac * np.hanning(n))) / n
    f = np.fft.rfftfreq(n, d=1.0 / fs_hat)
    f_rip = 2 * cfg.f_piston          # odd Z -> ripple at 2*Z*omega
    band = (f > 0.8 * f_rip) & (f < 1.2 * f_rip)
    if band.any():
        f_pk = f[band][np.argmax(P[band])]
        print(f"\n[A3] ripple peak at {f_pk:.2f} Hz (expected 2*Z*f_shaft = "
              f"{f_rip:.2f} Hz; Z is odd so there is no line at Z*f_shaft)")
        print(f"     -> implied shaft speed {60 * f_pk / (2 * cfg.Z):.1f} rpm "
              f"(nameplate {cfg.rpm:.0f})")
    lo = (f > 0.5 * cfg.f_shaft) & (f < 12.5 * cfg.f_shaft)
    if lo.any():
        e_lo = float((P[lo] ** 2).sum())
        e_all = float((P[1:] ** 2).sum())
        print(f"     shaft-order band (orders 1-12) holds {100*e_lo/e_all:.1f}% "
              f"of AC power -- this is where a single worn piston shows up")
    top = np.argsort(P[1:])[::-1][:6] + 1
    print("     strongest lines:", ", ".join(f"{f[i]:.1f} Hz" for i in sorted(top)))
    return dict(name=name, fs=fs_hat, p_mean=p.mean(), p_ptp=np.ptp(p), n=len(df))


def feasibility_check(cfg, wear_um=(80, 100, 180, 400)):
    """
    [A4] Can the paper's leakage law accommodate these wear labels?

    Poiseuille leakage through one piston/bore annulus:
        Q_PC = pi d delta^3 (p - pc) / (12 mu l1)

    delta^3 means a 400/15 = 27x gap is a 19000x leakage. If Q_PC exceeds the
    pump's whole delivery the pump cannot hold pressure, so either the label
    is not a radial gap or the paper's model does not apply.
    """
    QT = cfg.Q_theo_mean
    l1 = cfg.l_max - cfg.R * (1 + math.cos(math.pi / 2)) * math.tan(cfg.beta)
    dp = cfg.p_load - cfg.p_case
    print(f"\n{'=' * 68}\n[A4] LEAKAGE FEASIBILITY OF THE WEAR LABELS\n{'=' * 68}")
    print(f"pump delivery QT = {QT:.3e} m^3/s = {QT * 6e4:.1f} L/min\n")
    print(f"{'delta2':>8} {'Q_PC (1 piston)':>18} {'L/min':>8} {'% of QT':>9}  verdict")
    for w in (15, 20) + tuple(wear_um):
        dl = w * 1e-6
        Q = math.pi * cfg.d * dl ** 3 * dp / (12 * cfg.mu * l1)
        pct = 100 * Q / QT
        verdict = "ok" if pct < 15 else ("marginal" if pct < 60 else "IMPOSSIBLE")
        print(f"{w:6.0f}um {Q:18.3e} {Q * 6e4:8.2f} {pct:8.1f}%  {verdict}")
    print("""
If a label lands on IMPOSSIBLE, one of these is true:
  - the label is not a radial gap (diametral? wear depth? shoe wear? test hours?)
  - the worn interface is not piston/cylinder (slipper or valve plate instead)
  - load pressure or viscosity differ a lot from the assumed values
DECISIVE TEST: compare mean discharge pressure across the five classes.
A gap leaking >40% of delivery MUST collapse the mean pressure. If the means
sit within a few percent of each other the label is not a piston/bore gap,
and Eq. (15) is parameterised on the wrong interface.""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="dataset")
    ap.add_argument("--files", nargs="*", default=[
        "Healthy.csv", "Wear80.csv", "Wear100.csv", "Wear180.csv", "Wear400.csv"])
    args = ap.parse_args()

    cfg = CFG
    print(f"CONFIG  rpm={cfg.rpm}  fs={cfg.fs}  Z={cfg.Z}")
    print(f"  shaft {cfg.f_shaft:.2f} Hz | piston-passing {cfg.f_piston:.2f} Hz | "
          f"Nyquist {cfg.fs / 2:.0f} Hz")
    print(f"  samples/revolution = {cfg.samples_per_rev:.3f}  "
          f"(paper had {20480 * 60 / 1500:.1f})")
    print(f"  harmonics of Zw under Nyquist: {cfg.usable_harmonics} "
          f"(paper used 4) -> feature dim {cfg.feature_dim} (paper 11)")

    rows = []
    for fn in args.files:
        try:
            rows.append(audit_one(fn, load_raw(f"{args.dir}/{fn}"), cfg))
        except Exception as e:  # noqa: BLE001
            print(f"\n!! {fn}: {e}")

    if rows:
        print(f"\n{'=' * 68}\nCROSS-CLASS SUMMARY  (the decisive A4 test)\n{'=' * 68}")
        print(f"{'file':>14} {'n':>8} {'mean p':>12} {'pk-pk':>12}")
        for r in rows:
            print(f"{r['name']:>14} {r['n']:>8} {r['p_mean']:12.4f} {r['p_ptp']:12.4f}")
        m = np.array([r["p_mean"] for r in rows])
        print(f"\nmean-pressure spread across classes: {100 * (m.max() - m.min()) / m.mean():.2f}%")
        print("  <5%  -> wear does NOT act as a large leakage path (see note above)")
        print("  >20% -> consistent with a large, pressure-collapsing leak")

    feasibility_check(cfg)


if __name__ == "__main__":
    main()
