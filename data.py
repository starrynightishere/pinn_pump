"""
Loading and revolution-locked segmentation.

Three things that are easy to get wrong here:

1. NO StandardScaler on pressure. Eq. (15) is dimensional. z-scoring the
   target rescales B/V, mu and every gap being identified, by a different
   factor per class since each class has its own std. Pressure stays in
   Pascals end to end.

2. The segment stride is a FLOAT. 1000 Hz / 1470 rpm = 40.816 samples/rev,
   not 41. Rounding drifts the phase by 0.18 samples per revolution, so
   segment k starts at a different point in the cycle than segment 0 and the
   set slips a full cycle every ~5 revolutions. Fitting phi0 per sample hides
   this, but the float stride keeps phi0 near zero and inside its basin.

3. Segments stay a LIST of independent samples, never concatenated into one
   flat array. Each one gets its own fit.
"""
import numpy as np
import pandas as pd

from config import CFG

WEAR_FILES = {0: "Healthy.csv", 80: "Wear80.csv", 100: "Wear100.csv",
              180: "Wear180.csv", 400: "Wear400.csv"}


def load_class(wear, data_dir="dataset", cfg=CFG, drop_tail=3):
    """Return (t seconds, p Pascals) for one wear class."""
    df = pd.read_csv(f"{data_dir}/{WEAR_FILES[wear]}")
    if drop_tail:
        df = df.iloc[:-drop_tail]
    t = df[cfg.time_col].to_numpy(float) * cfg.time_to_s
    p = df[cfg.pressure_col].to_numpy(float) * cfg.pressure_to_pa
    ok = np.isfinite(t) & np.isfinite(p)
    return t[ok] - t[ok][0], p[ok]


def segment(t, p, cfg=CFG, n_max=None, detrend_mean=False):
    """
    Cut into one-revolution samples with a float stride. Time is re-zeroed per
    segment, matching the paper (phi0 then absorbs the residual phase).
    """
    spr = cfg.samples_per_rev * cfg.n_rev_per_sample
    n_seg = int(len(p) // spr)
    if n_max:
        n_seg = min(n_seg, n_max)
    out = []
    for k in range(n_seg):
        i0, i1 = int(round(k * spr)), int(round(k * spr)) + int(round(spr))
        if i1 > len(p):
            break
        ts, ps = t[i0:i1] - t[i0], p[i0:i1]
        if detrend_mean:
            ps = ps - ps.mean() + cfg.p_load
        out.append((ts, ps))
    return out


def lowpass(p, cfg=CFG, cutoff_hz=None, order=4):
    """
    Sec. 4.2: low-pass at the top frequency of interest. The paper used 1000 Hz
    because it sampled at 20480. Here it must sit below Nyquist: the highest
    retained frequency times a small margin.
    """
    from scipy.signal import butter, filtfilt
    if cfg.basis == "shaft_order":
        f_top = cfg.n_orders * cfg.f_shaft
    else:
        f_top = min(cfg.n_harmonics, cfg.usable_harmonics) * cfg.f_piston
    fc = cutoff_hz or min(1.2 * f_top, 0.45 * cfg.fs)
    b, a = butter(order, fc / (cfg.fs / 2), btype="low")
    return filtfilt(b, a, p)


def build_samples(wear, data_dir="dataset", cfg=CFG, n_samples=50, filt=True):
    t, p = load_class(wear, data_dir, cfg)
    if filt:
        try:
            p = lowpass(p, cfg)
        except ImportError:
            print("[warn] scipy missing - skipping low-pass")
    segs = segment(t, p, cfg)
    if len(segs) > n_samples:                      # spread across the record,
        idx = np.linspace(0, len(segs) - 1, n_samples).astype(int)
        segs = [segs[i] for i in idx]              # do not just take the first 50
    return segs
