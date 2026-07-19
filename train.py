"""
Two-stage fit, Sec. 3.2.3 / Algorithm 1.

Structural point: this is not a supervised regression trained once and scored
on a held-out split. It is an inverse problem solved SEPARATELY FOR EVERY
SAMPLE.

    for each one-revolution sample:
        fit a fresh network and a fresh Delta to THAT sample alone
        record the converged Delta (9 gap clearances)

The paper runs 50 such fits per fault class (Fig. 15/16 plots 50 x 9 points
per class). There is no train/val/test split because nothing is asked to
generalise: the "prediction" is Delta, read off the converged fit.

Pooling all segments into one shared network breaks this. phi0 exists to
absorb each segment's own phase, so a single phi0 across segments is
meaningless and Delta collapses to a class average.
"""
import math
import time
import numpy as np
import torch

from model import PressureNet, PhysicalParams
from physics import dpdt_rhs, characteristic_dpdt


# ----------------------------------------------------------------------
# losses
# ----------------------------------------------------------------------
def loss_mse(p_hat, p):
    """Eq. (17)."""
    return torch.mean((p_hat - p) ** 2)


def loss_freq(p_hat, p):
    """
    Eq. (18): real and imaginary parts matched separately, so amplitude AND
    phase are constrained. Matching |FFT| alone would leave phase free.
    """
    Ph, P = torch.fft.rfft(p_hat.squeeze(-1)), torch.fft.rfft(p.squeeze(-1))
    return (torch.mean((Ph.real - P.real) ** 2) + torch.mean((Ph.imag - P.imag) ** 2))


def loss_phys(t, p_hat, params, cfg, r_scale, sharpness):
    """Eq. (20), normalised by a characteristic dp/dt so lambda is O(1)."""
    dp = torch.autograd.grad(p_hat, t, torch.ones_like(p_hat), create_graph=True)[0]
    rhs = dpdt_rhs(t, p_hat, params.delta2, params.phi0, cfg, sharpness)
    return torch.mean(((dp - rhs) / r_scale) ** 2)


# ----------------------------------------------------------------------
# one sample = one fit
# ----------------------------------------------------------------------
def fit_sample(t_np, p_np, cfg, seed=0, verbose=False):
    """
    t_np (N,) seconds, zeroed at the segment start
    p_np (N,) PASCAL - absolute, unscaled, unstandardised
    returns dict with delta2 [um], phi0, eta_v, losses, and the Delta trace
    """
    torch.manual_seed(seed)
    dt = torch.float64 if cfg.dtype == "float64" else torch.float32
    dev = torch.device(cfg.device)

    t = torch.tensor(np.asarray(t_np, float).reshape(-1, 1), dtype=dt, device=dev,
                     requires_grad=True)
    p = torch.tensor(np.asarray(p_np, float).reshape(-1, 1), dtype=dt, device=dev)

    net = PressureNet(cfg, p.mean().item(), p.std().item()).to(dev).to(dt)
    par = PhysicalParams(cfg).to(dev).to(dt)
    r_scale = characteristic_dpdt(p, cfg)

    # ---- Stage 1: pretrain on reconstruction only, Eq. (22) -----------
    # A randomly initialised net produces garbage dp/dt; feeding that into the
    # physics loss immediately would drag Delta to whatever explains the noise.
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    for _ in range(cfg.pretrain_epochs):
        opt.zero_grad()
        ph = net(t)
        (loss_mse(ph, p) + cfg.lambda_fft * loss_freq(ph, p)).backward()
        opt.step()

    # ---- Stage 2: joint fit, Eq. (21) + (23) --------------------------
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": cfg.lr},
                            {"params": par.parameters(), "lr": cfg.lr_phys}])
    trace, hist = [], []
    for ep in range(cfg.train_epochs):
        # anneal the discharge mask: smooth early so phi0 gets a gradient,
        # sharp later so O(t) matches the paper's hard sign(ReLU(sin phi))
        k = 5.0 + 95.0 * min(1.0, ep / (0.3 * cfg.train_epochs))
        opt.zero_grad()
        ph = net(t)
        lr_, lf_ = loss_mse(ph, p), loss_freq(ph, p)
        lp_ = loss_phys(t, ph, par, cfg, r_scale, k)
        (lr_ + cfg.lambda_fft * lf_ + cfg.lambda_phys * lp_).backward()
        opt.step()
        if ep % cfg.callback_every == 0:
            d, _ = par.report()
            trace.append(d.copy())
            hist.append((lr_.item(), lf_.item(), lp_.detach().item()))
            if verbose and ep % (20 * cfg.callback_every) == 0:
                print(f"  ep {ep:6d}  mse {lr_.item():.3e}  phys {lp_.detach().item():.3e}  "
                      f"d2[um] {np.round(d, 1)}")

    d2, phi0 = par.report()
    from physics import volumetric_efficiency
    return dict(
        delta2_um=d2, phi0=phi0,
        eta_v=volumetric_efficiency(par.delta2.detach(), par.phi0.detach(), cfg),
        trace=np.array(trace), loss_hist=np.array(hist),
        p_hat=net(t).detach().cpu().numpy().ravel(),
        converged=_converged(np.array(trace)),
    )


def _converged(trace, tol=0.02, tail=0.1):
    """Fig. 13 shows every gap flattening out. Flag fits that never settle."""
    if len(trace) < 10:
        return False
    k = max(2, int(len(trace) * tail))
    tailv = trace[-k:]
    return bool(np.all(np.ptp(tailv, axis=0) / (np.abs(tailv.mean(axis=0)) + 1e-9) < tol))


def _worker(args):
    """Module-level so it survives the spawn start method on macOS."""
    i, t, p, cfg, seed = args
    torch.set_num_threads(1)          # tensors are ~200x41; threads only add overhead
    r = fit_sample(t, p, cfg, seed=seed)
    r["sample"] = i
    return r


def fit_many(samples, cfg, seed=0, verbose=True, jobs=1):
    """
    samples: list of (t, p) pairs. Returns a list of result dicts.

    jobs > 1 runs the fits across processes. These tensors are tiny, so a
    single fit is dispatch-bound rather than FLOP-bound and does not benefit
    from threads -- but the fits are completely independent, so process-level
    parallelism scales almost linearly with cores.
    """
    work = [(i, t, p, cfg, seed + i) for i, (t, p) in enumerate(samples)]

    if jobs and jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        out = []
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for r in ex.map(_worker, work):
                out.append(r)
                if verbose:
                    print(f"[{len(out)}/{len(work)}] {time.time() - t0:6.1f}s "
                          f"elapsed  eta_v {r['eta_v']:.2f}%  "
                          f"conv {r['converged']}  "
                          f"max gap {r['delta2_um'].max():.1f} um")
        return sorted(out, key=lambda r: r["sample"])

    out = []
    for w in work:
        t0 = time.time()
        r = _worker(w)
        out.append(r)
        if verbose:
            print(f"[{r['sample'] + 1}/{len(work)}] {time.time() - t0:5.1f}s  "
                  f"eta_v {r['eta_v']:.2f}%  conv {r['converged']}  "
                  f"max gap {r['delta2_um'].max():.1f} um")
    return out
