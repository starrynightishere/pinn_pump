"""
Network and learnable physics parameters.

The feature transform is the delicate part. Sec. 3.2.1 specifies t plus
(sin, cos) at five prior frequencies omega, Z*omega, 2Z*omega, 3Z*omega,
4Z*omega, where omega is the shaft angular velocity IN RAD/S. At 1470 rpm
those are 24.5, 220.5, 441, 661.5 and 882 Hz.

Failure mode worth guarding against: if the frequencies are written as small
multiples of pi (sin(2*pi*t), sin(4*pi*t) ...) they land at 1, 2, 4, 8, 16 Hz.
Over one revolution, t spans [0, 0.041] s, so even the fastest of those
completes a quarter cycle and every feature is near-linear in t. The basis
then carries no pump physics at all and the fit is unrecoverable.
"""
import math
import torch
import torch.nn as nn


class HarmonicFeatures(nn.Module):
    """
    t (N,1) [s] -> (N, 1 + 2*n_freqs) using the pump's own frequencies.

    basis="paper":       {w, Zw, 2Zw, 3Zw, 4Zw}     (Sec. 3.2.1, 11 inputs)
    basis="shaft_order": {w, 2w, 3w, ..., k*w}      (rig-adapted)

    WHY THE RIG-ADAPTED BASIS. Z=9 is odd, so the kinematic flow ripple of a
    healthy pump appears only at EVEN multiples of Z*omega (441, 882, 1323 Hz
    at 1470 rpm) -- there is no line at Z*omega itself. A single worn piston
    breaks the 9-fold symmetry, and that asymmetry radiates as a comb at LOW
    SHAFT ORDERS: 24.5, 49, 73.5, 98 Hz ... At fs = 1000 Hz, 97.6% of the
    wear-signature power falls below Nyquist, while three of the paper's five
    frequencies (3Zw = 661 Hz, 4Zw = 882 Hz and the harmonics of 2Zw) fall
    above it and alias. The shaft-order comb spans the ripple line too, since
    2Zw = 18*w is just order 18.
    """

    def __init__(self, cfg):
        super().__init__()
        if cfg.basis == "shaft_order":
            k = cfg.n_orders
            if k < cfg.max_order:
                print(f"[features] Nyquist {cfg.fs/2:g} Hz caps shaft orders at "
                      f"{k} (asked {cfg.max_order}).")
            freqs = [j * cfg.omega for j in range(1, k + 1)]
        else:
            n = min(cfg.n_harmonics, cfg.usable_harmonics)
            if n < cfg.n_harmonics:
                print(f"[features] fs={cfg.fs:g} Hz gives Nyquist {cfg.fs/2:g} Hz; "
                      f"{cfg.n_harmonics}Z*omega = {cfg.n_harmonics*cfg.f_piston:.0f} Hz "
                      f"is above it. Truncating to n={n}.")
            freqs = [cfg.omega] + [k * cfg.Z * cfg.omega for k in range(1, n + 1)]

        self.register_buffer("w", torch.tensor(freqs, dtype=torch.float64))
        self.T = cfg.n_rev_per_sample * cfg.T_rev   # scale t to O(1) for tanh
        self.out_dim = 1 + 2 * len(freqs)
        if self.out_dim > 0.5 * cfg.sample_len:
            print(f"[features] WARNING: {self.out_dim} basis functions for "
                  f"{cfg.sample_len} points. The net can interpolate the noise "
                  f"and dp/dt will be meaningless. Raise n_rev_per_sample or "
                  f"lower max_order.")

    def forward(self, t):
        wt = t.reshape(-1, 1) * self.w.to(t.dtype)
        return torch.cat([t.reshape(-1, 1) / self.T,
                          torch.sin(wt), torch.cos(wt)], dim=1)


class PressureNet(nn.Module):
    """
    p_hat(t) = p_mean + p_scale * MLP(features(t))

    The affine head keeps the network output O(1) while the physics residual
    still sees pressure in Pa. Pressure must not be z-scored upstream: Eq. (15)
    is dimensional, and a standardised target silently rescales B/V, mu and
    every gap being identified.
    """

    def __init__(self, cfg, p_mean, p_scale):
        super().__init__()
        self.feat = HarmonicFeatures(cfg)
        dims = [self.feat.out_dim] + list(cfg.layers)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.Tanh()]
        layers += [nn.Linear(dims[-1], 1)]
        self.mlp = nn.Sequential(*layers)
        self.register_buffer("p_mean", torch.tensor(float(p_mean)))
        self.register_buffer("p_scale", torch.tensor(float(p_scale)))

    def forward(self, t):
        u = self.mlp(self.feat(t))
        return self.p_mean.to(u.dtype) + self.p_scale.to(u.dtype) * u


class PhysicalParams(nn.Module):
    """
    Delta = {delta2_i}, i = 1..Z, plus the learnable initial phase phi0.

    Optimised through a sigmoid so the box constraint [delta_min, delta_max]
    is enforced by construction rather than by clipping, and so a single
    learning rate is meaningful: a raw gap is ~1e-4 m, so Adam at lr=1e-4 on
    it would move it 100% per step.
    """

    def __init__(self, cfg):
        super().__init__()
        self.lo, self.hi = cfg.delta2_min, cfg.delta2_max
        z0 = (cfg.delta2_init - self.lo) / (self.hi - self.lo)
        z0 = min(max(z0, 1e-3), 1 - 1e-3)
        logit = math.log(z0 / (1 - z0))
        self.theta = nn.Parameter(torch.full((cfg.Z,), logit, dtype=torch.float64))
        self.phi0_raw = nn.Parameter(torch.zeros((), dtype=torch.float64))

    @property
    def delta2(self):
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.theta)

    @property
    def phi0(self):
        return self.phi0_raw

    def report(self):
        return (self.delta2.detach().cpu().numpy() * 1e6,      # um
                float(self.phi0.detach()) % (2 * math.pi))
