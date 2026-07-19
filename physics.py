"""
The governing equation, built up from Eq. (7)-(14) rather than copied from
Eq. (16).

WHY NOT Eq. (16): as printed it does not reduce to Eq. (15).
  * A3 carries a leading minus. Expanding Eq. (15), the term linear in
    delta2 is  +(B/V) * pi d omega R tan(beta) sin(phi_i) / 2 * delta2.
    Sign check: on the discharge stroke sin(phi)>0, so v_p>0, so the drag
    term -pi d delta2 v_p / 2 REDUCES leakage out of the chamber, so it
    must RAISE dp/dt. Positive. Eq. (16) says negative.
  * B1 and B2 are missing the B/V prefactor that every other term carries.
  * B2 enters as +B2 p^(1/2); Eq. (13)-(14) give dp/dt = (B/V)(... - Q_out),
    so it must be negative.
Typesetting slip or PDF-extraction artefact - either way Eq. (15) is what
follows from mass conservation, so that is what gets implemented here.

Units are SI throughout: Pa, m, s, m^3/s, Pa/s.

Works with torch tensors (autograd-safe) or numpy scalars.
"""
import math
import torch


# ----------------------------------------------------------------------
# kinematics
# ----------------------------------------------------------------------
def piston_phase(t, cfg, phi0):
    """phi_i(t) = omega t + phi0 + i*alpha   ->  (N, Z)"""
    i = torch.arange(cfg.Z, dtype=t.dtype, device=t.device)
    return cfg.omega * t.reshape(-1, 1) + phi0 + i * cfg.alpha


def discharge_mask(phi, sharpness=0.0):
    """
    O(t) = sign(ReLU(sin phi)): 1 in the discharge zone, else 0.

    sharpness > 0 replaces the hard switch with sigmoid(k sin phi). The hard
    mask has zero gradient w.r.t. phi0 almost everywhere, which starves the
    learnable phase. Anneal sharpness -> inf (or just use ~50) during training.
    """
    s = torch.sin(phi)
    if sharpness and sharpness > 0:
        return torch.sigmoid(sharpness * s)
    return (s > 0).to(phi.dtype)


def contact_length(phi, cfg):
    """l1 = l_max - R(1 + cos phi) tan(beta)   [m], clamped away from zero."""
    l1 = cfg.l_max - cfg.R * (1.0 + torch.cos(phi)) * math.tan(cfg.beta)
    return torch.clamp(l1, min=1e-4)


# ----------------------------------------------------------------------
# flows
# ----------------------------------------------------------------------
def Q_theoretical(phi, mask, cfg):
    """Eq. (8): sum over pistons of (pi d^2/4) omega R tan(beta) sin(phi_i) O_i."""
    k = cfg.A_piston * cfg.omega * cfg.R * math.tan(cfg.beta)
    return (k * torch.sin(phi) * mask).sum(dim=1, keepdim=True)


def Q_slipper(p, mask, cfg):
    """Eq. (9), orifice-fed slipper pocket. delta1 fixed -> pressure-linear."""
    num = math.pi * cfg.d_d ** 4 * cfg.delta1 ** 3
    den = cfg.mu * (6 * cfg.d_d ** 4 * math.log(cfg.r2 / cfg.r1)
                    + 128 * cfg.delta1 ** 3 * cfg.l_d)
    return (num / den) * (p - cfg.p_case) * mask.sum(dim=1, keepdim=True)


def Q_piston(p, phi, mask, delta2, cfg):
    """
    Eq. (10) per piston, summed over the discharge zone.

        Q_PC,i = pi d delta_i^3 (p - pc) / (12 mu l1_i)   <- Poiseuille, ~delta^3
               - pi d delta_i v_p,i / 2                   <- Couette drag, ~delta

    delta2: (Z,) tensor of per-piston radial gaps [m] - THE identified Delta.
    """
    l1 = contact_length(phi, cfg)                       # (N,Z)
    dp = (p - cfg.p_case)                               # (N,1)
    poiseuille = math.pi * cfg.d * delta2 ** 3 * dp / (12.0 * cfg.mu * l1)
    v_p = cfg.omega * cfg.R * torch.sin(phi) * math.tan(cfg.beta)
    couette = math.pi * cfg.d * delta2 * v_p / 2.0
    return ((poiseuille - couette) * mask).sum(dim=1, keepdim=True)


def Q_valveplate(p, cfg):
    """Eq. (11). delta3 fixed -> a constant conductance times (p - pc)."""
    g = (cfg.alpha_f * cfg.delta3 ** 3 / (12 * cfg.mu)) * (
        1.0 / math.log(cfg.Rv2 / cfg.Rv1) + 1.0 / math.log(cfg.Rv4 / cfg.Rv3))
    return g * (p - cfg.p_case)


def Q_relief(p, cfg):
    """Eq. (14): Q_out = Cr Ar sqrt(2p/rho)."""
    return cfg.CrAr * torch.sqrt(2.0 * torch.clamp(p, min=1.0) / cfg.rho)


# ----------------------------------------------------------------------
# THE governing equation
# ----------------------------------------------------------------------
def dpdt_rhs(t, p, delta2, phi0, cfg, sharpness=0.0):
    """
    Eq. (15):  dp/dt = (B/V) [ Q_T - Q_l - Q_out ],  Q_l = Q_CV + sum(Q_SS + Q_PC) O

    t      (N,1) seconds
    p      (N,1) Pa
    delta2 (Z,)  metres, learnable
    phi0   scalar tensor, learnable
    returns (N,1) Pa/s
    """
    phi = piston_phase(t, cfg, phi0)
    mask = discharge_mask(phi, sharpness)

    QT = Q_theoretical(phi, mask, cfg)
    Ql = Q_valveplate(p, cfg) + Q_slipper(p, mask, cfg) + Q_piston(p, phi, mask, delta2, cfg)
    Qout = Q_relief(p, cfg)
    return (cfg.B_bulk / cfg.V_ctrl) * (QT - Ql - Qout)


# ----------------------------------------------------------------------
# post-processing: Eq. (25)
# ----------------------------------------------------------------------
@torch.no_grad()
def volumetric_efficiency(delta2, phi0, cfg, n=4096):
    """eta_v = (QT - Ql)/QT * 100, averaged over one revolution."""
    t = torch.linspace(0.0, cfg.T_rev, n, dtype=delta2.dtype).reshape(-1, 1)
    p = torch.full_like(t, cfg.p_load)
    phi = piston_phase(t, cfg, phi0)
    mask = discharge_mask(phi)
    QT = Q_theoretical(phi, mask, cfg).mean()
    Ql = (Q_valveplate(p, cfg) + Q_slipper(p, mask, cfg)
          + Q_piston(p, phi, mask, delta2, cfg)).mean()
    return float(100.0 * (QT - Ql) / QT)


# ----------------------------------------------------------------------
# calibration of the two numbers the paper never gives
# ----------------------------------------------------------------------
@torch.no_grad()
def calibrate_CrAr(cfg, delta2_healthy=None, n=4096):
    """
    At steady state the mean of dp/dt is zero, so
        Cr Ar = <Q_T - Q_l> / sqrt(2 p_load / rho).
    This pins the relief valve instead of guessing it. Run once, on healthy.
    """
    dtype = torch.float64
    d2 = (torch.full((cfg.Z,), 15e-6, dtype=dtype) if delta2_healthy is None
          else torch.as_tensor(delta2_healthy, dtype=dtype))
    t = torch.linspace(0.0, cfg.T_rev, n, dtype=dtype).reshape(-1, 1)
    p = torch.full_like(t, cfg.p_load)
    phi = piston_phase(t, cfg, 0.0)
    mask = discharge_mask(phi)
    QT = Q_theoretical(phi, mask, cfg).mean()
    Ql = (Q_valveplate(p, cfg) + Q_slipper(p, mask, cfg)
          + Q_piston(p, phi, mask, d2, cfg)).mean()
    return float((QT - Ql) / math.sqrt(2.0 * cfg.p_load / cfg.rho))


def characteristic_dpdt(p_series, cfg):
    """
    Residual normaliser. The ripple lives at the piston-passing frequency, so
    |dp/dt| ~ 2 pi f_piston * (ripple amplitude). Dividing the physics residual
    by this makes lambda_phys O(1) and portable across rigs -- which is why the
    paper's lambda_phys = 1e4 is not transferable as-is.
    """
    amp = float(torch.as_tensor(p_series).std())
    return max(2 * math.pi * cfg.f_piston * amp, 1.0)
