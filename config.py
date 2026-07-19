"""
Single source of truth for physical and numerical constants.

Provenance tag on each field:
  [PAPER]   stated in Wang et al. 2023
  [DERIVED] computed from a stated quantity (derivation in the comment)
  [ASSUMED] not in the paper - needs a measurement, a datasheet, or calibration
  [RIG]     property of the test bench

Every [ASSUMED] value is a plausible placeholder, not a measurement. Absolute
gap values in um mean nothing until they are replaced with real numbers.
Run `simulate.py calibrate` before quoting any figure.
"""
from dataclasses import dataclass, field
import math


@dataclass
class Config:
    # ================================================================
    # 1. RIG / ACQUISITION
    # ================================================================
    rpm: float = 1470.0              # [RIG] shaft speed. VERIFY from the FFT, not the nameplate.
    fs: float = 1000.0               # [RIG] sampling rate. VERIFY from diff(Time) in audit_data.py
    p_load: float = 6.0e6            # [RIG] mean discharge pressure [Pa]. VERIFY from data.
    p_case: float = 0.15e6           # [RIG] case drain pressure [Pa]
    pressure_col: str = "DPS"
    time_col: str = "Time"
    pressure_to_pa: float = 1.0e5    # [RIG] CSV pressure unit -> Pa (1e5 if bar, 1e6 if MPa, 1.0 if Pa)
    time_to_s: float = 1.0           # [RIG] CSV time unit -> s (1e-3 if ms, 1/fs if sample index)

    # ================================================================
    # 2. PUMP GEOMETRY
    # ================================================================
    Z: int = 9                       # [PAPER] pistons
    d: float = 12.5e-3               # [PAPER] piston / bore nominal diameter (Fig. 18)
    V_disp: float = 18e-6            # [PAPER] displacement, m^3/rev (18 mL/r, A10VSO18)
    beta_deg: float = 17.5           # [ASSUMED] swashplate angle at full stroke
    # [DERIVED] V_disp = Z * (pi d^2/4) * 2R tan(beta)  ->  2R tan(beta) = 16.30 mm
    #           beta=17.5 deg  ->  R = 25.84 mm
    R: float = 25.84e-3
    l_max: float = 32.0e-3           # [ASSUMED] piston/bore contact length at BDC

    # --- slipper/swashplate pair (HELD FIXED, not identified) --------
    delta1: float = 12.0e-6          # [ASSUMED] slipper gap
    d_d: float = 1.0e-3              # [ASSUMED] central slot orifice diameter
    l_d: float = 3.0e-3              # [ASSUMED] central slot orifice depth
    r1: float = 4.5e-3               # [ASSUMED] slipper chamber inner radius
    r2: float = 9.0e-3               # [ASSUMED] slipper chamber outer radius

    # --- cylinder block/valve plate pair (HELD FIXED) ----------------
    delta3: float = 10.0e-6          # [ASSUMED] valve plate gap
    alpha_f_deg: float = 140.0       # [ASSUMED] port envelope angle
    Rv1: float = 16.0e-3             # [ASSUMED] inner seal belt, internal radius
    Rv2: float = 19.0e-3             # [ASSUMED] inner seal belt, external radius
    Rv3: float = 25.0e-3             # [ASSUMED] outer seal belt, internal radius
    Rv4: float = 28.0e-3             # [ASSUMED] outer seal belt, external radius

    # ================================================================
    # 3. FLUID + DOWNSTREAM  -- these two dominate everything
    # ================================================================
    mu: float = 0.030                # [ASSUMED] dynamic viscosity [Pa s] (ISO VG46 @ ~50 C)
    rho: float = 870.0               # [ASSUMED] density [kg/m^3]
    B_bulk: float = 1.4e9            # [ASSUMED] effective bulk modulus [Pa]
    V_ctrl: float = 6.4e-5           # [ASSUMED->CALIBRATE] outlet control volume [m^3]
    #   B/V sets the ripple amplitude. CALIBRATE it against the healthy signal.
    CrAr: float = 3.755e-6           # [ASSUMED->CALIBRATE] Cr*Ar of the relief valve [m^2]
    #   CALIBRATE from the mean flow balance: CrAr = <QT - Ql> / sqrt(2 p_load/rho)

    # ================================================================
    # 4. IDENTIFIED PARAMETERS (Delta)
    # ================================================================
    delta2_init: float = 200e-6      # [PAPER] nominal init, 200 um
    delta2_min: float = 10e-6        # [PAPER] search space [10, 390] um ...
    delta2_max: float = 500e-6       # ... WIDENED: the 400 um class sits outside the paper's box

    # ================================================================
    # 5. NETWORK / TRAINING
    # ================================================================
    layers: tuple = (128, 128, 128, 11)   # [PAPER] 11-128-128-128-11-1, tanh
    n_harmonics: int = 4             # [PAPER] n=4 -> freqs {w, Zw, 2Zw, 3Zw, 4Zw} -> 11 inputs
    #   auto-truncated at Nyquist in model.py -- at fs=1000 Hz only n=2 survives (7 inputs)

    basis: str = "shaft_order"       # "paper" | "shaft_order"  -- see model.py
    #   Z=9 is ODD, so the kinematic flow ripple sits at EVEN multiples of
    #   Z*omega (441, 882, 1323 Hz) and there is NO line at Z*omega itself.
    #   A single worn piston breaks the 9-fold symmetry and radiates at LOW
    #   SHAFT ORDERS instead: 24.5, 49, 73.5, 98 Hz ... At fs=1000 Hz, 97.6%
    #   of that signature power is below Nyquist. So the shaft-order basis
    #   captures the wear signature this rig can actually resolve, while the
    #   paper's basis puts 3 of its 5 frequencies above Nyquist here.
    max_order: int = 20              # highest shaft order kept (<= fs/2/f_shaft)

    n_rev_per_sample: int = 5        # [DEVIATION] paper uses 1 revolution (819 pts).
    #   One revolution here is only 41 points -- fewer than the basis functions,
    #   so the net would interpolate the noise and dp/dt would be meaningless.
    #   5 revolutions = ~204 points keeps the fit over-determined. Speed drift
    #   caps this; rpm must be verified from the data first.
    lr: float = 1e-4                 # [PAPER]
    lr_phys: float = 1e-2            # [DEVIATION] separate lr for the latent physical params
    lambda_fft: float = 0.01         # [PAPER]
    lambda_phys: float = 1.0         # [DEVIATION] paper uses 1e4 on UNNORMALISED residual;
    #   we normalise the residual by a characteristic dp/dt, so start at ~1 and sweep
    pretrain_epochs: int = 10_000    # [PAPER]
    train_epochs: int = 50_000       # [PAPER]
    callback_every: int = 200        # [PAPER]
    seed: int = 0
    dtype: str = "float64"           # [DEVIATION] residual spans many decades -> float64, CPU
    device: str = "cpu"              # M1: MPS has no float64; tiny batches -> CPU wins anyway

    # ---------------- derived ----------------
    @property
    def beta(self) -> float:
        return math.radians(self.beta_deg)

    @property
    def alpha_f(self) -> float:
        return math.radians(self.alpha_f_deg)

    @property
    def omega(self) -> float:
        """Shaft angular velocity [rad/s]."""
        return 2 * math.pi * self.rpm / 60.0

    @property
    def f_shaft(self) -> float:
        return self.rpm / 60.0

    @property
    def f_piston(self) -> float:
        """Piston-passing (pump) frequency [Hz]."""
        return self.Z * self.f_shaft

    @property
    def alpha(self) -> float:
        """Angular pitch between neighbouring pistons [rad]."""
        return 2 * math.pi / self.Z

    @property
    def T_rev(self) -> float:
        return 60.0 / self.rpm

    @property
    def samples_per_rev(self) -> float:
        """Paper Eq. (24): l_s = Fs * 60 / omega_s."""
        return self.fs * 60.0 / self.rpm

    @property
    def A_piston(self) -> float:
        return math.pi * self.d ** 2 / 4.0

    @property
    def Q_theo_mean(self) -> float:
        """Mean theoretical delivery [m^3/s]."""
        return self.V_disp * self.rpm / 60.0

    @property
    def usable_harmonics(self) -> int:
        """How many multiples of the piston frequency fit under Nyquist."""
        return int(self.fs / 2.0 // self.f_piston)

    @property
    def n_orders(self) -> int:
        """Shaft orders resolvable below Nyquist, capped by max_order."""
        return max(1, min(self.max_order, int(self.fs / 2.0 // self.f_shaft)))

    @property
    def sample_len(self) -> int:
        """Points per fitted sample."""
        return int(round(self.n_rev_per_sample * self.samples_per_rev))

    @property
    def feature_dim(self) -> int:
        if self.basis == "shaft_order":
            return 1 + 2 * self.n_orders
        n = min(self.n_harmonics, self.usable_harmonics)
        return 1 + 2 * (1 + n)   # t, then (sin,cos) of w, Zw, 2Zw, ... nZw


CFG = Config()
