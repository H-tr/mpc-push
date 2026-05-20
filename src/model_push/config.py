"""CLI configuration dataclasses (tyro-compatible)."""
from __future__ import annotations
from dataclasses import dataclass, field

from .physics.pusher_primitive import PrimitiveConfig
from .planning.action_sampler import SamplerConfig
from .planning.cost import CostConfig
from .planning.mppi import MppiConfig


@dataclass
class SceneCfg:
    object: str = "003_cracker_box"
    """YCB object id, e.g. '003_cracker_box', '005_tomato_soup_can'."""
    density_override: float | None = 120.0
    """If set, override the YCB density (kg/m^3) for stability. Default 120
    gives a ~300g cracker box. Use None to use the YCB metadata density."""
    n_polygon_points: int = 64
    """Number of contact candidates on the object's support polygon."""
    polygon_z_offset: float = 0.005
    """Z offset above z_min for support polygon slicing (object frame)."""
    settle_steps: int = 300
    """Native MuJoCo steps to settle the object on the table before MJX."""
    pusher_radius: float = 0.02
    """Sphere pusher radius (m). Must match PrimitiveConfig.sphere_radius."""


@dataclass
class RunCfg:
    goal_xy: tuple[float, float] = (0.1, 0.0)
    goal_yaw: float = 0.0  # rad
    max_mpc_iter: int = 15
    """Stop after this many outer MPC iterations even if not converged."""
    pos_tol: float = 0.01   # m
    yaw_tol: float = 0.087  # rad (~5°)
    seed: int = 0
    rerun: bool = False
    """Enable rerun.io visualization (writes to a .rrd file or live server)."""
    rerun_addr: str | None = None
    """If set, connect to a running rerun viewer at this addr:port (e.g.
    127.0.0.1:9876). Otherwise just spawn the viewer."""
    rerun_save: str | None = None
    """If set, save rerun stream to this .rrd path instead of live viewer."""
    viewer: bool = False
    """After solving, launch mujoco.viewer to play back the executed trajectory."""
    jit_warmup: bool = False
    """If True, run one MPPI optimization before the main loop purely to warm
    the JIT cache, so the first real iter doesn't pay the compile cost."""


@dataclass
class CLI:
    scene: SceneCfg = field(default_factory=SceneCfg)
    mppi: MppiConfig = field(default_factory=MppiConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    primitive: PrimitiveConfig = field(default_factory=PrimitiveConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    run: RunCfg = field(default_factory=RunCfg)
