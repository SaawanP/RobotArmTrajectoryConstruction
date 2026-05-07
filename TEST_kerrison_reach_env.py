"""TEST_kerrison_reach_env.py

Isaac Lab DirectRLEnv for the Kerrison reach task.

Defines:
- KerrisonReachEnvCfg (DirectRLEnvCfg)
- KerrisonReachEnv (DirectRLEnv)

This module is imported by the training and play scripts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence as SeqType
from typing import Tuple

import numpy as np
import torch
from torch import Tensor

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from isaacsim.storage.native import get_assets_root_path
import isaacsim.core.experimental.utils.stage as stage_utils
from pxr import UsdGeom, Gf, Usd


# ----------------------------------------------------------------------------
# Asset paths (must match your IK script)
# ----------------------------------------------------------------------------

ASSETS_ROOT = get_assets_root_path()
DEFAULT_ENV_USD = ASSETS_ROOT + "/Isaac/Environments/Grid/default_environment.usd"
PROPS_ASSETS_DIR = ASSETS_ROOT + "/Isaac/Environments/Office/Props"
TABLE_B_USD = PROPS_ASSETS_DIR + "/SM_TableB.usd"
BENCH_USD = PROPS_ASSETS_DIR + "/SM_TableRound_module.usd"

MIE1075_ASSETS_DIR = "C:/IsaacLabRelated/IsaacLab_VENV/MIE1075_Code/Initial_Attempt"
SKULL_USD = MIE1075_ASSETS_DIR + "/Skull.usd"
FRANKA_KERRISON_USD = MIE1075_ASSETS_DIR + "/Franka_Kerrison.usd"


# ----------------------------------------------------------------------------
# Scene layout parameters (copied from your IK script)
# ----------------------------------------------------------------------------

# Skull origin in world frame before scaling
SKULL_OFFSET = np.array([-0.06269, 0.10607, 1.0079], dtype=float)  # body frame origin

# IK target expressed in the skull's body frame
IK_TARGET_LOCAL = np.array([0.6, -0.6, 1.0], dtype=float)

# Bench transform
BENCH_TRANSLATE = (0.0, 0.0, 0.75395)
BENCH_ROTATE_XYZ = (0.0, 0.0, 90.0)
BENCH_SCALE = (0.2, 0.2, 0.4)

# Skull outer XForm scale
SKULL_SCALE = (0.1, 0.1, 0.1)

# Franka base pose (outer XForm in IK script)
FRANKA_BASE_TRANSLATE = (0.0, 0.5365, 0.74905)
FRANKA_BASE_ROTATE_XYZ = (0.0, 0.0, -90.0)

# IK target sphere radius
IK_TARGET_RADIUS = 0.04

# --- Kerrison tip helpers (env_0 USD-based) -----------------------------------

# Relative USD paths under each env root
_LINK7_REL_PATH = "/Franka_Kerrison/franka_01/panda_link7"
_KERRISON_TIP_REL_PATH = "/Franka_Kerrison/franka_01/panda_kerrison/Kerrison_Tip"


def _quat_to_rot_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to a 3×3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,):
        return np.eye(3, dtype=np.float64)

    w, x, y, z = q
    n = np.linalg.norm(q)
    if n == 0.0:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n

    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),     2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),     1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _compute_tip_offset_link7_from_stage() -> np.ndarray:
    """Compute Kerrison_Tip local offset in panda_link7 frame for env_0.

    Returns:
        offset_local: (3,) numpy array in link7 local coordinates.
    """
    stage = stage_utils.get_current_stage()

    env0_prefix = "/World/envs/env_0"
    link7_path = env0_prefix + _LINK7_REL_PATH
    tip_path = env0_prefix + _KERRISON_TIP_REL_PATH

    link7_prim = stage.GetPrimAtPath(link7_path)
    tip_prim = stage.GetPrimAtPath(tip_path)

    if not link7_prim.IsValid() or not tip_prim.IsValid():
        print(
            "[KerrisonReachEnv] Could not find panda_link7 or Kerrison_Tip prim; "
            "using default offset [0, 0, 0.06] in link7 frame."
        )
        return np.array([0.0, 0.0, 0.06], dtype=np.float64)

    link7_xf = UsdGeom.Xformable(link7_prim)
    tip_xf = UsdGeom.Xformable(tip_prim)

    T_link7 = link7_xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    T_tip = tip_xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    p_link7 = np.array(T_link7.ExtractTranslation(), dtype=np.float64)
    p_tip = np.array(T_tip.ExtractTranslation(), dtype=np.float64)

    # World-space offset from link7 origin to Kerrison tip sphere center
    offset_world = p_tip - p_link7

    q_link7 = T_link7.ExtractRotationQuat()
    q_np = np.array([q_link7.GetReal(), *q_link7.GetImaginary()], dtype=np.float64)
    R_link7 = _quat_to_rot_matrix(q_np)

    # Convert world offset into link7 local coordinates
    offset_local = R_link7.T @ offset_world

    print(f"[KerrisonReachEnv] Kerrison tip local offset (link7 frame): {offset_local}")
    return offset_local


def _set_xform(prim_path: str, translate=None, rotate_xyz=None, scale=None) -> None:
    """Set translate / rotate / scale on a USD prim."""
    stage = stage_utils.get_current_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        print(f"[KerrisonReachEnv] _set_xform: prim not found at {prim_path}")
        return
    xform_api = UsdGeom.XformCommonAPI(prim)
    if translate is not None:
        xform_api.SetTranslate(Gf.Vec3d(*translate))
    if rotate_xyz is not None:
        xform_api.SetRotate(Gf.Vec3f(*rotate_xyz))
    if scale is not None:
        xform_api.SetScale(Gf.Vec3f(*scale))


def _create_ik_target_marker_for_env(env_root: str) -> None:
    """Create /IK_Target sphere under env_root/Skull."""
    stage = stage_utils.get_current_stage()
    skull_prim_path = f"{env_root}/Skull"
    skull_prim = stage.GetPrimAtPath(skull_prim_path)
    if not skull_prim.IsValid():
        print(f"[KerrisonReachEnv] Skull prim not found at {skull_prim_path}; cannot create IK target.")
        return

    prim_path = f"{skull_prim_path}/IK_Target"
    sphere = UsdGeom.Sphere.Define(stage, prim_path)
    sphere.CreateRadiusAttr(IK_TARGET_RADIUS)
    sphere.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.0, 0.0)])  # red

    # Position in skull body frame (same as IK_TARGET_LOCAL)
    xform_api = UsdGeom.XformCommonAPI(stage.GetPrimAtPath(prim_path))
    xform_api.SetTranslate(Gf.Vec3d(*IK_TARGET_LOCAL))


# ----------------------------------------------------------------------------
# Robot configuration
# ----------------------------------------------------------------------------

def _yaw_to_quat(yaw: float) -> torch.Tensor:
    """Return quaternion [w, x, y, z] for a pure yaw (about +Z) rotation."""
    half = yaw * 0.5
    w = math.cos(half)
    z = math.sin(half)
    return torch.tensor([w, 0.0, 0.0, z], dtype=torch.float32)


FRANKA_BASE_OFFSET_T = torch.tensor(FRANKA_BASE_TRANSLATE, dtype=torch.float32)
FRANKA_BASE_YAW_DEG = FRANKA_BASE_ROTATE_XYZ[2]
FRANKA_BASE_ROT_T = _yaw_to_quat(math.radians(FRANKA_BASE_YAW_DEG))


KERRISON_ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=FRANKA_KERRISON_USD,
        activate_contact_sensors=True,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={
            "panda_joint1": 0.0,
            "panda_joint2": 0.0,
            "panda_joint3": 0.0,
            "panda_joint4": -1.2,
            "panda_joint5": 0.0,
            "panda_joint6": 1.0,
            "panda_joint7": 0.1,
        },
    ),
    actuators={
        "panda_arm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-7]"],
            effort_limit_sim=1000.0,
            stiffness=2000.0,  # give the arm some positional rigidity
            damping=150.0,    # more damping to avoid oscillations
        )
    },
)

# Analytic env_0 world position of IK target (for logging only)
_SKULL_SCALE_UNIFORM = SKULL_SCALE[0]
_TARGET_WORLD_ANALYTIC = SKULL_OFFSET + _SKULL_SCALE_UNIFORM * IK_TARGET_LOCAL


# ----------------------------------------------------------------------------
# Environment configuration
# ----------------------------------------------------------------------------
@configclass
class KerrisonSceneCfg(InteractiveSceneCfg):
    """Interactive scene config (no explicit contact sensor).

    We approximate table collisions geometrically using the Franka link
    positions and pre-computed table/bench AABBs (axis-aligned bounding boxes).
    """
    pass



@configclass
class KerrisonReachEnvCfg(DirectRLEnvCfg):
    """Config for Kerrison reach RL environment."""

    # Per-env space sizes
    action_space: int = 7
    observation_space: int = 13
    state_space: int = 0

    # Timing
    decimation: int = 4
    episode_length_s: float = 7.0           # s attempts as discussed
    sim_dt: float = 1.0 / 240.0
    sim: SimulationCfg = SimulationCfg(dt=sim_dt, render_interval=decimation)

    # Scene / multi-env
    scene: KerrisonSceneCfg = KerrisonSceneCfg(
        num_envs=16,
        env_spacing=1.5,
        replicate_physics=True,
    )

    # Articulation
    robot_cfg: ArticulationCfg = KERRISON_ROBOT_CFG.replace(
        prim_path="/World/envs/env_.*/Franka_Kerrison"
    )

    # Reward parameters
    success_tolerance: float = 0.005

    # Distance shaping: uses exp(-distance_decay * distance)
    distance_scale: float = 2.0
    distance_decay: float = 10.0  # tune 5–20

    # Orientation shaping: exp(-orientation_decay * (1 - cos(theta)))
    orientation_penalty_scale: float = 0.01
    orientation_decay: float = 4.0  # tune 2–8

    # Action penalty remains quadratic (no extra decay needed here)
    action_penalty_scale: float = 0.1

    # Posture freezing: quadratic penalty on deviations from the pose
    # that first reached the target (used to encourage holding still).
    posture_penalty_scale: float = 1.0


    # Height shaping: exp-based penalty on dropping below the skull
    height_penalty_scale: float = 5.0
    height_penalty_decay: float = 5.0  # how sharply height penalty grows with error

    # Progress (change in shaped potential) and success bonus
    progress_scale: float = 5.0        # weight for step-to-step distance improvement
    success_reward: float = 400.0      # terminal bonus when ending inside success_tolerance
    success_time_decay: float = 0.8    # decays success reward over episode time

    # Penalty if an env ever enters the success region but finishes outside it
    leave_success_penalty: float = 10.0  # tune as needed (0.0 = no penalty)

    # For logging in the training script (env_0 world frame)
    target_tip_position_world: Tuple[float, float, float] = tuple(_TARGET_WORLD_ANALYTIC.tolist())


# ----------------------------------------------------------------------------
# Environment implementation
# ----------------------------------------------------------------------------

class KerrisonReachEnv(DirectRLEnv):
    """RL env where the Kerrison tip reaches the same IK target as in TEST_Surgery_Policy.

    The static layout (grid env, SM_TableB, SM_TableRound_module, Skull, IK_Target)
    is created under /World/envs/env_0, then cloned to env_1..N-1. The target
    position for each env is env_origins[i] + local_offset_from_env0, so it is
    always aligned with that env's skull sphere.
    """

    cfg: KerrisonReachEnvCfg

    def __init__(self, cfg: KerrisonReachEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Multi-env articulation view
        self.franka: Articulation = self.scene.articulations["franka_kerrison"]
        self.joint_pos: torch.Tensor = self.franka.data.joint_pos
        self.joint_vel: torch.Tensor = self.franka.data.joint_vel

        # NEW: buffers for shaping rewards based on progress
        self._prev_distance = torch.zeros(self.scene.num_envs, device=self.device)
        self._prev_ee_pos = torch.zeros(self.scene.num_envs, 3, device=self.device)

        # Arm DOFs and default pose (used for control; no global posture penalty now)
        arm_dof_indices, _ = self.franka.find_joints("panda_joint[1-7]")
        self._arm_dof_indices = arm_dof_indices
        # [num_envs, 7] default arm joint positions, on the same device as joint_pos
        self._default_arm_joint_pos = (
            self.franka.data.default_joint_pos[:, self._arm_dof_indices]
            .clone()
            .to(self.joint_pos.device)
        )

        # Per-env "frozen" arm pose used to keep the posture that reached the target.
        # When an env first enters the success region, we snapshot its arm joints and
        # later penalize deviations from that frozen pose. This is reset each episode.
        num_envs = self.scene.num_envs
        self._frozen_arm_joint_pos = torch.zeros(
            (num_envs, len(self._arm_dof_indices)), device=self.device, dtype=torch.float32
        )
        self._frozen_pose_active = torch.zeros(num_envs, device=self.device, dtype=torch.bool)

        # NEW: track whether each env has *ever* reached success this episode
        self._ever_success = torch.zeros(
            num_envs, device=self.device, dtype=torch.bool
        )
        
        # NEW: joint position targets start at default pose
        # shape: [num_envs, 7]
        self._joint_pos_target = self._default_arm_joint_pos.clone()

        # NEW: simple symmetric joint limits around default (approximate, safe)
        # You can tune these ranges per joint if needed.
        joint_range = torch.tensor(
            [2.5, 1.5, 2.5, 2.0, 2.5, 2.0, 2.5],
            device=self.device,
            dtype=torch.float32,
        )
        # Use env 0's default as center for all envs
        default_center = self._default_arm_joint_pos[0]
        self._joint_min = (default_center - joint_range).unsqueeze(0).expand_as(self._joint_pos_target)
        self._joint_max = (default_center + joint_range).unsqueeze(0).expand_as(self._joint_pos_target)

        # --- NEW: link7 index and Kerrison_Tip offset (link7 frame) ----------
        # panda_link7 body index in the articulation (shared across envs)
        link7_indices, _ = self.franka.find_bodies("panda_link7")
        if len(link7_indices) == 0:
            raise RuntimeError("KerrisonReachEnv: could not find body 'panda_link7' in Franka_Kerrison.")
        self._link7_body_index = int(link7_indices[0])

        # Fixed local offset from link7 origin to Kerrison_Tip prim (env_0 USD)
        tip_offset_local_np = _compute_tip_offset_link7_from_stage()
        self._tip_offset_link7 = torch.tensor(
            tip_offset_local_np, device=self.device, dtype=torch.float32
        )

        # Compute target local offset from env_0's IK_Target prim
        self._target_local_offset = self._compute_target_offset_from_stage()


        # Per-env world-frame target positions
        self._update_target_world_positions()

        # Buffer for last actions
        self._last_actions: torch.Tensor | None = None

    # ---------------- Gymnasium-style wrappers ----------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = super().reset(seed=seed, options=options)
        if isinstance(obs, dict):
            obs_out = obs.get("policy", next(iter(obs.values())))
        else:
            obs_out = obs
        return obs_out, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if isinstance(obs, dict):
            obs_out = obs.get("policy", next(iter(obs.values())))
        else:
            obs_out = obs
        return obs_out, reward, terminated, truncated, info

    # ---------------- Scene creation ----------------
    def _setup_scene(self) -> None:
        """Create env_0 scene identical (geometrically) to the IK script and clone it."""
        # 1) Articulation from config
        franka = Articulation(self.cfg.robot_cfg)

        # 2) Build /World/envs/env_0 as the source env
        stage = stage_utils.get_current_stage()
        source_env_path = "/World/envs/env_0"

        # Ensure env_0 root exists
        if not stage.GetPrimAtPath(source_env_path).IsValid():
            stage.DefinePrim(source_env_path, "Xform")

        # 2a) Default grid environment
        stage_utils.add_reference_to_stage(
            usd_path=DEFAULT_ENV_USD,
            path=f"{source_env_path}/ground",
        )

        # 2b) Rectangular table (SM_TableB)
        stage_utils.add_reference_to_stage(TABLE_B_USD, f"{source_env_path}/SM_TableB")
        _set_xform(
            f"{source_env_path}/SM_TableB",
            translate=(0.0, 0.0, 0.0),
            rotate_xyz=(0.0, 0.0, 0.0),
            scale=(1.0, 0.5, 1.0),
        )
        _set_xform(
            f"{source_env_path}/SM_TableB/SM_TableB",
            scale=(0.01, 0.01, 0.01),
        )

        # 2c) Round bench
        stage_utils.add_reference_to_stage(BENCH_USD, f"{source_env_path}/SM_TableRound_module")
        _set_xform(
            f"{source_env_path}/SM_TableRound_module",
            translate=BENCH_TRANSLATE,
            rotate_xyz=BENCH_ROTATE_XYZ,
            scale=BENCH_SCALE,
        )
        _set_xform(
            f"{source_env_path}/SM_TableRound_module/SM_TableRound_module",
            scale=(0.01, 0.01, 0.01),
        )

        # 2d) Skull
        stage_utils.add_reference_to_stage(SKULL_USD, f"{source_env_path}/Skull")
        _set_xform(
            f"{source_env_path}/Skull",
            translate=tuple(SKULL_OFFSET),
            rotate_xyz=(0.0, 0.0, 0.0),
            scale=SKULL_SCALE,
        )

        # 2e) IK target marker
        _create_ik_target_marker_for_env(source_env_path)

        # 3) Clone env_0 across envs
        self.scene.clone_environments(copy_from_source=True)

        # 4) Register articulation in scene
        self.scene.articulations["franka_kerrison"] = franka

        # 5) Dome light (global)
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)


    # ---------------- Target helpers ----------------
    def _compute_target_offset_from_stage(self) -> torch.Tensor:
        """Read env_0's IK_Target world position and convert to env-local offset.

        Returns:
            local_offset: [3] tensor such that for each env i:

                target_world[i] = env_origins[i] + local_offset

        which is exactly what you want: same relative position to skull in each env.
        """
        stage = stage_utils.get_current_stage()
        prim_path = "/World/envs/env_0/Skull/IK_Target"
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            print(f"[KerrisonReachEnv] IK_Target not found at {prim_path}; using analytic position.")
            world_pos_np = _TARGET_WORLD_ANALYTIC
        else:
            xform = UsdGeom.Xformable(prim)
            m = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = m.ExtractTranslation()
            world_pos_np = np.array([t[0], t[1], t[2]], dtype=float)

        env_origins = self.scene.env_origins.to(self.device)
        origin0 = env_origins[0]
        world_pos = torch.tensor(world_pos_np, dtype=torch.float32, device=self.device)
        return world_pos - origin0

    def _update_target_world_positions(self) -> None:
        """Update per-env world-frame target positions: env_origins + local_offset."""
        env_origins = self.scene.env_origins.to(self.device)
        # Broadcast add: (num_envs,3) + (3,) -> (num_envs,3)
        self._target_tip_pos_world = env_origins + self._target_local_offset

    # ---------------- RL hooks ----------------
    def _pre_physics_step(self, actions: Tensor | None) -> None:
        if actions is None:
            self._last_actions = torch.zeros(
                (self.scene.num_envs, self.cfg.action_space),
                device=self.device,
                dtype=torch.float32,
            )
        else:
            self._last_actions = torch.clamp(actions.to(self.device), -1.0, 1.0)
        
        # NEW: update joint position targets based on actions (delta control)
        # Small step size so motion is smooth; tune as needed.
        delta_scale = 0.05  # rad per control step at |action| = 1
        self._joint_pos_target = self._joint_pos_target + delta_scale * self._last_actions

        # Clamp to joint bounds
        self._joint_pos_target = torch.max(
            torch.min(self._joint_pos_target, self._joint_max),
            self._joint_min,
        )

    def _apply_action(self) -> None:
        # Position control: track the joint position targets with the implicit actuators
        self.franka.set_joint_position_target(
            self._joint_pos_target, joint_ids=self._arm_dof_indices
        )

    def _get_observations(self) -> dict:
        ee_pos, ee_quat = self.get_tip_pose_of_kerrison()
        target_pos = self._target_tip_pos_world
        pos_error = ee_pos - target_pos
        obs = torch.cat((ee_pos, ee_quat, target_pos, pos_error), dim=-1)
        return {"policy": obs}
    
    def _get_rewards(self) -> Tensor:
        # Tip pose and target
        ee_pos, ee_quat = self.get_tip_pose_of_kerrison()
        target_pos = self._target_tip_pos_world

        # 1) Distance to target with exponential shaping using the same
        #    sphere-to-sphere distance used for logging.
        # -------------------------------------------------
        distance = self.get_tip_target_distances()  # [N], tip ↔ IK target
        # Shaped potential in [0, 1], 1 at the target and decaying with distance
        distance_shaping = torch.exp(-self.cfg.distance_decay * distance)
        # Base distance reward: 0 at the target, negative farther away.
        # Maximizing this encourages distance → 0 for each env independently.
        reward = self.cfg.distance_scale * (distance_shaping - 1.0)

        # 2) Orientation shaping: tool axis ~ world -Z with exponential decay
        # -------------------------------------------------
        tool_axis = self._compute_tool_axis_from_quat(ee_quat)          # [N,3]
        target_dir = torch.tensor(
            [0.0, 0.0, -1.0], device=self.device, dtype=tool_axis.dtype
        ).expand_as(tool_axis)

        cos_angle = (tool_axis * target_dir).sum(dim=-1).clamp(-1.0, 1.0)
        # Orientation error: 0 when perfectly aligned, up to 2 in worst case
        orientation_error = 1.0 - cos_angle
        # Shaped orientation potential: 1 when aligned, decays with error
        orientation_shaping = torch.exp(-self.cfg.orientation_decay * orientation_error)
        # Saturating penalty on misalignment
        reward -= self.cfg.orientation_penalty_scale * (1.0 - orientation_shaping)

        # 3) Progress reward using change in shaped distance potential
        # -------------------------------------------------
        if hasattr(self, "_prev_distance"):
            distance_prev = self._prev_distance
            prev_shaping = torch.exp(-self.cfg.distance_decay * distance_prev)
            # Positive when we move closer (shaping increases)
            progress = distance_shaping - prev_shaping
            reward += self.cfg.progress_scale * progress

        # Update stored distance for next step
        self._prev_distance = distance.detach()

        # 4) Action regularization (quadratic penalty)
        # -------------------------------------------------
        if self._last_actions is not None:
            reward -= self.cfg.action_penalty_scale * torch.sum(
                self._last_actions ** 2, dim=-1
            )

        # 5) (Revised) Posture freezing around the target
        # -------------------------------------------------
        # We no longer penalize deviation from a global default pose. Instead,
        # once an env first reaches the success region, we "freeze" its arm
        # configuration and then penalize deviations from that frozen pose on
        # subsequent steps. This encourages the arm to hold the posture that
        # achieved the target rather than drifting away.
        arm_pos = self.joint_pos[:, self._arm_dof_indices]

        # NOTE: the actual freezing and penalty are applied after we compute
        # the success mask below, where we know which envs are inside the
        # success region on this step.

        # 6) Height shaping: discourage dropping significantly *below* the skull
        # -------------------------------------------------
        height_margin = 0.005  # 5 mm margin below target allowed
        vertical_delta = (target_pos[:, 2] - ee_pos[:, 2])  # >0 if EE is below target
        height_error = torch.clamp(vertical_delta - height_margin, min=0.0)
        # Shaped height penalty: 0 at/above margin, saturates toward 1 for large drops
        height_shaping = 1.0 - torch.exp(
            -self.cfg.height_penalty_decay * height_error
        )
        reward -= self.cfg.height_penalty_scale * height_shaping

        # 7) Success zone logic: terminal reward if we *finish* in the zone,
        #    penalty if we ever entered but finish outside.
        # -------------------------------------------------
        success_mask = distance < self.cfg.success_tolerance

        # Track whether each env has *ever* reached success this episode
        self._ever_success |= success_mask

        # Posture freezing / maintenance penalty:
        # - when an env first enters the success region, snapshot its arm pose;
        # - on subsequent steps, penalize deviations from that pose.
        if hasattr(self, "_frozen_arm_joint_pos"):
            # New freezes: success now, but not previously active
            new_freeze = success_mask & (~self._frozen_pose_active)
            if new_freeze.any():
                self._frozen_arm_joint_pos[new_freeze] = arm_pos[new_freeze].detach()
                self._frozen_pose_active[new_freeze] = True

            # Deviation penalty for envs with an active frozen pose
            if self._frozen_pose_active.any():
                pose_error = arm_pos - self._frozen_arm_joint_pos
                active = self._frozen_pose_active.to(reward.dtype)
                # Apply quadratic penalty only where active
                reward -= self.cfg.posture_penalty_scale * torch.sum(
                    (pose_error ** 2) * active.unsqueeze(-1),
                    dim=-1,
                )

        # Time-out mask for each env (final step of the episode)
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # Fraction of the episode elapsed for each env in [0, 1]
        time_frac = self.episode_length_buf.to(self.device) / float(self.max_episode_length)
        # Success reward decays over time so faster hits are better
        success_time_factor = torch.exp(-self.cfg.success_time_decay * time_frac)

        # Terminal success bonus: only if we are in the success zone at time-out
        success_terminal_mask = success_mask & time_out
        reward += (
            self.cfg.success_reward
            * success_terminal_mask.to(reward.dtype)
            * success_time_factor
        )

        # Penalty: env entered the success region at some point but does *not*
        # finish inside it at time-out.
        left_zone_mask = (~success_mask) & time_out & self._ever_success
        reward -= (
            self.cfg.leave_success_penalty
            * left_zone_mask.to(reward.dtype)
        )

        # Fraction of the episode elapsed for each env in [0, 1]
        time_frac = self.episode_length_buf.to(self.device) / float(self.max_episode_length)
        # Success reward decays over time so faster hits are better
        success_time_factor = torch.exp(-self.cfg.success_time_decay * time_frac)

        # Continuous success bonus: larger when distance_shaping is closer to 1
        # (tip very close to target), smaller when far away. No hard radius.
        reward += (
            self.cfg.success_reward
            * distance_shaping
            * success_time_factor
        )

        return reward


    def _get_dones(self) -> tuple[Tensor, Tensor]:
        """Episode ends only on time-out.

        An attempt is considered successful only if it finishes inside the
        success_tolerance zone at the final step.

        - terminated: time-out AND currently inside success zone
        - truncated : time-out AND currently outside success zone
        """
        # Per-env time-out (they remain in sync as long as we only reset on time-out)
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # Current distance and success status at this step
        ee_pos, _ = self.get_tip_pose_of_kerrison()
        target_pos = self._target_tip_pos_world
        distance = torch.linalg.norm(ee_pos - target_pos, dim=-1)
        success_now = distance < self.cfg.success_tolerance

        terminated = success_now & time_out        # successful episodes (end in zone)
        truncated = (~success_now) & time_out      # time-outs outside zone

        return terminated, truncated


    def _reset_idx(self, env_ids: SeqType[int] | torch.Tensor | None):
        if env_ids is None:
            env_ids_tensor = torch.arange(self.scene.num_envs, device=self.device, dtype=torch.long)
        elif isinstance(env_ids, torch.Tensor):
            env_ids_tensor = env_ids.to(device=self.device, dtype=torch.long)
        else:
            env_ids_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        super()._reset_idx(env_ids_tensor)

        joint_pos = self.franka.data.default_joint_pos[env_ids_tensor].clone()
        joint_vel = self.franka.data.default_joint_vel[env_ids_tensor].clone()
        default_root_state = self.franka.data.default_root_state[env_ids_tensor].clone()

        env_origins = self.scene.env_origins[env_ids_tensor].to(self.device)
        franka_offset = FRANKA_BASE_OFFSET_T.to(self.device)
        default_root_state[:, 0:3] = env_origins + franka_offset

        franka_rot = FRANKA_BASE_ROT_T.to(self.device)
        default_root_state[:, 3:7] = franka_rot.unsqueeze(0).expand_as(default_root_state[:, 3:7])

        default_root_state[:, 7:] = 0.0

        self.joint_pos[env_ids_tensor] = joint_pos
        self.joint_vel[env_ids_tensor] = joint_vel

        self.franka.write_root_pose_to_sim(default_root_state[:, :7], env_ids_tensor)
        self.franka.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids_tensor)
        self.franka.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids_tensor)

        # If env origins changed (e.g., randomization), update targets
        self._update_target_world_positions()
        
        # NEW: reset joint targets for these envs to default arm pose
        self._joint_pos_target[env_ids_tensor] = self._default_arm_joint_pos[env_ids_tensor]

        # Reset frozen posture tracking for these envs
        self._frozen_pose_active[env_ids_tensor] = False
        self._frozen_arm_joint_pos[env_ids_tensor] = 0.0
        
        # NEW: reset episode-level success flags for these envs
        self._ever_success[env_ids_tensor] = False

        # NEW: initialize previous distance and tip position for these envs
        ee_pos_all, _ = self.get_tip_pose_of_kerrison()

        ee_pos = ee_pos_all[env_ids_tensor]
        target_pos = self._target_tip_pos_world[env_ids_tensor]
        distance = torch.linalg.norm(ee_pos - target_pos, dim=-1)

        self._prev_distance[env_ids_tensor] = distance
        self._prev_ee_pos[env_ids_tensor] = ee_pos

    # ---------------- Utility: Kerrison tip pose ----------------
    @staticmethod
    def _compute_tool_axis_from_quat(ee_quat: Tensor) -> Tensor:
        """Compute the world-frame direction of the tool axis from the tip quaternion.

        Assumes the Kerrison's cutting direction is the local -Z axis of the tip link.
        ee_quat is [N,4] in [w, x, y, z] format.
        Returns:
            tool_axis: [N,3] unit vectors in world frame pointing along the tool.
        """
        # ee_quat: [N,4] -> [w, x, y, z]
        q = ee_quat
        w = q[..., 0:1]
        xyz = q[..., 1:]
        x = xyz[..., 0:1]
        y = xyz[..., 1:2]
        z = xyz[..., 2:3]

        # Local axis to rotate: tool points along local -Z
        v_local = torch.tensor([0.0, 0.0, -1.0], device=q.device, dtype=q.dtype)
        v_local = v_local.expand(q.shape[0], -1)

        # Quaternion rotation: v' = 2*dot(u,v)*u + (s^2 - ||u||^2)*v + 2*s*(u x v)
        u = xyz
        s = w
        uv = (u * v_local).sum(dim=-1, keepdim=True)
        u_norm_sq = (u * u).sum(dim=-1, keepdim=True)
        cross_uv = torch.cross(u, v_local, dim=-1)

        v_rot = 2.0 * uv * u + (s * s - u_norm_sq) * v_local + 2.0 * s * cross_uv

        # Normalize to unit vectors
        v_norm = v_rot.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        tool_axis = v_rot / v_norm
        return tool_axis

    def _rotate_vector_by_quat(self, v_local: Tensor, quat: Tensor) -> Tensor:
        """Rotate a local 3D vector by batched quaternions [w,x,y,z].

        Args:
            v_local: [3] or [N,3] tensor (local-frame vector).
            quat:   [N,4] tensor of quaternions [w,x,y,z].

        Returns:
            v_world: [N,3] rotated vectors in world frame.
        """
        q = quat
        if v_local.dim() == 1:
            v = v_local.unsqueeze(0).expand(q.shape[0], -1)
        else:
            v = v_local

        w = q[..., 0:1]
        xyz = q[..., 1:]
        u = xyz
        s = w

        uv = (u * v).sum(dim=-1, keepdim=True)
        u_norm_sq = (u * u).sum(dim=-1, keepdim=True)
        cross_uv = torch.cross(u, v, dim=-1)

        v_rot = 2.0 * uv * u + (s * s - u_norm_sq) * v + 2.0 * s * cross_uv
        return v_rot

    def get_tip_pose_of_kerrison(self) -> tuple[Tensor, Tensor]:
        """Return world-frame pose of the Kerrison_Tip sphere center.

        Position is the origin of the Kerrison_Tip prim (via panda_link7 + fixed
        local offset), and the quaternion is the panda_link7 orientation [w,x,y,z].
        This is computed independently for each env from the articulation state.
        """
        # World-frame pose of panda_link7 for each env: [N_env, 3] and [N_env, 4]
        link_positions = self.franka.data.body_link_pos_w
        link_quats = self.franka.data.body_link_quat_w

        link7_pos = link_positions[:, self._link7_body_index, :]
        link7_quat = link_quats[:, self._link7_body_index, :]

        # Rotate local offset (link7 -> Kerrison_Tip) into world frame per env
        tip_offset_world = self._rotate_vector_by_quat(self._tip_offset_link7, link7_quat)

        # Kerrison_Tip sphere center in world for each env
        tip_pos = link7_pos + tip_offset_world

        # Use link7 orientation as tip orientation for now
        return tip_pos, link7_quat

    def get_tip_target_distances(self) -> Tensor:
        """Return per-env distance between Kerrison tip and IK target spheres in world frame."""
        ee_pos, _ = self.get_tip_pose_of_kerrison()
        target_pos = self._target_tip_pos_world
        return torch.linalg.norm(ee_pos - target_pos, dim=-1)
