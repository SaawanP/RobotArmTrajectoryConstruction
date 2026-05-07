"""
TEST_Surgery_Policy.py

I use this script to load my MIE1075 cranial scene and provide a simple UI that lets me switch between
IK-style motion (using Lula / ArticulationKinematicsSolver) and an RL placeholder mode.

I keep the helper functions grouped above the UI/timeline wiring, and I run the UI setup at the end.
"""

import os

import omni.physx as physx
from isaacsim.core.prims import SingleArticulation as Articulation
from isaacsim.core.prims import Articulation as ArticulationView

from isaacsim.core.api.articulations import articulation_gripper, articulation_subset

from isaacsim.robot_motion.motion_generation import (
    ArticulationKinematicsSolver,
    LulaKinematicsSolver,
)
from isaacsim.robot_motion.motion_generation import interface_config_loader

from isaacsim.core.utils.extensions import get_extension_path_from_name


from pxr import Usd, Gf, UsdGeom
import numpy as np

import omni.ui as ui
import omni.timeline

import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.storage.native import get_assets_root_path


from isaaclab.controllers.differential_ik import DifferentialIKController
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg

ASSETS_ROOT = get_assets_root_path()

DEFAULT_ENV_USD = ASSETS_ROOT + "/Isaac/Environments/Grid/default_environment.usd"
PROPS_ASSETS_DIR = ASSETS_ROOT + "/Isaac/Environments/Office/Props"
TABLE_B_USD = PROPS_ASSETS_DIR + "/SM_TableB.usd"
BENCH_USD = PROPS_ASSETS_DIR + "/SM_TableRound_module.usd"

MIE1075_ASSETS_DIR = "C:/IsaacLabRelated/IsaacLab_VENV/MIE1075_Code/Initial_Attempt"
SKULL_USD = MIE1075_ASSETS_DIR + "/Skull.usd"
FRANKA_KERRISON_USD = MIE1075_ASSETS_DIR + "/Franka_Kerrison.usd"

_scene_loaded = False
_current_mode = "IK"
_sim_playing = False

_mode_label = None
_ik_button = None
_rl_button = None

# --- I keep IK / articulation state here ---
_franka_articulation = None
_lula_kinematics_solver = None
_articulation_ik_solver = None

_ik_physx_subscription = None
_ik_active = False
_contact_made = False

# I keep a fixed orientation and axis for link-7 during IK.
_link7_target_quat = None          # quaternion [w, x, y, z]
_link7_axis_world = None           # unit vector from link7 origin toward tip

# --- I keep the skull / IK parameterization here (similar to task offsets) ---
SKULL_OFFSET = np.array([-0.06269, 0.10607, 1.0079], dtype=float)  # body frame origin
IK_TARGET_LOCAL = np.array([0.6, -0.6, 1.0], dtype=float)          # in skull body frame

# I define the local offset from the link-7 origin to the Kerrison tip (in link-7 coordinates) [m].
# I set these USD prim paths to match my asset.
LINK7_PRIM_PATH = "/World/Franka_Kerrison/franka_01/panda_link7"          
KERRISON_TIP_PRIM_PATH = "/World/Franka_Kerrison/franka_01/panda_kerrison/Kerrison_Tip"

# I compute this from the USD once the scene is loaded.
KERRISON_TIP_OFFSET_LINK7  = None
# I cap the Kerrison tip translational step per physics step [m].
IK_MAX_TIP_STEP = 0.01  # e.g. 1 cm per step; tune as needed


def _compute_kerrison_tip_offset_link7():
    """Compute 3D local offset (link-7 frame) from panda_link7 origin to Kerrison tip sphere center."""
    global KERRISON_TIP_OFFSET_LINK7

    stage = stage_utils.get_current_stage()
    link7_prim = stage.GetPrimAtPath(LINK7_PRIM_PATH)
    tip_prim = stage.GetPrimAtPath(KERRISON_TIP_PRIM_PATH)

    if not link7_prim.IsValid() or not tip_prim.IsValid():
        print("[MIE1075] Could not find link7 or Kerrison tip prim; using default offset.")
        KERRISON_TIP_OFFSET_LINK7 = np.array([0.0, 0.0, 0.06], dtype=np.float64)
        return

    link7_xf = UsdGeom.Xformable(link7_prim)
    tip_xf = UsdGeom.Xformable(tip_prim)

    T_link7 = link7_xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    T_tip = tip_xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    p_link7 = np.array(T_link7.ExtractTranslation(), dtype=np.float64)
    p_tip = np.array(T_tip.ExtractTranslation(), dtype=np.float64)

    # I compute the world-space offset from the link7 origin to the tip sphere.
    offset_world = p_tip - p_link7

    # I use the link7 orientation in world to convert the offset into link7's local frame.
    q_link7 = T_link7.ExtractRotationQuat()
    R_link7 = _quat_to_rot_matrix(
        np.array([q_link7.GetReal(), *q_link7.GetImaginary()], dtype=np.float64)
    )

    # I compute the local offset in the link7 frame.
    KERRISON_TIP_OFFSET_LINK7 = R_link7.T @ offset_world

    print(f"[MIE1075] Computed Kerrison tip local offset (link7 frame): {KERRISON_TIP_OFFSET_LINK7}")


def _quat_to_rot_matrix(q) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to 3x3 rotation matrix.

    If q is already a 3x3 rotation matrix (as returned by
    ArticulationKinematicsSolver.compute_end_effector_pose),
    just return it.
    """
    q = np.asarray(q, dtype=np.float64)

    # If I already have a 3x3 rotation matrix, I return it directly.
    if q.shape == (3, 3):
        return q

    # Otherwise, I expect a 4-element quaternion [w, x, y, z].
    if q.shape != (4,):
        print(f"[MIE1075] _quat_to_rot_matrix: unexpected shape {q.shape}, returning identity.")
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

def _align_vec_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix R such that R @ a is parallel to b (minimal rotation)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if np.linalg.norm(a) < 1e-8 or np.linalg.norm(b) < 1e-8:
        return np.eye(3, dtype=np.float64)

    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)

    v = np.cross(a, b)
    c = np.dot(a, b)
    v_norm = np.linalg.norm(v)

    # I handle the (anti-)parallel case.
    if v_norm < 1e-8:
        if c > 0.0:
            # I am already aligned.
            return np.eye(3, dtype=np.float64)
        # I compute a 180 deg rotation about any axis perpendicular to a.
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        v = np.cross(a, axis)
        v = v / np.linalg.norm(v)
        K = np.array(
            [
                [0.0, -v[2], v[1]],
                [v[2], 0.0, -v[0]],
                [-v[1], v[0], 0.0],
            ],
            dtype=np.float64,
        )
        return np.eye(3, dtype=np.float64) + 2.0 * K @ K

    v = v / v_norm
    vx, vy, vz = v
    K = np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )
    R = np.eye(3, dtype=np.float64) + K + K @ K * ((1.0 - c) / (v_norm**2))
    return R


def _get_kerrison_tip_world_pos():
    """Return current world-space position of the Kerrison tip sphere center."""
    stage = stage_utils.get_current_stage()
    prim = stage.GetPrimAtPath(KERRISON_TIP_PRIM_PATH)
    if not prim.IsValid():
        print(f"[MIE1075] Kerrison tip sphere prim not found at {KERRISON_TIP_PRIM_PATH}")
        return None
    xform = UsdGeom.Xformable(prim)
    T = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    p = T.ExtractTranslation()
    return np.array([p[0], p[1], p[2]], dtype=np.float64)


def _rot_matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit quaternion [w, x, y, z]."""
    R = np.asarray(R, dtype=np.float64)
    assert R.shape == (3, 3)
    t = np.trace(R)
    if t > 0.0:
        S = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    else:
        if (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / S
            x = 0.25 * S
            y = (R[0, 1] + R[1, 0]) / S
            z = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / S
            x = (R[0, 1] + R[1, 0]) / S
            y = 0.25 * S
            z = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / S
            x = (R[0, 2] + R[2, 0]) / S
            y = (R[1, 2] + R[2, 1]) / S
            z = 0.25 * S
    q = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    if n == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _set_xform(prim_path, translate=None, rotate_xyz=None, scale=None):
    stage = stage_utils.get_current_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    xform_api = UsdGeom.XformCommonAPI(prim)
    if translate is not None:
        xform_api.SetTranslate(Gf.Vec3d(*translate))
    if rotate_xyz is not None:
        xform_api.SetRotate(Gf.Vec3f(*rotate_xyz))
    if scale is not None:
        xform_api.SetScale(Gf.Vec3f(*scale))


# I keep this near my other global paths/constants.
SKULL_PRIM_PATH = "/World/Skull"

# I express the IK target in the skull body frame (meters).
IK_TARGET_POINT_BODY = np.array([0.6, -0.6, 0.95], dtype=float)


# I create the IK target marker in the skull body frame.
def _create_ik_target_marker():
    """Create a sphere fixed in the skull's local/body frame, starting red."""
    stage = stage_utils.get_current_stage()

    skull_prim_path = "/World/Skull"
    skull_prim = stage.GetPrimAtPath(skull_prim_path)
    if not skull_prim.IsValid():
        print("[MIE1075] Skull prim not found; cannot create IK target marker.")
        return

    prim_path = f"{skull_prim_path}/IK_Target"
    sphere = UsdGeom.Sphere.Define(stage, prim_path)
    sphere.CreateRadiusAttr(0.04)

    # I start the marker red.
    sphere.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.0, 0.0)])

    # I position this in the skull body frame (similar to task offsets in other examples).
    xform_api = UsdGeom.XformCommonAPI(stage.GetPrimAtPath(prim_path))
    xform_api.SetTranslate(Gf.Vec3d(*IK_TARGET_LOCAL))


def _set_ik_target_color(rgb):
    """Set IK target marker color (RGB in [0,1])."""
    stage = stage_utils.get_current_stage()
    prim = stage.GetPrimAtPath("/World/Skull/IK_Target")
    if not prim or not prim.IsValid():
        return
    sphere = UsdGeom.Sphere(prim)
    attr = sphere.GetDisplayColorAttr()
    if not attr.IsValid():
        attr = sphere.CreateDisplayColorAttr()
    attr.Set([Gf.Vec3f(*rgb)])


def _get_ik_target_world_pose():
    """Return IK target pose in world frame as NumPy arrays."""
    stage = stage_utils.get_current_stage()
    prim = stage.GetPrimAtPath("/World/Skull/IK_Target")  # match your IK target prim path

    if not prim or not prim.IsValid():
        return None, None

    xform = UsdGeom.Xformable(prim)
    m = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    # I extract translation and rotation.
    t = m.ExtractTranslation()
    q = m.ExtractRotationQuat()  # Gf.Quatd

    # I store position as a (3,) float64 array.
    target_pos = np.array([t[0], t[1], t[2]], dtype=np.float64)

    # I store orientation as a (4,) float64 array [w, x, y, z].
    target_quat = np.array(
        [q.GetReal(), *q.GetImaginary()],
        dtype=np.float64,
    )

    return target_pos, target_quat



def _init_ik_solver():
    """Create Articulation + Lula IK solver (once the scene is loaded)."""
    global _franka_articulation, _lula_kinematics_solver, _articulation_ik_solver

    if _articulation_ik_solver is not None:
        return

    # I wrap the existing Franka-Kerrison articulation on stage.
    robot_prim_path = "/World/Franka_Kerrison"
    _franka_articulation = Articulation(robot_prim_path)
    _franka_articulation.initialize()   # I initialize the articulation so it is ready for actions.

    _compute_kerrison_tip_offset_link7()
    # I load the Lula kinematics config (same pattern as the Lula kinematics tutorial).
    mg_extension_path = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
    kinematics_config_dir = os.path.join(mg_extension_path, "motion_policy_configs")

    _lula_kinematics_solver = LulaKinematicsSolver(
        robot_description_path=os.path.join(
            kinematics_config_dir, "franka/rmpflow/robot_descriptor.yaml"
        ),
        urdf_path=os.path.join(
            kinematics_config_dir, "franka/lula_franka_gen.urdf"
        ),
    )

    # Optionally, I list valid frames (useful to confirm the end-effector name).
    print(
        "Valid frame names at which to compute kinematics:",
        _lula_kinematics_solver.get_all_frame_names(),
    )

    # I set the end-effector frame name from the Lula config / URDF.
    # I change this to my Kerrison tip frame once I have a custom config.
    end_effector_frame_name = "panda_link7"  # or your Kerrison tip frame
    _articulation_ik_solver = ArticulationKinematicsSolver(
        _franka_articulation, _lula_kinematics_solver, end_effector_frame_name
    )

    print("[MIE1075] IK solver (Lula) initialized.")


def _init_ik_geometry():
    """Compute fixed link-7 orientation and axis so the Kerrison approaches the skull smoothly."""
    global _link7_target_quat, _link7_axis_world

    target_pos, _ = _get_ik_target_world_pose()
    tip_pos_world = _get_kerrison_tip_world_pos()
    if target_pos is None or tip_pos_world is None or KERRISON_TIP_OFFSET_LINK7 is None:
        print("[MIE1075] IK geometry init failed (missing target/tip/distance).")
        _link7_target_quat = None
        _link7_axis_world = None
        return

    # I read the current link-7 pose.
    ee_pos, ee_rot = _articulation_ik_solver.compute_end_effector_pose()  # pos + 3x3 R

    # I compute the current tip direction (world).
    curr_tip_dir = tip_pos_world - ee_pos
    if np.linalg.norm(curr_tip_dir) < 1e-6:
        curr_tip_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    # I compute the desired direction from link7 toward the skull target (and bias it to come from above).
    desired_dir = target_pos - ee_pos
    if np.linalg.norm(desired_dir) < 1e-6:
        desired_dir = curr_tip_dir
    # I prefer approaching from overhead (negative Z).
    if desired_dir[2] > 0.0:
        desired_dir[2] *= -1.0

    # I compute the rotation that aligns the current tip direction to the desired direction.
    R_align = _align_vec_a_to_b(curr_tip_dir, desired_dir)
    R_target = R_align @ ee_rot
    _link7_target_quat = _rot_matrix_to_quat(R_target)

    # I set a fixed world axis from the link7 origin toward the tip when oriented correctly.
    axis_norm = np.linalg.norm(desired_dir)
    if axis_norm < 1e-6:
        _link7_axis_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        _link7_axis_world = desired_dir / axis_norm

    print(f"[MIE1075] IK axis (world): {_link7_axis_world}")


def _ik_step(step_size: float):
    """Move Kerrison tip sphere smoothly onto the skull IK sphere and then stop."""
    global _ik_active, _contact_made

    if not _ik_active or _articulation_ik_solver is None:
        return
    if KERRISON_TIP_OFFSET_LINK7 is None:
        return

    # 1) I get the target (skull) sphere position in world.
    target_pos, _ = _get_ik_target_world_pose()
    if target_pos is None:
        return

    # 2) I get the current Kerrison tip sphere position in world.
    tip_pos_world = _get_kerrison_tip_world_pos()
    if tip_pos_world is None:
        return

    # 3) I check tip-to-target distance for contact/stopping.
    vec_tip_to_target = target_pos - tip_pos_world
    dist_tip_to_target = np.linalg.norm(vec_tip_to_target)

    CONTACT_EPS = 0.01  # ~1 mm tolerance; tune as needed
    if dist_tip_to_target < CONTACT_EPS:
        if not _contact_made:
            _contact_made = True
            _ik_active = False
            _set_ik_target_color((0.0, 1.0, 0.0))
            print(f"[MIE1075] IK target reached by Kerrison tip sphere; dist={dist_tip_to_target:.4f} m.")
        return

    # 4) I compute a step-limited tip goal position (smooth motion toward target).
    if dist_tip_to_target < 1e-6:
        tip_goal_pos = target_pos
    else:
        step_len = min(dist_tip_to_target, IK_MAX_TIP_STEP)
        tip_goal_pos = tip_pos_world + vec_tip_to_target * (step_len / dist_tip_to_target)

    # 5) I update Lula with the current robot base pose.
    base_pos, base_quat = _franka_articulation.get_world_pose()
    _lula_kinematics_solver.set_robot_base_pose(base_pos, base_quat)

    # 6) I get the current link-7 pose (position + orientation).
    ee_pos, ee_rot = _articulation_ik_solver.compute_end_effector_pose()  # ee_rot is 3x3 R

    # 7) I convert the local 3D offset into world coordinates for this orientation.
    offset_world = ee_rot @ KERRISON_TIP_OFFSET_LINK7

    # 8) I keep the current orientation to avoid jerky rotation.
    R_target = ee_rot
    link7_target_quat = _rot_matrix_to_quat(R_target)

    # 9) I target link-7 so the tip sphere lands at tip_goal_pos (given this orientation).
    link7_target_pos = tip_goal_pos - offset_world

    # 10) I solve IK for the link-7 pose.
    action, success = _articulation_ik_solver.compute_inverse_kinematics(
        link7_target_pos, link7_target_quat
    )
    if (not success) or action is None:
        return

    _franka_articulation.apply_action(action)






def setup_mie1075_scene():
    global _scene_loaded
    stage_utils.create_new_stage(template="sunlight")

    stage_utils.add_reference_to_stage(
        usd_path=DEFAULT_ENV_USD,
        path="/World/ground",
    )

    stage_utils.add_reference_to_stage(TABLE_B_USD, "/World/SM_TableB")
    _set_xform("/World/SM_TableB", translate=(0.0, 0.0, 0.0),
               rotate_xyz=(0.0, 0.0, 0.0), scale=(1.0, 0.5, 1.0))
    _set_xform("/World/SM_TableB/SM_TableB", scale=(0.01, 0.01, 0.01))

    stage_utils.add_reference_to_stage(BENCH_USD, "/World/SM_TableRound_module")
    _set_xform("/World/SM_TableRound_module", translate=(0.0, 0.0, 0.75395),
               rotate_xyz=(0.0, 0.0, 90.0), scale=(0.2, 0.2, 0.4))
    _set_xform("/World/SM_TableRound_module/SM_TableRound_module",
               scale=(0.01, 0.01, 0.01))

    stage_utils.add_reference_to_stage(SKULL_USD, "/World/Skull")
    _set_xform(
        "/World/Skull",
        translate=tuple(SKULL_OFFSET),
        rotate_xyz=(0.0, 0.0, 0.0),
        scale=(0.1, 0.1, 0.1),
    )

    stage_utils.add_reference_to_stage(FRANKA_KERRISON_USD, "/World/Franka_Kerrison")
    _set_xform("/World/Franka_Kerrison", translate=(0.0, 0.5365, 0.74905),
               rotate_xyz=(0.0, 0.0, -90.0), scale=(1.0, 1.0, 1.0))

    _create_ik_target_marker()

    eye = [1.5, 1.5, 1.2]
    target = [0.0, 0.5, 0.8]
    set_camera_view(eye, target)

    _scene_loaded = True


def _start_ik_control():
    """Called when timeline hits PLAY and mode == IK."""
    global _ik_active, _ik_physx_subscription, _contact_made

    if not _scene_loaded:
        print("[MIE1075] Scene not loaded; cannot start IK.")
        return

    _init_ik_solver()
    _init_ik_geometry()   # <<< NEW

    if _link7_target_quat is None or _link7_axis_world is None:
        print("[MIE1075] IK geometry not initialized; aborting IK start.")
        return

    _contact_made = False
    _ik_active = True

    # I reset the marker to red each time IK starts.
    _set_ik_target_color((1.0, 0.0, 0.0))

    # I subscribe to PhysX step events once.
    if _ik_physx_subscription is None:
        physx_interface = physx.get_physx_interface()
        _ik_physx_subscription = physx_interface.subscribe_physics_step_events(
            _ik_step
        )

    print("[MIE1075] IK mode started: moving Kerrison tip to skull target.")



def _stop_ik_control():
    """Called when timeline STOP is pressed or when switching modes."""
    global _ik_active, _ik_physx_subscription
    global _franka_articulation, _lula_kinematics_solver, _articulation_ik_solver

    _ik_active = False

    # I unsubscribe the PhysX callback (Isaac Sim 5.x: subscription object has .unsubscribe()).
    if _ik_physx_subscription is not None:
        try:
            _ik_physx_subscription.unsubscribe()
        except Exception as e:
            print(f"[MIE1075] Failed to unsubscribe IK physics callback: {e}")
        _ik_physx_subscription = None

    # I drop IK-related objects so they are rebuilt cleanly on the next Play.
    _franka_articulation = None
    _lula_kinematics_solver = None
    _articulation_ik_solver = None

    print("[MIE1075] IK mode stopped.")



def _on_timeline_play(event):
    ...
    if _current_mode == "IK":
        _start_ik_control()
    elif _current_mode == "RL":
        _start_rl_control()

def _on_timeline_stop(event):
    ...
    _stop_ik_control()
    _stop_rl_control()


def _start_rl_control():
    # I hook RL here later.
    print("[MIE1075] RL mode started")


def _stop_rl_control():
    print("[MIE1075] RL mode stopped")


def _on_load_scene():
    setup_mie1075_scene()


def _on_reset_scene():
    setup_mie1075_scene()


def _on_use_ik():
    global _current_mode
    if _sim_playing:
        return
    _current_mode = "IK"
    if _mode_label:
        _mode_label.text = "Mode: IK"


def _on_use_rl():
    global _current_mode
    if _sim_playing:
        return
    _current_mode = "RL"
    if _mode_label:
        _mode_label.text = "Mode: RL"


def _on_timeline_play(event):
    global _sim_playing
    _sim_playing = True
    if _ik_button:
        _ik_button.enabled = False
    if _rl_button:
        _rl_button.enabled = False
    if not _scene_loaded:
        return
    if _current_mode == "IK":
        _start_ik_control()
    elif _current_mode == "RL":
        _start_rl_control()


def _on_timeline_stop(event):
    global _sim_playing
    _sim_playing = False
    if _ik_button:
        _ik_button.enabled = True
    if _rl_button:
        _rl_button.enabled = True
    _stop_ik_control()
    _stop_rl_control()



# -----------------------------------------------------------------------------
# I build the Omni.UI window and timeline subscriptions here.
# -----------------------------------------------------------------------------

def main() -> None:
    global window, timeline, stream, play_sub, stop_sub, _mode_label, _ik_button, _rl_button
    window = ui.Window("MIE1075 UI", width=300, height=200)
    with window.frame:
        with ui.VStack():
            _mode_label = ui.Label("Mode: IK")

            ui.Button("Load Scene", clicked_fn=_on_load_scene)
            ui.Button("Reset Scene", clicked_fn=_on_reset_scene)

            _ik_button = ui.Button("Use IK", clicked_fn=_on_use_ik)
            _rl_button = ui.Button("Use RL", clicked_fn=_on_use_rl)


    timeline = omni.timeline.get_timeline_interface()
    stream = timeline.get_timeline_event_stream()
    play_sub = stream.create_subscription_to_pop_by_type(
        int(omni.timeline.TimelineEventType.PLAY), _on_timeline_play
    )
    stop_sub = stream.create_subscription_to_pop_by_type(
        int(omni.timeline.TimelineEventType.STOP), _on_timeline_stop
    )


main()
