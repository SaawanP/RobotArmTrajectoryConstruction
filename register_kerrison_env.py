"""
register_kerrison_env.py

I use this module to register the Kerrison reach task (MIE1075) with Gymnasium.
I keep registration idempotent, and I also register once on import so that other
scripts can simply `import register_kerrison_env` and proceed.
"""

from __future__ import annotations

import os
import sys
from typing import Final

import gymnasium as gym


# I keep the absolute path to the folder where my custom MIE1075 Python files live.
PROJECT_DIR: Final[str] = r"C:\IsaacLabRelated\IsaacLab_VENV\MIE1075_Code\Initial_Attempt\Python"

# I register this name with Gymnasium / Isaac Lab.
ENV_REGISTER_ID: Final[str] = "Isaac-Kerrison-Reach-v0"
ENV_CFG_ENTRY_POINT: Final[str] = "kerrison_reach_env:KerrisonReachEnvCfg"


def _ensure_project_paths_on_syspath() -> None:
    """I make sure my project folder (and this file's folder) are on sys.path."""
    candidate_paths = {
        PROJECT_DIR,
        os.path.dirname(os.path.abspath(__file__)),
    }
    for path in candidate_paths:
        if path and path not in sys.path:
            sys.path.insert(0, path)


def register_kerrison_env() -> None:
    """I register the Kerrison reach environment with Gymnasium if needed."""
    # If I already registered the env, I do nothing.
    try:
        gym.spec(ENV_REGISTER_ID)
        return
    except gym.error.Error:
        # It is not registered yet, which I expect the first time.
        pass

    gym.register(
        id=ENV_REGISTER_ID,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": ENV_CFG_ENTRY_POINT},
    )


def _bootstrap() -> None:
    """I run one-time startup work when this module is imported."""
    _ensure_project_paths_on_syspath()

    # I register immediately on import, but I do not crash if something else already did it.
    try:
        register_kerrison_env()
    except gym.error.Error as exc:
        print(f"[MIE1075] Warning: could not register '{ENV_REGISTER_ID}': {exc}")


_bootstrap()
