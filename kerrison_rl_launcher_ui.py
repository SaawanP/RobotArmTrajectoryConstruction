"""
kerrison_rl_launcher_ui.py

I use this Omni.UI window to launch Kerrison A2C training and playback from inside Isaac Lab / Isaac Sim.

In this script, I:
- Expose a right-dockable window with fields for my training hyperparameters.
- Spawn a new Isaac Lab process running `kerrison_train_a2c.py` for training.
- Spawn a new Isaac Lab process running `kerrison_play_a2c.py` for playback.
- Ensure my custom Kerrison environment is registered by importing `register_kerrison_env`.

Usage:
- I drop this script into an Isaac Lab extension or run it in a script editor.
- The UI appears as "Kerrison RL Launcher" docked on the right side.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Optional

import carb
import omni.ui as ui

# -----------------------------------------------------------------------------
# I keep user config here (I adjust these paths if needed).
# -----------------------------------------------------------------------------

#: I set the absolute path to my main Isaac Lab clone (where isaaclab.bat lives).
ISAACLAB_ROOT: str = r"C:\IsaacLabRelated\IsaacLab_VENV\IsaacLab_git"

#: I set the absolute path to my MIE1075 Python folder.
MIE1075_PY_DIR: str = r"C:\IsaacLabRelated\IsaacLab_VENV\MIE1075_Code\Initial_Attempt\Python"

#: I keep the train and play script names here (A2C).
TRAIN_A2C_SCRIPT: str = os.path.join(MIE1075_PY_DIR, "kerrison_train_a2c.py")
PLAY_A2C_SCRIPT: str = os.path.join(MIE1075_PY_DIR, "kerrison_play_a2c.py")

#: I keep the default logging directory for training runs here (absolute).
DEFAULT_SAVE_DIR: str = os.path.join(MIE1075_PY_DIR, "logs", "kerrison_a2c")

#: I keep the default checkpoint path for playback here (I point this to a specific run).
DEFAULT_CHECKPOINT: str = os.path.join(
    DEFAULT_SAVE_DIR, "kerrison_a2c_latest.pt"
)

#: I keep default training hyperparameters here (UI defaults).
DEFAULT_NUM_ENVS: int = 16
DEFAULT_NUM_ATTEMPTS: int = 500        # number of episodes / attempts
DEFAULT_ROLLOUT_LEN: int = 64
DEFAULT_LEARNING_RATE: float = 3e-4
DEFAULT_GAMMA: float = 0.99
DEFAULT_SEED: int = 0

#: I keep the default device string here (I can change to "cpu" or another CUDA index).
DEFAULT_DEVICE: str = "cuda:0"



# -----------------------------------------------------------------------------
# I do lightweight bootstrapping here so training/playback scripts can import the env id safely.
# -----------------------------------------------------------------------------

def _ensure_project_on_syspath() -> None:
    """I make sure my MIE1075 Python folder is importable."""
    if MIE1075_PY_DIR not in sys.path:
        sys.path.insert(0, MIE1075_PY_DIR)


def _try_import_env_registration() -> None:
    """I import the env registration module once so Gym knows about my env id."""
    try:
        import register_kerrison_env  # noqa: F401

        carb.log_info(
            "[MIE1075] Kerrison env registration module imported successfully "
            f"from {MIE1075_PY_DIR}"
        )
    except Exception as exc:  # pragma: no cover - only runs inside Omniverse
        carb.log_error(f"[MIE1075] Failed to import register_kerrison_env: {exc}")


def _bootstrap() -> None:
    """I run import-time setup that I want to keep separate from the UI class."""
    _ensure_project_on_syspath()
    _try_import_env_registration()

# I define the UI class here.
# -----------------------------------------------------------------------------

class KerrisonRLLauncherUI:
    """Omni.UI window to launch A2C training and playback for the Kerrison task."""

    def __init__(self) -> None:
        # I create the window.
        self._window = ui.Window(
            "Kerrison RL Launcher",
            width=380,
            height=340,
            dockPreference=ui.DockPreference.RIGHT,
        )

        # I keep my input field handles here.
        self._num_envs_field: Optional[ui.IntField] = None
        self._num_attempts_field: Optional[ui.IntField] = None
        self._rollout_len_field: Optional[ui.IntField] = None
        self._lr_field: Optional[ui.FloatField] = None
        self._gamma_field: Optional[ui.FloatField] = None
        self._seed_field: Optional[ui.IntField] = None
        self._save_dir_field: Optional[ui.StringField] = None
        self._device_field: Optional[ui.StringField] = None

        self._headless_checkbox: Optional[ui.CheckBox] = None

        self._play_envs_field: Optional[ui.IntField] = None
        self._ckpt_field: Optional[ui.StringField] = None
        self._deterministic_checkbox: Optional[ui.CheckBox] = None

        self._status_label: Optional[ui.Label] = None

        self._build_ui()

    # ------------------------------------------------------------------ #
    # I define the UI layout.
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        """Build the Omni.UI layout for the launcher window."""
        with self._window.frame:
            with ui.VStack(spacing=8, height=0):
                ui.Label("MIE1075 – Kerrison RL Launcher", height=20)

                # I define the training section.
                ui.Label("Training configuration (A2C)", style={"color": 0xFF9CDCFE})

                with ui.HStack(spacing=4):
                    ui.Label("# Envs:", width=110)
                    self._num_envs_field = ui.IntField()
                    self._num_envs_field.model.set_value(DEFAULT_NUM_ENVS)

                with ui.HStack(spacing=4):
                    ui.Label("Num attempts:", width=110)
                    self._num_attempts_field = ui.IntField()
                    self._num_attempts_field.model.set_value(DEFAULT_NUM_ATTEMPTS)

                with ui.HStack(spacing=4):
                    ui.Label("Rollout length:", width=110)
                    self._rollout_len_field = ui.IntField()
                    self._rollout_len_field.model.set_value(DEFAULT_ROLLOUT_LEN)

                with ui.HStack(spacing=4):
                    ui.Label("Learning rate:", width=110)
                    self._lr_field = ui.FloatField()
                    self._lr_field.model.set_value(DEFAULT_LEARNING_RATE)

                with ui.HStack(spacing=4):
                    ui.Label("Gamma:", width=110)
                    self._gamma_field = ui.FloatField()
                    self._gamma_field.model.set_value(DEFAULT_GAMMA)

                with ui.HStack(spacing=4):
                    ui.Label("Seed:", width=110)
                    self._seed_field = ui.IntField()
                    self._seed_field.model.set_value(DEFAULT_SEED)

                with ui.HStack(spacing=4):
                    ui.Label("Save dir:", width=110)
                    self._save_dir_field = ui.StringField()
                    # I show the absolute path so it is obvious where logs go.
                    self._save_dir_field.model.set_value(DEFAULT_SAVE_DIR)

                with ui.HStack(spacing=4):
                    ui.Label("Device:", width=110)
                    self._device_field = ui.StringField()
                    self._device_field.model.set_value(DEFAULT_DEVICE)

                with ui.HStack(spacing=8):
                    self._headless_checkbox = ui.CheckBox()
                    ui.Label("Headless training (no viewer)")

                ui.Spacer(height=4)

                with ui.HStack(spacing=6):
                    ui.Button("Launch Training", clicked_fn=self._on_launch_training)
                    ui.Button("Open Training Logs", clicked_fn=self._on_open_train_logs)

                ui.Spacer(height=8)
                ui.Separator()

                # I define the playback section.
                ui.Label("Playback configuration", style={"color": 0xFFB5CEA8})

                with ui.HStack(spacing=4):
                    ui.Label("# Envs:", width=110)
                    self._play_envs_field = ui.IntField()
                    self._play_envs_field.model.set_value(8)

                with ui.HStack(spacing=4):
                    ui.Label("Checkpoint:", width=110)
                    self._ckpt_field = ui.StringField()
                    self._ckpt_field.model.set_value(DEFAULT_CHECKPOINT)

                with ui.HStack(spacing=8):
                    self._deterministic_checkbox = ui.CheckBox()
                    ui.Label("Deterministic (mean action)")

                with ui.HStack(spacing=6):
                    ui.Button("Play Policy", clicked_fn=self._on_launch_play)
                    ui.Button(
                        "Open Checkpoint Folder",
                        clicked_fn=self._on_open_ckpt_folder,
                    )

                ui.Spacer(height=6)

                # I keep a status label at the bottom.
                self._status_label = ui.Label(
                    "Status: idle",
                    word_wrap=True,
                    style={"color": 0xFFCCCCCC},
                )

    # ------------------------------------------------------------------ #
    # I keep helpers here.
    # ------------------------------------------------------------------ #

    def _get_isaaclab_bat(self) -> str:
        """Return the absolute path to isaaclab.bat based on ISAACLAB_ROOT."""
        return os.path.join(ISAACLAB_ROOT, "isaaclab.bat")

    def _update_status(self, msg: str, error: bool = False) -> None:
        """Update status label and log to carb."""
        if self._status_label is not None:
            self._status_label.text = "Status: " + msg

        log_msg = "[MIE1075] " + msg
        if error:
            carb.log_error(log_msg)
        else:
            carb.log_info(log_msg)

    def _resolve_save_dir(self) -> str:
        """Resolve the save_dir from the UI into an absolute path.

        - If the field is empty, use DEFAULT_SAVE_DIR.
        - If the value is relative, treat it as relative to MIE1075_PY_DIR.
        - Always return an absolute path so the training script and the
          'Open Training Logs' button are consistent.
        """
        if self._save_dir_field is not None:
            raw = self._save_dir_field.model.get_value_as_string().strip()
        else:
            raw = ""

        if not raw:
            raw = DEFAULT_SAVE_DIR

        # If the path is not absolute, I treat it as relative to my MIE project dir.
        if not os.path.isabs(raw):
            raw = os.path.join(MIE1075_PY_DIR, raw)

        return os.path.abspath(raw)

    # ------------------------------------------------------------------ #
    # I keep training callbacks here.
    # ------------------------------------------------------------------ #

    def _on_launch_training(self) -> None:
        """Launch A2C training in a new Isaac Lab process with chosen hyperparameters."""
        isaaclab_bat = self._get_isaaclab_bat()

        # I run basic path checks.
        if not os.path.isfile(isaaclab_bat):
            self._update_status(
                f"isaaclab.bat not found at {isaaclab_bat}", error=True
            )
            return

        if not os.path.isfile(TRAIN_A2C_SCRIPT):
            self._update_status(
                f"Train script not found at {TRAIN_A2C_SCRIPT}", error=True
            )
            return

        # I read UI values.
        num_envs = self._num_envs_field.model.get_value_as_int()
        num_attempts = self._num_attempts_field.model.get_value_as_int()
        rollout_len = self._rollout_len_field.model.get_value_as_int()
        lr = self._lr_field.model.get_value_as_float()
        gamma = self._gamma_field.model.get_value_as_float()
        seed = self._seed_field.model.get_value_as_int()
        device_str = self._device_field.model.get_value_as_string()
        headless = self._headless_checkbox.model.get_value_as_bool()

        save_dir_abs = self._resolve_save_dir()

        # I build the command.
        cmd = [
            isaaclab_bat,
            "-p",
            TRAIN_A2C_SCRIPT,
            "--num_envs",
            str(num_envs),
            "--num_attempts",
            str(num_attempts),
            "--rollout_len",
            str(rollout_len),
            "--learning_rate",
            str(lr),
            "--gamma",
            str(gamma),
            "--seed",
            str(seed),
            "--save_dir",
            save_dir_abs,
        ]

        if device_str:
            cmd.extend(["--device", device_str])
        if headless:
            cmd.append("--headless")

        # I launch a separate process.
        try:
            pretty_cmd = " ".join(cmd)
            carb.log_info(
                "[MIE1075] Launching Kerrison A2C training:\n  " + pretty_cmd
            )
            subprocess.Popen(cmd, cwd=ISAACLAB_ROOT)
            self._update_status(
                f"training launched; logs will be written under '{save_dir_abs}'."
            )
        except Exception as exc:  # pragma: no cover - platform dependent
            self._update_status(f"Failed to launch training: {exc}", error=True)

    def _on_open_train_logs(self) -> None:
        """Open the training logs folder based on the current save_dir."""
        logs_dir = self._resolve_save_dir()

        # I ensure the log directory exists (and create it on first run).
        try:
            os.makedirs(logs_dir, exist_ok=True)
        except Exception as exc:
            self._update_status(f"Failed to create logs directory: {exc}", error=True)
            return

        carb.log_info(f"[MIE1075] Opening logs directory: {logs_dir}")

        try:
            if sys.platform.startswith("win"):
                os.startfile(logs_dir)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", logs_dir])
            else:
                subprocess.Popen(["xdg-open", logs_dir])
            self._update_status(f"opened logs folder: {logs_dir}")
        except Exception as exc:  # pragma: no cover - platform dependent
            self._update_status(f"Failed to open logs folder: {exc}", error=True)

    # ------------------------------------------------------------------ #
    # I keep playback callbacks here.
    # ------------------------------------------------------------------ #

    def _on_launch_play(self) -> None:
        """Launch policy playback in a new Isaac Lab process."""
        isaaclab_bat = self._get_isaaclab_bat()

        if not os.path.isfile(isaaclab_bat):
            self._update_status(
                f"isaaclab.bat not found at {isaaclab_bat}", error=True
            )
            return

        if not os.path.isfile(PLAY_A2C_SCRIPT):
            self._update_status(
                f"Play script not found at {PLAY_A2C_SCRIPT}", error=True
            )
            return

        num_envs = self._play_envs_field.model.get_value_as_int()
        ckpt_path = self._ckpt_field.model.get_value_as_string()
        deterministic = self._deterministic_checkbox.model.get_value_as_bool()
        device_str = self._device_field.model.get_value_as_string()

        if not os.path.isfile(ckpt_path):
            self._update_status(f"Checkpoint not found: {ckpt_path}", error=True)
            return

        cmd = [
            isaaclab_bat,
            "-p",
            PLAY_A2C_SCRIPT,
            "--num_envs",
            str(num_envs),
            "--checkpoint",
            ckpt_path,
        ]

        if deterministic:
            cmd.append("--deterministic")
        if device_str:
            cmd.extend(["--device", device_str])

        try:
            pretty_cmd = " ".join(cmd)
            carb.log_info(
                "[MIE1075] Launching Kerrison A2C playback:\n  " + pretty_cmd
            )
            subprocess.Popen(cmd, cwd=ISAACLAB_ROOT)
            self._update_status("playback process launched (new Isaac Lab window).")
        except Exception as exc:  # pragma: no cover - platform dependent
            self._update_status(f"Failed to launch playback: {exc}", error=True)

    def _on_open_ckpt_folder(self) -> None:
        """Open the folder containing the checkpoint specified in the UI."""
        ckpt_path = self._ckpt_field.model.get_value_as_string()
        folder = (
            os.path.dirname(ckpt_path)
            if ckpt_path
            else os.path.dirname(DEFAULT_CHECKPOINT)
        )

        if not os.path.isdir(folder):
            self._update_status(f"checkpoint folder not found: {folder}", error=True)
            return

        try:
            if sys.platform.startswith("win"):
                os.startfile(folder)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
            self._update_status(f"opened checkpoint folder: {folder}")
        except Exception as exc:  # pragma: no cover - platform dependent
            self._update_status(f"Failed to open checkpoint folder: {exc}", error=True)


# -----------------------------------------------------------------------------
# I instantiate the UI when this script is imported in Isaac Lab / Isaac Sim.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# I build the UI when this script is executed inside Isaac Lab / Isaac Sim.
# -----------------------------------------------------------------------------

def main() -> None:
    global _launcher_window
    _bootstrap()
    _launcher_window = KerrisonRLLauncherUI()


main()
