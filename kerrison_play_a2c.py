"""kerrison_play_a2c.py

Load a trained A2C policy for the Kerrison reach task and run it to visualize performance.

Intended launch paths:
- Command line via isaaclab.bat
- KerrisonRLLauncherUI inside Isaac

Example:

    cd C:\IsaacLabRelated\IsaacLab_VENV\IsaacLab_git
    isaaclab.bat -p C:\IsaacLabRelated\IsaacLab_VENV\MIE1075_Code\Initial_Attempt\Python\kerrison_play_a2c.py ^
        --device cuda:0 ^
        --num_envs 8 ^
        --checkpoint C:\IsaacLabRelated\IsaacLab_VENV\MIE1075_Code\Initial_Attempt\Python\logs\kerrison_a2c\kerrison_a2c_latest.pt ^
        --deterministic
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from isaaclab.app import AppLauncher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Play a trained A2C policy on the Kerrison reach task."
    )

    parser.add_argument(
        "--num_envs",
        type=int,
        default=8,
        help="Number of parallel environments.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained checkpoint (kerrison_a2c_latest.pt).",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use mean action instead of sampling (less jittery trajectories).",
    )

    AppLauncher.add_app_launcher_args(parser)
    return parser


def _extract_single_space(space):
    import gymnasium as gym  # imported here to avoid importing gym before Isaac app exists

    if isinstance(space, gym.spaces.Dict):
        if "policy" in space.spaces:
            return space.spaces["policy"]
        first_key = next(iter(space.spaces.keys()))
        return space.spaces[first_key]
    return space


def _obs_to_tensor(obs, device: torch.device, obs_dim: int) -> torch.Tensor:
    if isinstance(obs, dict):
        if "policy" in obs:
            obs = obs["policy"]
        else:
            obs = obs[next(iter(obs.keys()))]

    if isinstance(obs, torch.Tensor):
        out = obs
    else:
        out = torch.as_tensor(obs)
    out = out.to(device=device, dtype=torch.float32)
    return out.view(-1, obs_dim)


class ActorCritic(nn.Module):
    """Same architecture as in kerrison_train_a2c.py."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def get_dist(self, obs: torch.Tensor) -> Normal:
        mu = self.actor(obs)
        std = self.log_std.exp().expand_as(mu)
        return Normal(mu, std)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        dist = self.get_dist(obs)
        if deterministic:
            action = dist.mean
        else:
            action = dist.sample()
        value = self.critic(obs).squeeze(-1)
        return action, value


def play(args: argparse.Namespace, simulation_app) -> None:
    # Imports that require the app to exist
    import gymnasium as gym
    from TEST_kerrison_reach_env import KerrisonReachEnvCfg, KerrisonReachEnv

    if args.device is not None:
        device_str = args.device
    else:
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device_str)
    obs_dim = int(ckpt.get("obs_dim"))
    act_dim = int(ckpt.get("act_dim"))

    model = ActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=256).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    cfg = KerrisonReachEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = device_str

    env = KerrisonReachEnv(cfg=cfg, render_mode="rgb_array")
    num_envs = cfg.scene.num_envs

    obs_space = _extract_single_space(env.observation_space)
    assert int(np.prod(obs_space.shape)) == obs_dim, (
        f"Observation dim mismatch: env {int(np.prod(obs_space.shape))} vs ckpt {obs_dim}"
    )

    obs, _ = env.reset()
    obs = _obs_to_tensor(obs, device, obs_dim)

    print(
        f"[Kerrison-A2C-Play] Running policy from {ckpt_path} on device {device_str} "
        f"with {num_envs} parallel envs."
    )

    while simulation_app.is_running():
        with torch.no_grad():
            actions, values = model.act(obs, deterministic=args.deterministic)

        actions_env = actions.detach().cpu().numpy()
        next_obs, reward, terminated, truncated, info = env.step(actions_env)

        obs = _obs_to_tensor(next_obs, device, obs_dim)

    env.close()
    simulation_app.close()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    play(args, simulation_app)


if __name__ == "__main__":
    main()
