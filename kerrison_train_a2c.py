"""kerrison_train_a2c.py

Train an A2C policy for the Kerrison reach task (Isaac Lab DirectRLEnv).

Typical launch:
    isaaclab.bat -p <path>\kerrison_train_a2c.py --device cuda:0 --num_envs 64
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from isaaclab.app import AppLauncher  # type: ignore

# ----------------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_ROOT = SCRIPT_DIR / "logs" / "kerrison_a2c"
DEFAULT_LOG_ROOT.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="A2C training for Kerrison reach task (DirectRLEnv)."
    )

    # RL / training hyperparameters
    parser.add_argument(
        "--num-envs",
        "--num_envs",
        dest="num_envs",
        type=int,
        default=64,
        help="Number of vectorized environments.",
    )
    parser.add_argument(
        "--num-attempts",
        "--num_attempts",
        dest="num_attempts",
        type=int,
        default=500,
        help=(
            "Total number of reach attempts (episodes) across all envs "
            "before stopping training."
        ),
    )
    parser.add_argument(
        "--rollout-length",
        "--rollout_len",
        dest="rollout_length",
        type=int,
        default=64,
        help="Rollout horizon (env steps) before each A2C update.",
    )
    # legacy; not used to control training length anymore
    parser.add_argument(
        "--total-steps",
        "--total_steps",
        dest="total_steps",
        type=int,
        default=0,
        help="[Legacy] Ignored; training length is controlled by --num-attempts.",
    )
    parser.add_argument(
        "--learning-rate",
        "--learning_rate",
        dest="learning_rate",
        type=float,
        default=3e-4,
        help="Adam learning rate.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor.",
    )
    parser.add_argument(
        "--gae-lambda",
        "--gae_lambda",
        dest="gae_lambda",
        type=float,
        default=0.95,
        help="GAE lambda.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--save-dir",
        "--save_dir",
        dest="save_dir",
        type=str,
        default=str(DEFAULT_LOG_ROOT),
        help=(
            "Root directory to store per-run folders. "
            "Each run gets its own subfolder with logs and checkpoints."
        ),
    )

    # Isaac Lab / Isaac Sim specific options (headless, renderer, device, etc.)
    AppLauncher.add_app_launcher_args(parser)

    args = parser.parse_args()

    # Fallback: if AppLauncher didn't set a device, choose a default
    if not getattr(args, "device", None):
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    return args


# ----------------------------------------------------------------------------
# Logging setup
# ----------------------------------------------------------------------------


def setup_logging(log_root: Path) -> tuple[logging.Logger, Path]:
    """Set up logging and create per-run folder + .txt log.

    Folder and file naming pattern:
        <log_root>/kerrison_train_a2c_DDMMMYYYY_HH-MM/
            kerrison_train_a2c_DDMMMYYYY_HH-MM.txt
            training_metrics.csv
            kerrison_a2c.pt
    """
    log_root = log_root.expanduser().resolve()
    log_root.mkdir(parents=True, exist_ok=True)

    script_base = Path(__file__).stem
    timestamp_str = datetime.now().strftime("%d%b%Y_%H-%M")
    run_name = f"{script_base}_{timestamp_str}"

    run_dir = log_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / f"{run_name}.txt"

    logger = logging.getLogger("kerrison_a2c")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Clear any existing handlers so each run gets a fresh file
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(
        logging.Formatter("%(levelname)s | %(message)s")
    )

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    # Header info for this run
    logger.info("=" * 80)
    logger.info("New Kerrison A2C training run started.")
    logger.info("Log root directory: %s", log_root)
    logger.info("Per-run folder: %s", run_dir)
    logger.info("Per-run log file: %s", log_path.name)
    logger.info("Script: %s", Path(__file__).name)
    logger.info("Start time (local): %s", datetime.now().isoformat(timespec="seconds"))
    logger.info("Python version: %s", sys.version.replace("\n", " "))
    logger.info(
        "Torch version: %s | CUDA available: %s",
        torch.__version__,
        torch.cuda.is_available(),
    )
    logger.info("Gymnasium version: %s", getattr(gym, "__version__", "unknown"))

    return logger, run_dir


# ----------------------------------------------------------------------------
# Actor–critic network
# ----------------------------------------------------------------------------


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()

        hidden_dim = 256

        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Policy head
        self.mu_head = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))

        # Value head
        self.v_head = nn.Linear(hidden_dim, 1)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.shared(x)
        mu = self.mu_head(feat)
        log_std = self.log_std.expand_as(mu)
        v = self.v_head(feat)
        return mu, log_std, v


# ----------------------------------------------------------------------------
# GAE
# ----------------------------------------------------------------------------


def compute_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    lam: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation.

    Args:
        rewards: [T, N]
        dones: [T, N] in {0, 1}
        values: [T, N]
        next_value: [N]
    """
    T, N = rewards.shape
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(N, device=rewards.device)

    for t in reversed(range(T)):
        mask = 1.0 - dones[t]  # 0 where done, 1 otherwise
        delta = rewards[t] + gamma * next_value * mask - values[t]
        gae = delta + gamma * lam * mask * gae
        advantages[t] = gae
        next_value = values[t]

    returns = advantages + values
    return advantages, returns


# ----------------------------------------------------------------------------
# Helpers for spaces and observations
# ----------------------------------------------------------------------------


def _extract_single_space(space: gym.Space) -> gym.Space:
    """Handle Dict/Box observation and action spaces from Isaac Lab."""
    if isinstance(space, gym.spaces.Dict):
        if "policy" in space.spaces:
            return space.spaces["policy"]
        first_key = next(iter(space.spaces.keys()))
        return space.spaces[first_key]
    return space


def _obs_to_tensor(obs, device: torch.device, obs_dim: int) -> torch.Tensor:
    """Convert env observation to a [N, obs_dim] float32 tensor on device."""
    if isinstance(obs, torch.Tensor):
        obs_t = obs.to(device=device, dtype=torch.float32)
    else:
        obs_arr = np.asarray(obs, dtype=np.float32)
        obs_t = torch.from_numpy(obs_arr).to(device)

    return obs_t.view(-1, obs_dim)


# ----------------------------------------------------------------------------
# Main training loop
# ----------------------------------------------------------------------------


def train_a2c(
    args: argparse.Namespace,
    simulation_app,
    logger: logging.Logger,
    run_dir: Path,
) -> None:
    """Run on-policy A2C training in the Kerrison reach environment."""
    # Resolve PyTorch device
    if "cuda" in args.device and torch.cuda.is_available():
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")

    logger.info("Using device: %s", device)

    # Basic seeding
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Import environment (your TEST_kerrison_reach_env with per-env targets)
    from TEST_kerrison_reach_env import KerrisonReachEnvCfg, KerrisonReachEnv  # type: ignore

    logger.info("Imported KerrisonReachEnv from TEST_kerrison_reach_env.")

    # Configure environment
    env_cfg = KerrisonReachEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = str(device)
    env_cfg.sim.use_gpu_pipeline = "cuda" in str(device)
    env_cfg.seed = args.seed  # deterministic env creation

    logger.info(
        "Environment config: num_envs=%d, sim_device=%s, use_gpu_pipeline=%s",
        env_cfg.scene.num_envs,
        env_cfg.sim.device,
        env_cfg.sim.use_gpu_pipeline,
    )
    logger.info(
        "Episode length: %.3f s | sim_dt=%.5f | decimation=%d",
        env_cfg.episode_length_s,
        getattr(env_cfg, "sim_dt", env_cfg.sim.dt),
        env_cfg.decimation,
    )
    logger.info(
        "Target tip position (world, env_0 analytic): %s",
        getattr(env_cfg, "target_tip_position_world", "N/A"),
    )
    logger.info(
        "Success tolerance (m): %.4f",
        getattr(env_cfg, "success_tolerance", float("nan")),
    )
    # Instantiate env
    env = KerrisonReachEnv(cfg=env_cfg, render_mode=None)
    logger.info("KerrisonReachEnv instantiated successfully.")

    # Number of vectorized environments
    num_envs = getattr(env, "num_envs", args.num_envs)

    # Infer observation/action spaces
    obs_space = _extract_single_space(env.observation_space)
    act_space = _extract_single_space(env.action_space)

    assert isinstance(
        obs_space, gym.spaces.Box
    ), "Observation space must be Box for this script."
    assert isinstance(
        act_space, gym.spaces.Box
    ), "Action space must be Box for this script."

    obs_shape = obs_space.shape
    act_shape = act_space.shape

    if len(obs_shape) > 1 and obs_shape[0] == num_envs:
        per_obs_shape = obs_shape[1:]
    else:
        per_obs_shape = obs_shape

    if len(act_shape) > 1 and act_shape[0] == num_envs:
        per_act_shape = act_shape[1:]
    else:
        per_act_shape = act_shape

    obs_dim = int(np.prod(per_obs_shape))
    act_dim = int(np.prod(per_act_shape))

    logger.info(
        "Observation space: %s (per-env shape=%s, dim=%d)",
        obs_space,
        per_obs_shape,
        obs_dim,
    )
    logger.info(
        "Action space: %s (per-env shape=%s, dim=%d)",
        act_space,
        per_act_shape,
        act_dim,
    )

    # Actor–critic
    model = ActorCritic(obs_dim, act_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    logger.info(
        "Initialized ActorCritic model with hidden_dim=256 and Adam lr=%.3e",
        args.learning_rate,
    )

    # Action bounds
    act_low_np = act_space.low
    act_high_np = act_space.high

    if act_low_np.shape == act_shape and len(act_shape) > 1 and act_shape[0] == num_envs:
        act_low_arr = act_low_np[0]
        act_high_arr = act_high_np[0]
    else:
        act_low_arr = act_low_np
        act_high_arr = act_high_np

    act_low = torch.as_tensor(act_low_arr, device=device, dtype=torch.float32)
    act_high = torch.as_tensor(act_high_arr, device=device, dtype=torch.float32)

    # Training parameters
    rollout_length = args.rollout_length
    gamma = args.gamma
    gae_lambda = args.gae_lambda

    value_coef = 0.25
    entropy_coef_start = 0.01
    entropy_coef_end = 0.0005
    entropy_anneal_frac = 0.3  # fraction of total episodes over which to anneal
    max_grad_norm = 0.5
    # Simple reward scaling to keep value targets numerically comfortable
    reward_scale = 0.2

    # Episode length in env steps for logging
    max_episode_length = getattr(env, "max_episode_length", None)
    if max_episode_length is None:
        env_dt = env_cfg.sim.dt * env_cfg.decimation
        max_episode_length = int(env_cfg.episode_length_s / env_dt)

    logger.info(
        "Training hyperparameters: rollout_length=%d, num_attempts=%d, "
        "max_episode_length=%d env steps (~%.2f s), gamma=%.3f, gae_lambda=%.3f, "
        "value_coef=%.3f, entropy_coef_start=%.3f, entropy_coef_end=%.3f, "
        "max_grad_norm=%.3f",
        rollout_length,
        args.num_attempts,
        max_episode_length,
        env_cfg.episode_length_s,
        gamma,
        gae_lambda,
        value_coef,
        entropy_coef_start,
        entropy_coef_end,
        max_grad_norm,
    )

    # Per-run directory for metrics and checkpoints
    log_dir = run_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = log_dir / "training_metrics.csv"
    metrics_new_file = not metrics_path.exists()
    metrics_file = metrics_path.open("a", newline="")
    metrics_writer = csv.writer(metrics_file)
    if metrics_new_file:
        metrics_writer.writerow(
            [
                "update_idx",
                "global_step",
                "total_episodes",
                "loss",
                "policy_loss",
                "value_loss",
                "entropy",
                "explained_var",
                "episodes_update",
                "successes_update",
                "success_rate_update",
                "total_successes",
                "success_rate_cumulative",
                "avg_distance",
            ]
        )
        metrics_file.flush()
        logger.info("Created metrics CSV at %s", metrics_path)
    else:
        logger.info("Appending to existing metrics CSV at %s", metrics_path)

    # Initial reset
    obs, _ = env.reset()
    logger.info("Environment reset completed.")
    obs_t = _obs_to_tensor(obs, device, obs_dim)

    global_step = 0
    total_episodes = 0
    total_successes = 0
    update_idx = 0


    logger.info(
        "Starting main training loop, stopping after %d total attempts (episodes).",
        args.num_attempts,
    )

    try:
        # Continue until we hit the requested number of attempts or the app stops
        while simulation_app.is_running() and total_episodes < args.num_attempts:
            update_idx += 1
            episodes_update = 0
            successes_update = 0
            
            # Rollout storage: [T, N, ...]
            obs_buf = torch.zeros((rollout_length, num_envs, obs_dim), device=device)
            actions_buf = torch.zeros((rollout_length, num_envs, act_dim), device=device)
            log_probs_buf = torch.zeros((rollout_length, num_envs), device=device)
            values_buf = torch.zeros((rollout_length, num_envs), device=device)
            rewards_buf = torch.zeros((rollout_length, num_envs), device=device)
            dones_buf = torch.zeros((rollout_length, num_envs), device=device)

            early_terminate = False
            T_actual = 0

            for t in range(rollout_length):
                if not simulation_app.is_running():
                    logger.warning(
                        "Simulation app stopped running during update %d at rollout "
                        "step %d. Terminating training loop early.",
                        update_idx,
                        t,
                    )
                    early_terminate = True
                    break

                T_actual = t + 1
                obs_buf[t] = obs_t

                # Forward pass
                mu, log_std, value = model(obs_t)
                std = log_std.exp()
                dist = torch.distributions.Normal(mu, std)

                action = dist.rsample()
                log_prob = dist.log_prob(action).sum(-1)  # [N]
                value = value.squeeze(-1)  # [N]

                # Clip action to env bounds
                action_clipped = torch.clamp(action, act_low, act_high)

                actions_buf[t] = action_clipped
                log_probs_buf[t] = log_prob
                values_buf[t] = value

                # Step environment
                next_obs, reward, terminated, truncated, info = env.step(action_clipped)

                # Convert outputs to tensors on device
                if not isinstance(reward, torch.Tensor):
                    reward = torch.as_tensor(reward, dtype=torch.float32, device=device)
                else:
                    reward = reward.to(device=device, dtype=torch.float32)

                # Scale rewards to keep value targets in a comfortable range
                reward = reward * reward_scale

                if not isinstance(terminated, torch.Tensor):
                    terminated = torch.as_tensor(
                        terminated, dtype=torch.bool, device=device
                    )
                else:
                    terminated = terminated.to(device=device, dtype=torch.bool)

                if not isinstance(truncated, torch.Tensor):
                    truncated = torch.as_tensor(
                        truncated, dtype=torch.bool, device=device
                    )
                else:
                    truncated = truncated.to(device=device, dtype=torch.bool)

                done = torch.logical_or(terminated, truncated).to(dtype=torch.float32)

                rewards_buf[t] = reward.view(num_envs)
                dones_buf[t] = done.view(num_envs)

                # Count completed attempts (episodes) and successes
                episodes_this_step = int(done.sum().item())
                successes_this_step = int(terminated.to(dtype=torch.float32).sum().item())

                episodes_update += episodes_this_step
                successes_update += successes_this_step
                total_episodes += episodes_this_step
                total_successes += successes_this_step

                # Prepare next observation
                obs_t = _obs_to_tensor(next_obs, device, obs_dim)
                global_step += num_envs

                if total_episodes >= args.num_attempts:
                    # We have reached the desired number of attempts; stop collecting
                    break

            if early_terminate or T_actual == 0:
                break  # stop training if app died or we collected nothing

            # Slice buffers down to the actual number of steps used this update
            obs_used = obs_buf[:T_actual]
            actions_used = actions_buf[:T_actual]
            log_probs_used = log_probs_buf[:T_actual]
            values_used = values_buf[:T_actual]
            rewards_used = rewards_buf[:T_actual]
            dones_used = dones_buf[:T_actual]

            # Bootstrap value for last observation
            with torch.no_grad():
                _, _, next_value = model(obs_t)
                next_value = next_value.squeeze(-1)  # [N]

            # Compute GAE on [T_actual, N]
            advantages, returns = compute_gae(
                rewards=rewards_used,
                dones=dones_used,
                values=values_used,
                next_value=next_value,
                gamma=gamma,
                lam=gae_lambda,
            )

            # Flatten [T, N, ...] -> [T*N, ...]
            T = T_actual
            b_obs = obs_used.reshape(T * num_envs, obs_dim)
            b_actions = actions_used.reshape(T * num_envs, act_dim)
            b_log_probs = log_probs_used.reshape(T * num_envs)
            b_advantages = advantages.reshape(T * num_envs)
            b_returns = returns.reshape(T * num_envs)

            # Normalize advantages
            b_advantages = (b_advantages - b_advantages.mean()) / (
                b_advantages.std() + 1e-8
            )
            # Clip extreme advantages to reduce the impact of outliers
            b_advantages = torch.clamp(b_advantages, -10.0, 10.0)

            # Re-evaluate actions
            mu, log_std, value_pred = model(b_obs)
            std = log_std.exp()
            dist = torch.distributions.Normal(mu, std)

            new_log_probs = dist.log_prob(b_actions).sum(-1)
            entropy = dist.entropy().sum(-1)

            # A2C losses
            policy_loss = -(b_advantages.detach() * new_log_probs).mean()
            value_loss = nn.functional.mse_loss(value_pred.squeeze(-1), b_returns)
            entropy_loss = -entropy.mean()

            # Exponentially anneal entropy coefficient over the first portion of training
            denom_episodes = max(1, int(args.num_attempts * entropy_anneal_frac))
            progress_frac = min(1.0, total_episodes / denom_episodes)

            # start * (end/start) ** progress_frac  → exponential decay from start to end
            entropy_coef_now = entropy_coef_start * (
                entropy_coef_end / entropy_coef_start
            ) ** progress_frac

            loss = policy_loss + value_coef * value_loss + entropy_coef_now * entropy_loss


            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            # Diagnostics
            explained_var = 1.0 - (
                b_returns - value_pred.squeeze(-1)
            ).var() / b_returns.var()
            entropy_scalar = -entropy_loss.item()

            # New metric: average distance between Kerrison tip and IK target spheres
            with torch.no_grad():
                distances = env.get_tip_target_distances()   # [num_envs]
                avg_distance = distances.mean().item()


            # Success statistics
            if episodes_update > 0:
                success_rate_update = successes_update / episodes_update
            else:
                success_rate_update = 0.0

            if total_episodes > 0:
                success_rate_cumulative = total_successes / total_episodes
            else:
                success_rate_cumulative = 0.0

            log_msg = (
                f"[Update {update_idx}] "
                f"Step {global_step} | "
                f"Episodes {total_episodes}/{args.num_attempts} | "
                f"Loss: {loss.item():.3f} | "
                f"Policy: {policy_loss.item():.3f} | "
                f"Value: {value_loss.item():.3f} | "
                f"Entropy: {entropy_scalar:.3f} "
                f"(coef={entropy_coef_now:.4f}) | "
                f"Expl.Var: {explained_var.item():.3f} | "
                f"Eps(upd): {episodes_update:.0f} | "
                f"Succ(upd): {success_rate_update:.3f} | "
                f"Succ(total): {success_rate_cumulative:.3f} | "
                f"AvgDist: {avg_distance:.4f}"
            )

            logger.info(log_msg)

            # Persist metrics to CSV
            metrics_writer.writerow(
                [
                    update_idx,
                    global_step,
                    total_episodes,
                    f"{loss.item():.6f}",
                    f"{policy_loss.item():.6f}",
                    f"{value_loss.item():.6f}",
                    f"{entropy_scalar:.6f}",
                    f"{explained_var.item():.6f}",
                    episodes_update,
                    successes_update,
                    f"{success_rate_update:.6f}",
                    total_successes,
                    f"{success_rate_cumulative:.6f}",
                    f"{avg_distance:.6f}",
                ]
            )

            metrics_file.flush()

            # Periodic checkpoint
            if (update_idx % 10) == 0 or total_episodes >= args.num_attempts:
                ckpt_path = log_dir / "kerrison_a2c.pt"
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "obs_dim": obs_dim,
                        "act_dim": act_dim,
                        "args": vars(args),
                    },
                    ckpt_path,
                )
                logger.info(
                    "Saved checkpoint to: %s (episodes %d/%d)",
                    ckpt_path,
                    total_episodes,
                    args.num_attempts,
                )

        logger.info(
            "Training loop finished. Total episodes completed: %d (target %d).",
            total_episodes,
            args.num_attempts,
        )

    finally:
        metrics_file.close()
        env.close()
        logger.info("Environment closed. Training loop finished.")


# ----------------------------------------------------------------------------
# Entrypoint
# ----------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    # Base logs root (e.g., logs/kerrison_a2c)
    base_log_root = Path(args.save_dir)

    # Set up logging and per-run folder
    logger, run_dir = setup_logging(base_log_root)
    logger.info("Parsed CLI arguments: %s", vars(args))

    logger.info("Creating Isaac Lab / Isaac Sim application...")
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    logger.info("Simulation app created: %s", simulation_app)

    try:
        train_a2c(args, simulation_app, logger, run_dir)
        logger.info("Kerrison A2C training completed normally.")
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user (KeyboardInterrupt).")
        raise
    except Exception:
        logger.exception("Training terminated due to an unexpected exception.")
        raise
    finally:
        logger.info("Closing simulation app...")
        try:
            simulation_app.close()
        except Exception:
            logger.exception("Exception while closing simulation app.")
        logger.info("Simulation app closed. Script exiting.")


if __name__ == "__main__":
    main()
