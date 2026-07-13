"""
Q-learning solution for FrozenLake-v1 with OpenGym/Gymnasium.

The file trains a tabular Q-learning agent, evaluates performance before and
after training, saves result plots, and records a final agent demonstration.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

try:
    import gymnasium as gym

    GYM_BACKEND = "gymnasium"
except ModuleNotFoundError:  # pragma: no cover - fallback for older setups
    try:
        import gym  # type: ignore

        GYM_BACKEND = "gym"
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependency: install gymnasium with `pip install gymnasium[toy-text]`."
        ) from exc


ACTION_NAMES = {
    0: "LEFT",
    1: "DOWN",
    2: "RIGHT",
    3: "UP",
}

ANSI_PATTERN = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class TrainingConfig:
    env_id: str = "FrozenLake-v1"
    episodes: int = 5000
    max_steps: int = 100
    alpha: float = 0.10
    gamma: float = 0.95
    epsilon_start: float = 1.00
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.0015
    eval_episodes: int = 500
    seed: int = 42
    is_slippery: bool = False


def make_env(config: TrainingConfig, render_mode: str | None = None):
    """Create the Gymnasium/Gym environment with a consistent FrozenLake setup."""
    kwargs: dict[str, Any] = {"render_mode": render_mode} if render_mode else {}
    if config.env_id == "FrozenLake-v1":
        kwargs["is_slippery"] = config.is_slippery
    env = gym.make(config.env_id, **kwargs)
    if not hasattr(env.observation_space, "n") or not hasattr(env.action_space, "n"):
        env.close()
        raise ValueError(
            "This implementation expects discrete state and action spaces. "
            "Use FrozenLake-v1, Taxi-v3, or another discrete Gym environment."
        )
    return env


def reset_env(env, seed: int | None = None) -> int:
    """Handle both Gymnasium and older Gym reset APIs."""
    result = env.reset(seed=seed)
    if isinstance(result, tuple):
        state, _info = result
        return int(state)
    return int(result)


def step_env(env, action: int) -> tuple[int, float, bool, dict[str, Any]]:
    """Handle both Gymnasium and older Gym step APIs."""
    result = env.step(action)
    if len(result) == 5:
        next_state, reward, terminated, truncated, info = result
        done = terminated or truncated
    else:  # pragma: no cover - older Gym compatibility
        next_state, reward, done, info = result
    return int(next_state), float(reward), bool(done), dict(info)


def clean_render(rendered: Any) -> str:
    """Convert Gym ANSI renders to plain text for readable submission files."""
    if rendered is None:
        return ""
    return ANSI_PATTERN.sub("", str(rendered)).strip("\n")


def render_state_grid(env, state: int) -> str:
    """Render FrozenLake map as plain text with A marking the agent position."""
    desc = getattr(env.unwrapped, "desc", None)
    if desc is None:
        return f"state={state}"

    rows: list[str] = []
    for row_index, row in enumerate(desc):
        cells: list[str] = []
        for col_index, value in enumerate(row):
            cell_index = row_index * len(row) + col_index
            cell = value.decode("utf-8") if isinstance(value, bytes) else str(value)
            cells.append("A" if cell_index == state else cell)
        rows.append("".join(cells))
    return "\n".join(rows)


def epsilon_for_episode(episode: int, config: TrainingConfig) -> float:
    """Exponential epsilon decay keeps early exploration high and late policy stable."""
    decayed = config.epsilon_start * np.exp(-config.epsilon_decay * episode)
    return float(max(config.epsilon_min, decayed))


def choose_action(q_table: np.ndarray, state: int, epsilon: float, rng: np.random.Generator) -> int:
    """Epsilon-greedy action selection."""
    if rng.random() < epsilon:
        return int(rng.integers(q_table.shape[1]))
    return int(np.argmax(q_table[state]))


def train_agent(config: TrainingConfig) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Train Q-learning agent and return Q-table plus tracking history."""
    env = make_env(config)
    state_count = int(env.observation_space.n)
    action_count = int(env.action_space.n)
    q_table = np.zeros((state_count, action_count), dtype=np.float64)
    rng = np.random.default_rng(config.seed)

    rewards: list[float] = []
    steps_per_episode: list[int] = []
    epsilons: list[float] = []

    for episode in range(config.episodes):
        state = reset_env(env, seed=config.seed + episode)
        epsilon = epsilon_for_episode(episode, config)
        total_reward = 0.0

        for step_index in range(config.max_steps):
            action = choose_action(q_table, state, epsilon, rng)
            next_state, reward, done, _info = step_env(env, action)

            best_next_q = np.max(q_table[next_state])
            target = reward + config.gamma * best_next_q * (not done)
            td_error = target - q_table[state, action]
            q_table[state, action] += config.alpha * td_error

            state = next_state
            total_reward += reward

            if done:
                break

        rewards.append(total_reward)
        steps_per_episode.append(step_index + 1)
        epsilons.append(epsilon)

    env.close()
    history = {
        "rewards": rewards,
        "steps": [float(value) for value in steps_per_episode],
        "epsilons": epsilons,
    }
    return q_table, history


def evaluate_policy(
    config: TrainingConfig,
    q_table: np.ndarray | None,
    random_policy: bool,
    episodes: int,
    seed_offset: int,
) -> dict[str, float]:
    """Evaluate random baseline or greedy Q-table policy."""
    env = make_env(config)
    rng = np.random.default_rng(config.seed + seed_offset)
    rewards: list[float] = []
    steps: list[int] = []
    successes = 0

    for episode in range(episodes):
        state = reset_env(env, seed=config.seed + seed_offset + episode)
        total_reward = 0.0

        for step_index in range(config.max_steps):
            if random_policy or q_table is None:
                action = int(rng.integers(env.action_space.n))
            else:
                action = int(np.argmax(q_table[state]))
            next_state, reward, done, _info = step_env(env, action)
            state = next_state
            total_reward += reward
            if done:
                break

        rewards.append(total_reward)
        steps.append(step_index + 1)
        successes += int(total_reward > 0)

    env.close()
    return {
        "episodes": float(episodes),
        "success_rate": successes / episodes,
        "average_reward": float(np.mean(rewards)),
        "average_steps": float(np.mean(steps)),
    }


def moving_average(values: list[float], window: int) -> np.ndarray:
    """Return moving average with a shorter prefix window at the beginning."""
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        return array
    output = np.empty_like(array)
    for index in range(len(array)):
        start = max(0, index - window + 1)
        output[index] = np.mean(array[start : index + 1])
    return output


def save_plots(
    output_dir: Path,
    q_table: np.ndarray,
    history: dict[str, list[float]],
    before: dict[str, float],
    after: dict[str, float],
) -> dict[str, str]:
    """Create the result plots required by the assignment."""
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_paths: dict[str, str] = {}

    rewards = history["rewards"]
    rolling_success = moving_average(rewards, window=100)
    episodes = np.arange(1, len(rewards) + 1)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(episodes, rewards, color="#9CA3AF", linewidth=0.8, label="Episode reward")
    axes[0].plot(episodes, rolling_success, color="#2563EB", linewidth=2.0, label="100-episode success rate")
    axes[0].set_ylabel("Reward / success")
    axes[0].set_title("Training curve")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(episodes, history["epsilons"], color="#F97316", linewidth=2.0)
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Epsilon")
    axes[1].set_title("Epsilon decay schedule")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    training_path = figures_dir / "training_curve.png"
    fig.savefig(training_path, dpi=180)
    plt.close(fig)
    plot_paths["training_curve"] = str(training_path)

    labels = ["Success rate", "Avg reward"]
    before_values = [before["success_rate"], before["average_reward"]]
    after_values = [after["success_rate"], after["average_reward"]]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, before_values, width, label="Before training", color="#9CA3AF")
    ax.bar(x + width / 2, after_values, width, label="After training", color="#2563EB")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Performance comparison")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    comparison_path = figures_dir / "before_after_comparison.png"
    fig.savefig(comparison_path, dpi=180)
    plt.close(fig)
    plot_paths["before_after_comparison"] = str(comparison_path)

    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(q_table, aspect="auto", cmap="viridis")
    ax.set_title("Learned Q-table values")
    ax.set_xlabel("Action")
    ax.set_ylabel("State")
    ax.set_xticks(range(q_table.shape[1]), [ACTION_NAMES.get(i, str(i)) for i in range(q_table.shape[1])])
    ax.set_yticks(range(q_table.shape[0]))
    fig.colorbar(image, ax=ax, label="Q-value")
    fig.tight_layout()
    q_table_path = figures_dir / "q_table_heatmap.png"
    fig.savefig(q_table_path, dpi=180)
    plt.close(fig)
    plot_paths["q_table_heatmap"] = str(q_table_path)

    return plot_paths


def record_demo(config: TrainingConfig, q_table: np.ndarray, output_dir: Path) -> dict[str, Any]:
    """Run one greedy episode and save an ANSI text demonstration."""
    env = make_env(config)
    state = reset_env(env, seed=config.seed + 99999)
    lines = [
        "Final Agent Demonstration",
        f"Environment: {config.env_id} (is_slippery={config.is_slippery})",
        "Policy: greedy action from learned Q-table",
        "Map symbols: S=start, F=frozen safe tile, H=hole, G=goal, A=agent",
        "",
    ]
    total_reward = 0.0
    trajectory: list[dict[str, Any]] = []

    lines.append("Initial state:")
    lines.append(render_state_grid(env, state))

    for step_number in range(1, config.max_steps + 1):
        action = int(np.argmax(q_table[state]))
        next_state, reward, done, _info = step_env(env, action)
        total_reward += reward
        trajectory.append(
            {
                "step": step_number,
                "state": state,
                "action": action,
                "action_name": ACTION_NAMES.get(action, str(action)),
                "next_state": next_state,
                "reward": reward,
            }
        )
        lines.append(
            f"Step {step_number}: state={state}, action={ACTION_NAMES.get(action, action)}, "
            f"next_state={next_state}, reward={reward:.1f}"
        )
        state = next_state
        lines.append(render_state_grid(env, state))
        if done:
            break

    env.close()
    success = total_reward > 0
    lines.append("")
    lines.append(f"Episode result: total_reward={total_reward:.1f}, success={success}")

    demo_path = output_dir / "results" / "final_agent_demo.txt"
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    demo_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "path": str(demo_path),
        "success": success,
        "total_reward": total_reward,
        "steps": len(trajectory),
        "trajectory": trajectory,
    }


def write_outputs(
    output_dir: Path,
    config: TrainingConfig,
    q_table: np.ndarray,
    history: dict[str, list[float]],
    before: dict[str, float],
    after: dict[str, float],
    plots: dict[str, str],
    demo: dict[str, Any],
) -> Path:
    """Persist results and machine-readable summary."""
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    np.save(results_dir / "q_table.npy", q_table)

    summary = {
        "backend": GYM_BACKEND,
        "config": asdict(config),
        "environment": {
            "state_space": int(q_table.shape[0]),
            "action_space": int(q_table.shape[1]),
            "actions": ACTION_NAMES,
            "reward": "FrozenLake gives reward 1 only when the agent reaches the goal; otherwise reward is 0.",
        },
        "before_training": before,
        "after_training": after,
        "training": {
            "final_100_episode_success_rate": float(np.mean(history["rewards"][-100:])),
            "best_100_episode_success_rate": float(np.max(moving_average(history["rewards"], 100))),
            "mean_reward_all_episodes": float(np.mean(history["rewards"])),
            "final_epsilon": float(history["epsilons"][-1]),
        },
        "plots": plots,
        "demo": demo,
    }
    metrics_path = results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return metrics_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate a Q-learning FrozenLake agent.")
    parser.add_argument("--episodes", type=int, default=TrainingConfig.episodes)
    parser.add_argument("--max-steps", type=int, default=TrainingConfig.max_steps)
    parser.add_argument("--alpha", type=float, default=TrainingConfig.alpha)
    parser.add_argument("--gamma", type=float, default=TrainingConfig.gamma)
    parser.add_argument("--epsilon-start", type=float, default=TrainingConfig.epsilon_start)
    parser.add_argument("--epsilon-min", type=float, default=TrainingConfig.epsilon_min)
    parser.add_argument("--epsilon-decay", type=float, default=TrainingConfig.epsilon_decay)
    parser.add_argument("--eval-episodes", type=int, default=TrainingConfig.eval_episodes)
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    parser.add_argument("--slippery", action="store_true", help="Use stochastic FrozenLake transitions.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for result files. Defaults to ./run_outputs next to this script.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        episodes=args.episodes,
        max_steps=args.max_steps,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        is_slippery=args.slippery,
    )
    output_dir = args.output_dir or (Path(__file__).resolve().parent / "run_outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    empty_q = np.zeros((16, 4), dtype=np.float64)
    before = evaluate_policy(config, empty_q, random_policy=True, episodes=config.eval_episodes, seed_offset=10_000)

    q_table, history = train_agent(config)
    after = evaluate_policy(config, q_table, random_policy=False, episodes=config.eval_episodes, seed_offset=20_000)
    plots = save_plots(output_dir, q_table, history, before, after)
    demo = record_demo(config, q_table, output_dir)
    metrics_path = write_outputs(output_dir, config, q_table, history, before, after, plots, demo)

    print("Q-learning training complete.")
    print(f"Backend: {GYM_BACKEND}")
    print(f"Environment: {config.env_id}, is_slippery={config.is_slippery}")
    print(f"Before training success rate: {before['success_rate']:.3f}")
    print(f"After training success rate:  {after['success_rate']:.3f}")
    print(f"Final 100-episode success:    {np.mean(history['rewards'][-100:]):.3f}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
