# RL Q-Learning with OpenGym

This project implements a tabular Q-learning solution for `FrozenLake-v1` using
Gymnasium. The default run uses the
deterministic 4x4 FrozenLake map (`is_slippery=False`) so the Q-table learning
process and final demonstration are clear and reproducible. The script also
supports stochastic FrozenLake with `--slippery`.

## Run

```bash
pip install -r requirements.txt
python q_learning_frozenlake.py
```

Optional stochastic version:

```bash
python q_learning_frozenlake.py --slippery --episodes 12000
```

## What the script produces

The default command writes a `run_outputs/` folder containing:

- `figures/training_curve.png`: reward per episode and 100-episode success rate.
- `figures/before_after_comparison.png`: random policy vs trained policy.
- `figures/q_table_heatmap.png`: learned Q-values by state and action.
- `results/metrics.json`: configuration, evaluation scores, and summary metrics.
- `results/final_agent_demo.txt`: step-by-step final greedy agent trajectory.
- `results/q_table.npy`: saved learned Q-table.

## Implementation checklist

- Environment analysis: discrete state space and discrete action space are checked.
- Q-table initialization: `np.zeros((state_count, action_count))`.
- Hyperparameters: alpha `0.10`, gamma `0.95`, epsilon decay from `1.00` to `0.01`.
- Action selection: epsilon-greedy exploration/exploitation.
- Q-value update: `Q(s,a) <- Q(s,a) + alpha * (r + gamma * max Q(s',a') - Q(s,a))`.
- Training loop: episode-based loop with terminal-state handling.
- Performance evaluation: before/after success rate, average reward, and steps.
- Results: plots, Q-table, metrics JSON, and final agent demonstration.
