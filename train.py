"""
train.py
--------
Training loop for Self-Reflective Agentic AI using Reinforcement Learning.

Workflow per episode:
    1. Reset environment → get initial state
    2. Agent selects action (epsilon-greedy)
    3. Environment returns next state, reward, done
    4. Agent updates Q-table (Bellman equation)
    5. Repeat until done
    6. ReflectionModule analyses the episode

Run:
    python train.py
"""

import random
import numpy as np

from environment import GridWorldEnv
from agent      import QLearningAgent
from reflection import ReflectionModule


# ──────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────

GRID_SIZE      = 5         # Size of the grid (GRID_SIZE x GRID_SIZE)
MAX_STEPS      = 100       # Max steps allowed per episode
NUM_EPISODES   = 300       # Total training episodes

# Agent hyperparameters
ALPHA          = 0.1       # Learning rate
GAMMA          = 0.95      # Discount factor
EPSILON_START  = 1.0       # Initial exploration rate
EPSILON_MIN    = 0.05      # Minimum exploration rate
EPSILON_DECAY  = 0.995     # Decay per episode

# Reflection: print reflection every N episodes
REFLECT_EVERY  = 50        # How often to trigger the reflection module
PRINT_EVERY    = 10        # How often to print episode stats to console

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ──────────────────────────────────────────────────────
# INITIALISE COMPONENTS
# ──────────────────────────────────────────────────────

env = GridWorldEnv(grid_size=GRID_SIZE, max_steps=MAX_STEPS)

agent = QLearningAgent(
    state_size    = env.get_state_space_size(),
    action_size   = env.action_space,
    alpha         = ALPHA,
    gamma         = GAMMA,
    epsilon       = EPSILON_START,
    epsilon_min   = EPSILON_MIN,
    epsilon_decay = EPSILON_DECAY,
)

reflector = ReflectionModule(max_steps=MAX_STEPS)

# ──────────────────────────────────────────────────────
# TRAINING LOOP
# ──────────────────────────────────────────────────────

print("=" * 55)
print("  Self-Reflective Agentic AI — Training Started")
print(f"  Grid: {GRID_SIZE}x{GRID_SIZE} | Episodes: {NUM_EPISODES}")
print("=" * 55)

episode_rewards = []  # Track total reward per episode for analysis
episode_steps   = []  # Track steps per episode

for episode in range(1, NUM_EPISODES + 1):

    # ── Reset environment and agent episode state ──
    state       = env.reset()
    state_idx   = env.state_to_index(state)

    agent.start_episode()

    total_reward = 0.0
    done         = False
    done_reason  = "unknown"

    # ── Inner step loop ──
    while not done:
        # Agent picks action
        action = agent.choose_action(state_idx)

        # Environment processes action
        next_state, reward, done, info = env.step(action)
        next_state_idx = env.state_to_index(next_state)

        # Agent learns from transition
        agent.update_q_table(state_idx, action, reward, next_state_idx, done)

        # Move to next state
        state       = next_state
        state_idx   = next_state_idx
        total_reward += reward

        # Track last termination reason
        if done:
            done_reason = info.get("reason", "unknown")

    # ── End of episode ──
    agent.end_episode()
    episode_rewards.append(total_reward)
    episode_steps.append(env.current_step)

    # ── Periodic console logging ──
    if episode % PRINT_EVERY == 0 or episode == 1:
        avg_reward = np.mean(episode_rewards[-PRINT_EVERY:])
        print(
            f"  Episode {episode:>4}/{NUM_EPISODES}  |  "
            f"Reward: {total_reward:>7.2f}  |  "
            f"Steps: {env.current_step:>4}  |  "
            f"Epsilon: {agent.epsilon:.4f}  |  "
            f"AvgReward(last {PRINT_EVERY}): {avg_reward:.2f}"
        )

    # ── Periodic self-reflection ──
    if episode % REFLECT_EVERY == 0:
        reflector.reflect(
            episode_num   = episode,
            total_reward  = total_reward,
            steps_taken   = env.current_step,
            done_reason   = done_reason,
            actions_taken = agent.last_episode_actions,
            epsilon       = agent.epsilon,
        )

# ──────────────────────────────────────────────────────
# POST-TRAINING
# ──────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  Training Complete!")
print("=" * 55)

# Print agent stats
stats = agent.get_stats()
print(f"  Total Episodes  : {stats['total_episodes']}")
print(f"  Final Epsilon   : {stats['epsilon']}")
print(f"  Q-Table Mean    : {stats['q_table_mean']}")
print(f"  Q-Table Max     : {stats['q_table_max']}")

# Calculate success rate from last 50 episodes
# (A successful episode has total reward > 5, i.e. the agent reached the goal)
last_50_rewards = episode_rewards[-50:]
success_count   = sum(1 for r in last_50_rewards if r > 5.0)
print(f"\n  Success Rate (last 50 eps): {success_count}/50  ({success_count * 2}%)")

# Show the learned Q-table (optional visual snapshot)
print("\n  Learned Q-Table (rows=states, cols=actions [U,D,L,R]):")
print("  " + "-" * 45)
for s in range(env.get_state_space_size()):
    row = s // GRID_SIZE
    col = s  % GRID_SIZE
    q   = agent.get_q_values(s)
    print(f"  State ({row},{col}) → U:{q[0]:+.3f}  D:{q[1]:+.3f}  "
          f"L:{q[2]:+.3f}  R:{q[3]:+.3f}")
print("  " + "-" * 45)

# Session summary from reflection module
reflector.print_session_summary()

# Render final grid state
print("  Final Grid State:")
env.render()
