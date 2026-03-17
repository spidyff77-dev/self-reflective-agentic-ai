"""
agent.py
--------
Q-Learning Agent for Self-Reflective Agentic AI using Reinforcement Learning.

The agent learns a policy by maintaining a Q-table:
    Q[state][action] → expected cumulative reward

Learning is driven by the Bellman equation:
    Q(s, a) ← Q(s, a) + α * [r + γ * max Q(s', a') - Q(s, a)]
"""

import numpy as np
import random


class QLearningAgent:
    """
    A basic Q-Learning agent with epsilon-greedy exploration.

    Attributes:
        state_size  (int):   Total number of states in the environment
        action_size (int):   Total number of possible actions
        alpha       (float): Learning rate (how fast we update Q values)
        gamma       (float): Discount factor (importance of future rewards)
        epsilon     (float): Exploration rate (probability of random action)
        epsilon_min (float): Minimum value epsilon can decay to
        epsilon_decay(float):Factor to reduce epsilon after each episode
        q_table     (ndarray): The Q-value table of shape [state_size, action_size]
    """

    def __init__(
        self,
        state_size,
        action_size,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
    ):
        self.state_size   = state_size
        self.action_size  = action_size

        # Hyperparameters
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Initialize Q-table with zeros
        # Rows = states, Columns = actions
        self.q_table = np.zeros((state_size, action_size))

        # Tracking for self-reflection module
        self.last_episode_actions = []   # records actions taken in the latest episode
        self.total_episodes = 0

    # ──────────────────────────────────────────────
    # ACTION SELECTION
    # ──────────────────────────────────────────────

    def choose_action(self, state_index):
        """
        Choose an action using the epsilon-greedy policy.

        With probability epsilon  → explore (random action)
        With probability 1-epsilon → exploit (best known action)

        Args:
            state_index (int): Flat index of the current state

        Returns:
            action (int): Chosen action index
        """
        if random.uniform(0, 1) < self.epsilon:
            # Exploration: pick a random action
            action = random.randint(0, self.action_size - 1)
        else:
            # Exploitation: pick action with highest Q value
            action = np.argmax(self.q_table[state_index])

        # Log action for reflection module
        self.last_episode_actions.append(action)

        return action

    # ──────────────────────────────────────────────
    # Q-TABLE UPDATE
    # ──────────────────────────────────────────────

    def update_q_table(self, state_index, action, reward, next_state_index, done):
        """
        Update Q-value using the Bellman equation.

        Q(s, a) ← Q(s, a) + α * [target - Q(s, a)]
        where target = r                         (if terminal state)
                     = r + γ * max_a' Q(s', a') (if non-terminal)

        Args:
            state_index      (int):   Current state (flat index)
            action           (int):   Action taken
            reward           (float): Reward received
            next_state_index (int):   Next state (flat index)
            done             (bool):  Whether episode ended
        """
        current_q = self.q_table[state_index][action]

        if done:
            # Terminal state: no future rewards
            target = reward
        else:
            # Non-terminal: add discounted future reward
            best_next_q = np.max(self.q_table[next_state_index])
            target = reward + self.gamma * best_next_q

        # Bellman update
        self.q_table[state_index][action] = current_q + self.alpha * (target - current_q)

    # ──────────────────────────────────────────────
    # EPSILON DECAY
    # ──────────────────────────────────────────────

    def decay_epsilon(self):
        """
        Reduce epsilon after each episode (less exploration over time).
        Epsilon is clamped to epsilon_min so the agent never fully stops exploring.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ──────────────────────────────────────────────
    # EPISODE LIFECYCLE
    # ──────────────────────────────────────────────

    def start_episode(self):
        """Reset per-episode tracking before a new episode begins."""
        self.last_episode_actions = []

    def end_episode(self):
        """Called at the end of each episode; increments counter and decays epsilon."""
        self.total_episodes += 1
        self.decay_epsilon()

    # ──────────────────────────────────────────────
    # UTILITY
    # ──────────────────────────────────────────────

    def get_q_values(self, state_index):
        """Return Q-values for all actions in a given state."""
        return self.q_table[state_index]

    def get_best_action(self, state_index):
        """Return the greedy best action for a given state (no exploration)."""
        return np.argmax(self.q_table[state_index])

    def get_stats(self):
        """Return a summary dict for logging/reflection."""
        return {
            "total_episodes": self.total_episodes,
            "epsilon":        round(self.epsilon, 4),
            "q_table_mean":   round(float(np.mean(self.q_table)), 4),
            "q_table_max":    round(float(np.max(self.q_table)), 4),
        }
