"""
environment.py
--------------
Grid World Environment for Self-Reflective Agentic AI using Reinforcement Learning.

The agent navigates a 2D grid, avoiding obstacles and reaching the goal.
State: (row, col) position of the agent
Actions: 0=Up, 1=Down, 2=Left, 3=Right
"""

import numpy as np

class GridWorldEnv:
    """
    A simple Grid World environment.

    Grid layout (5x5 default):
        S = Start position
        G = Goal position
        X = Obstacle
        . = Free cell

    Example 5x5 Grid:
        S  .  .  .  .
        .  X  X  .  .
        .  .  .  X  .
        .  X  .  .  .
        .  .  .  .  G
    """

    def __init__(self, grid_size=5, max_steps=100):
        self.grid_size = grid_size
        self.max_steps = max_steps

        # Define action space: 0=Up, 1=Down, 2=Left, 3=Right
        self.action_space = 4
        self.action_map = {
            0: (-1, 0),  # Up    → row decreases
            1: (1, 0),   # Down  → row increases
            2: (0, -1),  # Left  → col decreases
            3: (0, 1),   # Right → col increases
        }

        # Define start, goal, and obstacles (fixed layout for reproducibility)
        self.start_state = (0, 0)
        self.goal_state  = (grid_size - 1, grid_size - 1)

        # Manually placed obstacles (row, col) — avoids blocking start/goal
        self.obstacles = {
            (1, 1), (1, 2),
            (2, 3),
            (3, 1),
        }

        # Current agent state and step counter
        self.agent_state = self.start_state
        self.current_step = 0

    def reset(self):
        """
        Reset the environment to the initial state.
        Returns the starting state.
        """
        self.agent_state = self.start_state
        self.current_step = 0
        return self.agent_state

    def step(self, action):
        """
        Take a step in the environment given an action.

        Args:
            action (int): One of [0, 1, 2, 3]

        Returns:
            next_state (tuple): New (row, col) position
            reward     (float): Reward received
            done       (bool):  Whether the episode has ended
            info       (dict):  Extra info (reason for termination)
        """
        self.current_step += 1

        row, col = self.agent_state
        dr, dc   = self.action_map[action]

        new_row = row + dr
        new_col = col + dc

        info = {"reason": None}

        # ── Boundary check: if the agent hits a wall, stay in place ──
        if not (0 <= new_row < self.grid_size and 0 <= new_col < self.grid_size):
            new_row, new_col = row, col  # bounce back
            reward = -0.5                # small penalty for hitting wall
            done   = False
            info["reason"] = "hit_wall"

        # ── Obstacle check ──
        elif (new_row, new_col) in self.obstacles:
            reward = -1.0               # penalty for hitting obstacle
            done   = True
            info["reason"] = "hit_obstacle"

        # ── Goal check ──
        elif (new_row, new_col) == self.goal_state:
            reward = 10.0               # big reward for reaching goal
            done   = True
            info["reason"] = "reached_goal"

        # ── Normal step ──
        else:
            reward = -0.1              # small negative reward per step (encourages efficiency)
            done   = False
            info["reason"] = "normal"

        # ── Max steps exceeded ──
        if self.current_step >= self.max_steps and not done:
            done = True
            reward = -1.0
            info["reason"] = "max_steps_exceeded"

        self.agent_state = (new_row, new_col)
        return self.agent_state, reward, done, info

    def render(self):
        """
        Print a simple ASCII representation of the grid.
        A = Agent, G = Goal, X = Obstacle, . = Free
        """
        print(f"\n{'─' * (self.grid_size * 3)}")
        for r in range(self.grid_size):
            row_str = ""
            for c in range(self.grid_size):
                if (r, c) == self.agent_state:
                    row_str += " A "
                elif (r, c) == self.goal_state:
                    row_str += " G "
                elif (r, c) in self.obstacles:
                    row_str += " X "
                else:
                    row_str += " . "
            print(row_str)
        print(f"{'─' * (self.grid_size * 3)}\n")

    def get_state_space_size(self):
        """Returns total number of possible states."""
        return self.grid_size * self.grid_size

    def state_to_index(self, state):
        """Convert (row, col) to a flat index for Q-table lookup."""
        return state[0] * self.grid_size + state[1]
