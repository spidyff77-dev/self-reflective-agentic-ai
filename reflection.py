"""
reflection.py
-------------
Self-Reflection Module for the RL Agent.

After every episode, this module analyses what happened and prints
a human-readable diagnosis + suggestion for improvement.

This is the "self-reflective" component referenced in the project title.
In future phases this will feed back into the agent's learning process.
"""

# Action labels for readable output
ACTION_NAMES = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}


class ReflectionModule:
    """
    Analyses episode outcomes and provides textual feedback.

    The reflection logic checks:
        1. Why did the episode end? (goal / obstacle / wall / max steps)
        2. Were there any repeated or looping actions?
        3. Was the episode efficient (few steps)?
    Then it suggests what the agent should improve next.
    """

    def __init__(self, max_steps=100, efficiency_threshold=0.4):
        """
        Args:
            max_steps             (int):   Same max_steps used in the environment.
            efficiency_threshold  (float): Fraction of max_steps below which we
                                           consider the episode 'efficient'.
        """
        self.max_steps            = max_steps
        self.efficiency_threshold = efficiency_threshold

        # Running counters across all episodes
        self.total_episodes       = 0
        self.success_count        = 0
        self.obstacle_hits        = 0
        self.timeout_count        = 0

    # ──────────────────────────────────────────────
    # MAIN REFLECTION ENTRY POINT
    # ──────────────────────────────────────────────

    def reflect(self, episode_num, total_reward, steps_taken, done_reason, actions_taken, epsilon):
        """
        Analyse a completed episode and print self-reflective commentary.

        Args:
            episode_num   (int):   Episode index (1-based)
            total_reward  (float): Cumulative reward for the episode
            steps_taken   (int):   Number of steps taken
            done_reason   (str):   Reason string from environment info dict
            actions_taken (list):  List of action indices taken this episode
            epsilon       (float): Current exploration rate of the agent
        """
        self.total_episodes += 1

        print(f"\n{'═' * 55}")
        print(f"  [Reflection] Episode {episode_num}")
        print(f"{'═' * 55}")

        # ── 1. Outcome diagnosis ──
        outcome, outcome_msg = self._diagnose_outcome(done_reason, total_reward)
        print(f"  Outcome       : {outcome_msg}")

        # ── 2. Efficiency analysis ──
        efficiency_msg = self._analyse_efficiency(steps_taken)
        print(f"  Efficiency    : {efficiency_msg}")

        # ── 3. Action pattern analysis ──
        repetition_msg = self._analyse_action_pattern(actions_taken)
        print(f"  Action Pattern: {repetition_msg}")

        # ── 4. Exploration state ──
        print(f"  Epsilon       : {epsilon:.4f}  "
              f"({'exploring heavily' if epsilon > 0.5 else 'more exploitation'})")

        # ── 5. Suggested improvement ──
        suggestion = self._suggest_improvement(outcome, steps_taken, actions_taken, epsilon)
        print(f"\n  💡 Suggestion : {suggestion}")
        print(f"{'═' * 55}\n")

    # ──────────────────────────────────────────────
    # INTERNAL ANALYSIS HELPERS
    # ──────────────────────────────────────────────

    def _diagnose_outcome(self, done_reason, total_reward):
        """
        Map the done_reason from the environment to a readable verdict.

        Returns:
            outcome     (str): Machine-readable tag
            outcome_msg (str): Human-readable message
        """
        if done_reason == "reached_goal":
            self.success_count += 1
            return "success", "✅ Agent reached the GOAL! Great job."

        elif done_reason == "hit_obstacle":
            self.obstacle_hits += 1
            return "obstacle", "❌ Agent hit an OBSTACLE and failed."

        elif done_reason == "max_steps_exceeded":
            self.timeout_count += 1
            return "timeout", f"⏱️  Agent ran out of steps (>{self.max_steps})."

        elif done_reason == "hit_wall":
            return "wall", "🧱 Episode ended bouncing into walls repeatedly."

        else:
            return "unknown", f"❓ Unknown termination reason: {done_reason}"

    def _analyse_efficiency(self, steps_taken):
        """Check whether the agent solved the episode efficiently."""
        ratio = steps_taken / self.max_steps

        if ratio <= self.efficiency_threshold * 0.5:
            return f"⚡ Very efficient — only {steps_taken} steps used."
        elif ratio <= self.efficiency_threshold:
            return f"✔️  Efficient — {steps_taken} steps used."
        elif ratio <= 0.75:
            return f"⚠️  Moderate — used {steps_taken}/{self.max_steps} steps."
        else:
            return f"🐢 Inefficient — used {steps_taken}/{self.max_steps} steps."

    def _analyse_action_pattern(self, actions_taken):
        """Detect if the agent is looping (oscillating between two actions)."""
        if len(actions_taken) < 4:
            return "Too few actions to analyse patterns."

        # Count action frequencies
        freq = {}
        for a in actions_taken:
            freq[a] = freq.get(a, 0) + 1

        # Dominant action (potential bias)
        dominant_action = max(freq, key=freq.get)
        dominant_pct    = 100 * freq[dominant_action] / len(actions_taken)

        # Detect oscillation: same two actions alternating
        oscillation = False
        if len(actions_taken) >= 6:
            pairs = [(actions_taken[i], actions_taken[i + 1]) for i in range(len(actions_taken) - 1)]
            pair_counts = {}
            for p in pairs:
                pair_counts[p] = pair_counts.get(p, 0) + 1
            top_pair_count = max(pair_counts.values())
            if top_pair_count > len(actions_taken) * 0.35:
                oscillation = True

        if oscillation:
            return f"🔁 Oscillation detected — agent may be stuck in a loop."
        elif dominant_pct > 60:
            return (f"📌 Heavily biased toward '{ACTION_NAMES[dominant_action]}' "
                    f"({dominant_pct:.0f}% of moves).")
        else:
            action_summary = ", ".join(
                f"{ACTION_NAMES[a]}:{c}" for a, c in sorted(freq.items())
            )
            return f"Balanced actions → {action_summary}"

    def _suggest_improvement(self, outcome, steps_taken, actions_taken, epsilon):
        """
        Return a context-aware text suggestion for the agent to improve.

        In future phases, these suggestions could directly modify hyperparameters
        or reward shaping. For now, they are informational.
        """
        if outcome == "success":
            if steps_taken / self.max_steps > self.efficiency_threshold:
                return ("Agent succeeded but used too many steps. "
                        "Consider adding a stronger step-penalty reward to encourage shorter paths.")
            else:
                return ("Excellent performance! Keep refining the policy — "
                        "try reducing epsilon faster to exploit the good strategy.")

        elif outcome == "obstacle":
            if epsilon > 0.5:
                return ("Agent is still exploring heavily (high epsilon). "
                        "It needs more episodes before it reliably avoids obstacles. "
                        "This is expected early in training.")
            else:
                return ("Agent hit an obstacle despite low epsilon — Q-values near "
                        "obstacles may be poorly estimated. "
                        "Consider increasing learning rate (alpha) or adding "
                        "negative reward shaping around obstacles.")

        elif outcome == "timeout":
            freq = {}
            for a in actions_taken:
                freq[a] = freq.get(a, 0) + 1
            if max(freq.values()) > len(actions_taken) * 0.4:
                return ("Agent seems stuck — possibly looping. "
                        "Consider adding an 'already-visited' penalty in the reward "
                        "to discourage revisiting the same cells.")
            else:
                return ("Agent ran out of steps without a clear loop pattern. "
                        "The path to the goal is unclear. "
                        "Try more episodes to allow Q-values to propagate from the goal state.")

        else:
            return "Continue training. More episodes will stabilise the Q-values."

    # ──────────────────────────────────────────────
    # SESSION SUMMARY
    # ──────────────────────────────────────────────

    def print_session_summary(self):
        """Print aggregated statistics at the end of a training session."""
        if self.total_episodes == 0:
            print("No episodes to summarise.")
            return

        success_rate = 100 * self.success_count / self.total_episodes

        print("\n" + "★" * 55)
        print("  SESSION SUMMARY — Self-Reflective RL Agent")
        print("★" * 55)
        print(f"  Total Episodes   : {self.total_episodes}")
        print(f"  Successes        : {self.success_count}  ({success_rate:.1f}%)")
        print(f"  Obstacle Hits    : {self.obstacle_hits}")
        print(f"  Timeouts         : {self.timeout_count}")

        if success_rate >= 80:
            verdict = "✅ Agent has converged well. Ready for Phase 2 (meta-learning)."
        elif success_rate >= 40:
            verdict = "⚠️  Partial convergence. More training or reward tuning needed."
        else:
            verdict = "❌ Agent is still largely random. Increase episodes or adjust hyperparameters."

        print(f"\n  Verdict: {verdict}")
        print("★" * 55 + "\n")
