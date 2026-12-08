"""The four learning methods, written by hand (no RL library).

Every method learns only from observed transitions (state, action, reward, next_state).
A game-ending transition has next_state == END: its continuation value is zero.
States can be any hashable label: "A".."E" in the paper replay,
(player_sum, dealer_showing, usable_ace) tuples in the simulated games.
"""
import random
from collections import Counter, defaultdict

END = "END"
STICK, HIT = 0, 1
ACTIONS = (STICK, HIT)                  # Gymnasium: 0 = stick, 1 = hit
ACTION_NAMES = {STICK: "stick", HIT: "hit"}


def fixed_policy_action(player_sum):
    """The baseline to evaluate: hit below 20, stick at 20 or 21."""
    return HIT if player_sum < 20 else STICK


# ---------------------------------------------------------------------------
# 1. Model-based learning: count transitions, then evaluate the policy on the learned model
# ---------------------------------------------------------------------------
class ModelBased:
    def __init__(self):
        self.n_sa = Counter()               # N(s, a)
        self.n_sas = Counter()              # N(s, a, s')
        self.reward_sum = defaultdict(float)  # sum of rewards seen for (s, a, s')
        self.states = set()

    def observe(self, s, a, r, s2):
        self.states.add(s)
        self.n_sa[(s, a)] += 1
        self.n_sas[(s, a, s2)] += 1
        self.reward_sum[(s, a, s2)] += r

    def observed(self, s, a):
        return self.n_sa[(s, a)] > 0

    def outcomes(self, s, a):
        """Learned model for (s, a): list of (T_hat, s', R_hat). Empty if (s, a) was never tried."""
        total = self.n_sa[(s, a)]
        return [(n / total, s2, self.reward_sum[(s0, a0, s2)] / n)
                for (s0, a0, s2), n in self.n_sas.items() if s0 == s and a0 == a]

    def evaluate(self, policy, tolerance=None, max_sweeps=10_000, sweeps=None):
        """Synchronous fixed-policy evaluation on the learned model, starting from V0 = 0.

        V_{k+1}(s) = sum over s' of T_hat(s, pi(s), s') * (R_hat + V_k(s'))     (no max, gamma = 1)

        A state whose policy action was never observed has no estimate (None), and so has a
        state whose observed successor has no estimate. Nothing is filled in from the real rules.
        Give `sweeps` for an exact number of sweeps, or `tolerance` to run until convergence.
        """
        models = {s: self.outcomes(s, policy(s)) for s in self.states}
        missing = {s for s, m in models.items() if not m}
        # a value depending on a successor without an estimate is also missing
        changed = True
        affected = set()
        while changed:
            changed = False
            for s, m in models.items():
                if s not in missing and any(s2 != END and (s2 not in models or s2 in missing) for _, s2, _ in m):
                    missing.add(s)
                    affected.add(s)
                    changed = True
        values = {s: 0.0 for s in models if s not in missing}
        history = [dict(values)]
        limit = sweeps if sweeps is not None else max_sweeps
        change, converged = None, False
        for k in range(1, limit + 1):
            new = {s: sum(p * (r + (0.0 if s2 == END else values[s2])) for p, s2, r in models[s])
                   for s in values}            # uses only the previous sweep's values
            change = max((abs(new[s] - values[s]) for s in values), default=0.0)
            values = new
            history.append(dict(values))
            if sweeps is None and change < tolerance:
                converged = True
                break
        return {"values": values, "history": history, "sweeps": len(history) - 1, "final_change": change,
                "converged": converged if sweeps is None else None,
                "missing": missing, "affected_by_missing_successor": affected}


# ---------------------------------------------------------------------------
# 2. Direct evaluation (every-visit Monte Carlo)
# ---------------------------------------------------------------------------
class MonteCarlo:
    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.return_sum = defaultdict(float)
        self.count = Counter()

    def process_game(self, transitions):
        """transitions: [(s, a, r, s2), ...] of ONE complete game. Returns [(s, G)] for every visit."""
        g, out = 0.0, []
        for s, a, r, s2 in reversed(transitions):
            g = r + self.gamma * g               # return from this visit until the game ends
            out.append((s, g))
        out.reverse()
        for s, g in out:
            self.return_sum[s] += g
            self.count[s] += 1
        return out

    def value(self, s):
        return self.return_sum[s] / self.count[s] if self.count[s] else None


# ---------------------------------------------------------------------------
# 3. TD(0): update after every transition, bootstrapping from V(s')
# ---------------------------------------------------------------------------
class TD0:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.V = defaultdict(float)
        self.visits = Counter()

    def update(self, s, r, s2):
        old = self.V[s]
        succ = 0.0 if s2 == END else self.V[s2]   # terminal continuation is zero
        target = r + self.gamma * succ
        self.V[s] = old + self.alpha * (target - old)
        self.visits[s] += 1
        return {"state": s, "old": old, "reward": r, "successor_value": succ, "target": target, "new": self.V[s]}


# ---------------------------------------------------------------------------
# 4. Q-learning: update Q(s, a) with the max over BOTH actions at s'
# ---------------------------------------------------------------------------
class QLearning:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.Q = defaultdict(float)               # untried actions stay at 0
        self.visits = Counter()                   # N(s, a)

    def max_q(self, s):
        return 0.0 if s == END else max(self.Q[(s, a)] for a in ACTIONS)

    def update(self, s, a, r, s2):
        old = self.Q[(s, a)]
        best_next = self.max_q(s2)
        target = r + self.gamma * best_next
        self.Q[(s, a)] = old + self.alpha * (target - old)
        self.visits[(s, a)] += 1
        return {"state": s, "action": a, "old": old, "reward": r, "max_successor_q": best_next,
                "target": target, "new": self.Q[(s, a)]}

    def greedy_actions(self, s):
        best = max(self.Q[(s, a)] for a in ACTIONS)
        return [a for a in ACTIONS if self.Q[(s, a)] == best]

    def choose(self, s, rng: random.Random, epsilon):
        """Epsilon-greedy: explore uniformly with probability epsilon, otherwise greedy with random ties."""
        if epsilon > 0 and rng.random() < epsilon:
            return rng.choice(ACTIONS)
        return rng.choice(self.greedy_actions(s))
