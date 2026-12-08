"""Part D (1): evaluate the fixed policy "hit below 20, stick at 20/21" from simulated games.

    python fixed_policy_eval.py

For each seed 11, 22, 33: deal 10,000 games with Gymnasium Blackjack-v1 (natural=False, sab=False),
save every step, then feed the SAME saved games in the SAME order to
model-based evaluation, every-visit Monte Carlo and TD(0). Estimates are saved after 100, 1,000, 10,000 games.

Output: outputs/logs/fixed_policy_seed{seed}.csv          one row per player action
        outputs/fixed-policy/estimates_seed{seed}.csv      all states x checkpoints x methods (long format)
        outputs/fixed-policy/tables_seed{seed}.md          value and visit tables by player sum x dealer card
        outputs/fixed-policy/summary.md                    coverage, convergence, chosen states
"""
import csv
from pathlib import Path

import gymnasium as gym

from learners import END, MonteCarlo, ModelBased, TD0, fixed_policy_action

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "outputs" / "logs"
OUT = ROOT / "outputs" / "fixed-policy"
SEEDS = [11, 22, 33]
GAMES = 10_000
CHECKPOINTS = [100, 1_000, 10_000]
ALPHA, GAMMA = 0.1, 1.0
TOLERANCE, MAX_SWEEPS = 0.000001, 10_000
MAX_ACTIONS = 100                      # safety limit on player actions per game
SUMS, DEALER = range(4, 22), range(1, 11)


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def obs_to_state(obs):
    return (int(obs[0]), int(obs[1]), int(obs[2]))       # (player sum, dealer showing, usable ace)


def policy(state):
    return fixed_policy_action(state[0])


def deal_games(seed):
    """Play GAMES games with the fixed policy. Seed only the first reset; later resets continue the sequence."""
    env = make_env()
    rows, games, cutoffs = [], [], []
    for g in range(1, GAMES + 1):
        obs, _ = env.reset(seed=seed) if g == 1 else env.reset()
        transitions, step, finished = [], 0, False
        while step < MAX_ACTIONS:
            s = obs_to_state(obs)
            a = policy(s)
            nxt, r, terminated, truncated, _ = env.step(a)
            step += 1
            s2 = END if terminated else obs_to_state(nxt)     # learners see END, not Gymnasium's final observation
            rows.append({"seed": seed, "game": g, "step": step, "player_sum": s[0], "dealer_showing": s[1],
                         "usable_ace": s[2], "action": a, "reward": r, "next_player_sum": int(nxt[0]),
                         "next_dealer_showing": int(nxt[1]), "next_usable_ace": int(nxt[2]),
                         "terminated": terminated, "truncated": truncated,
                         "learner_next_state": "END" if s2 == END else f"{s2[0]}-{s2[1]}-{s2[2]}"})
            transitions.append((s, a, float(r), s2))
            if terminated:
                finished = True
                break
            if truncated:
                break
            obs = nxt
        if not finished:
            cutoffs.append(g)                              # not a win/loss/draw and not a complete MC return
        games.append((transitions, finished))
    env.close()
    return rows, games, cutoffs


def fmt(x, digits=3):
    return "—" if x is None else f"{x:+.{digits}f}"


def grid(title, cell):
    lines = [f"**{title}**", "", "| sum \\ dealer | " + " | ".join(str(d) for d in DEALER) + " |",
             "| --- |" + " --- |" * len(DEALER)]
    for p in SUMS:
        lines.append(f"| {p} | " + " | ".join(cell(p, d) for d in DEALER) + " |")
    return lines + [""]


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = ["# Fixed-policy evaluation (hit below 20, stick at 20/21)", "",
               f"Gymnasium {gym.__version__}, Blackjack-v1 natural=False sab=False; alpha {ALPHA}, gamma {GAMMA}; "
               f"model-based: synchronous sweeps until change < {TOLERANCE}, at most {MAX_SWEEPS}.", "",
               "| Seed | Games | Player actions | Cut-offs | Wins | Losses | Draws | Mean reward |",
               "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    coverage = ["", "| Seed | Games | States visited | Unvisited states (no estimate) | Unobserved (state, action) pairs "
                "| Values affected by a missing successor | Model-based sweeps | Converged | Final change |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    all_est = {}

    for seed in SEEDS:
        rows, games, cutoffs = deal_games(seed)
        with open(LOGS / f"fixed_policy_seed{seed}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        results = [t[-1][2] for t, done in games if done]
        summary.append(f"| {seed} | {GAMES} | {len(rows)} | {len(cutoffs)} | {results.count(1.0)} | {results.count(-1.0)} | "
                       f"{results.count(0.0)} | {sum(results) / len(results):+.4f} |")

        mb, mc, td = ModelBased(), MonteCarlo(GAMMA), TD0(ALPHA, GAMMA)
        visits = {}
        est_rows, tables = [], [f"# Seed {seed}: value estimates of the fixed policy", "",
                                "— = no estimate (state never visited). Usable-ace sums below 12 cannot occur.", ""]
        for n, (transitions, done) in enumerate(games, 1):
            for s, a, r, s2 in transitions:                  # same games, same order for all three methods
                mb.observe(s, a, r, s2)
                td.update(s, r, s2)
                visits[s] = visits.get(s, 0) + 1
            if done:
                mc.process_game(transitions)
            if n in CHECKPOINTS:
                ev = mb.evaluate(policy, tolerance=TOLERANCE, max_sweeps=MAX_SWEEPS)
                unobserved = sum(1 for s in mb.states for a in (0, 1) if not mb.observed(s, a))
                possible = [(p, d, u) for u in (0, 1) for p in SUMS for d in DEALER if not (u and p < 12)]
                coverage.append(f"| {seed} | {n} | {len(mb.states)} | {len(possible) - len(mb.states)} of {len(possible)} | "
                                f"{unobserved} (the non-policy action everywhere) | {len(ev['affected_by_missing_successor'])} | "
                                f"{ev['sweeps']} | {'yes' if ev['converged'] else 'NO'} | {ev['final_change']:.1e} |")
                est = {}
                for s in possible:
                    v = visits.get(s, 0)
                    est[s] = {"visits": v, "model_based": ev["values"].get(s),
                              "monte_carlo": mc.value(s), "td0": td.V[s] if v else None}
                    est_rows.append({"seed": seed, "games": n, "player_sum": s[0], "dealer_showing": s[1],
                                     "usable_ace": s[2], "visits": v, "policy_action": "hit" if policy(s) else "stick",
                                     **{k: "" if est[s][k] is None else round(est[s][k], 6)
                                        for k in ("model_based", "monte_carlo", "td0")}})
                all_est[(seed, n)] = est
                tables += [f"## After {n} games", ""]
                for u, name in ((0, "no usable ace"), (1, "usable ace")):
                    tables += grid(f"Visits, {name}", lambda p, d: str(est[(p, d, u)]["visits"]) if (p, d, u) in est else "")
                    for key, label in (("model_based", "Model-based"), ("monte_carlo", "Monte Carlo"), ("td0", "TD(0)")):
                        tables += grid(f"{label} V, {name}",
                                       lambda p, d: fmt(est[(p, d, u)][key], 2) if (p, d, u) in est else "")
        with open(OUT / f"estimates_seed{seed}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(est_rows[0]))
            w.writeheader()
            w.writerows(est_rows)
        (OUT / f"tables_seed{seed}.md").write_text("\n".join(tables), encoding="utf-8")
        print(f"seed {seed}: {len(rows)} actions, {len(cutoffs)} cut-offs")

    # frequently and rarely visited states (chosen from seed 11 after 10,000 games), compared everywhere
    final = all_est[(11, 10_000)]
    visited = sorted((s for s in final if final[s]["visits"]), key=lambda s: final[s]["visits"])
    chosen = [("frequent", s) for s in visited[-3:][::-1]] + [("rare", s) for s in visited[:3]] + \
             [("paper state A", (18, 6, 0)), ("paper state C", (17, 6, 1))]
    compare = ["", "## Chosen states: estimates by method, seed and number of games", "",
               "| Kind | State (sum, dealer, ace) | Seed | Games | Visits | Model-based | Monte Carlo | TD(0) |",
               "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for kind, s in chosen:
        for seed in SEEDS:
            for n in CHECKPOINTS:
                e = all_est[(seed, n)][s]
                compare.append(f"| {kind} | {s} | {seed} | {n} | {e['visits']} | {fmt(e['model_based'])} | "
                               f"{fmt(e['monte_carlo'])} | {fmt(e['td0'])} |")
    (OUT / "summary.md").write_text("\n".join(summary + coverage + compare) + "\n", encoding="utf-8")
    print("\n".join(summary + coverage + compare))


if __name__ == "__main__":
    main()
