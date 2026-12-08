"""Part D (2): learn actions with Q-learning, then compare frozen greedy policies with the baseline.

    python q_learning_runs.py

Training: seeds 11, 22, 33; 50,000 games each; alpha 0.1, gamma 1.0; epsilon 0.2 and epsilon 0.
Exploration picks hit/stick uniformly; greedy ties are broken randomly with a seeded action generator.
Evaluation: frozen tables (greedy, no exploration, no updates) and the fixed baseline, 10,000 new games each,
evaluation seed 1000 + training seed (1011, 1022, 1033); the environment restarts with that seed for each policy.

Output: outputs/q-learning/seed{seed}_eps{eps}/q_table.csv     Q-values and visit counts per (state, action)
        outputs/q-learning/seed{seed}_eps{eps}/policy.md       greedy hit/stick tables + visit tables by usable ace
        outputs/q-learning/training_blocks.csv                 mean training reward per 1,000 games
        outputs/q-learning/evaluation.csv / evaluation.md      wins, losses, draws, cut-offs, mean reward
        outputs/q-learning/training_curves.png
"""
import csv
import random
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from learners import ACTIONS, END, HIT, STICK, QLearning, fixed_policy_action

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "q-learning"
SEEDS = [11, 22, 33]
EPSILONS = [0.2, 0.0]
TRAIN_GAMES, EVAL_GAMES, BLOCK = 50_000, 10_000, 1_000
ALPHA, GAMMA = 0.1, 1.0
MAX_ACTIONS = 100
SUMS, DEALER = range(4, 22), range(1, 11)


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def obs_to_state(obs):
    return (int(obs[0]), int(obs[1]), int(obs[2]))


def play(env, first_seed, n_games, choose, learner=None):
    """Play n_games; seed only the first reset. If a learner is given, update it after every transition."""
    rewards, cutoffs = [], 0
    for g in range(1, n_games + 1):
        obs, _ = env.reset(seed=first_seed) if g == 1 else env.reset()
        total, finished = 0.0, False
        for _ in range(MAX_ACTIONS):
            s = obs_to_state(obs)
            a = choose(s)
            nxt, r, terminated, truncated, _ = env.step(a)
            s2 = END if terminated else obs_to_state(nxt)     # terminal: continuation value 0
            if learner is not None:
                learner.update(s, a, float(r), s2)
            total += r
            if terminated:
                finished = True
                break
            if truncated:
                break
            obs = nxt
        if finished:
            rewards.append(total)
        else:
            cutoffs += 1                       # not a win, loss or draw
    return rewards, cutoffs


def train(seed, epsilon):
    env, rng, ql = make_env(), random.Random(seed), QLearning(ALPHA, GAMMA)
    rewards, cutoffs = play(env, seed, TRAIN_GAMES, lambda s: ql.choose(s, rng, epsilon), learner=ql)
    env.close()
    return ql, rewards, cutoffs


def evaluate(choose_factory, eval_seed):
    env = make_env()
    choose, ties = choose_factory()
    rewards, cutoffs = play(env, eval_seed, EVAL_GAMES, choose)
    env.close()
    return {"wins": rewards.count(1.0), "losses": rewards.count(-1.0), "draws": rewards.count(0.0),
            "cutoffs": cutoffs, "mean": sum(rewards) / len(rewards), "ties": ties[0]}


def frozen_greedy(ql, eval_seed):
    """Greedy actions from a frozen table, no exploration, no updates; ties broken by a seeded generator."""
    def factory():
        rng, ties = random.Random(eval_seed), [0]

        def choose(s):
            best = ql.greedy_actions(s)
            if len(best) > 1:
                ties[0] += 1
            return rng.choice(best)
        return choose, ties
    return factory


def baseline():
    def factory():
        return (lambda s: fixed_policy_action(s[0])), [0]
    return factory


def policy_tables(ql):
    lines = ["H = hit, S = stick, = = tie (equal Q, includes never-tried pairs), . = state never seen", ""]
    for u, name in ((0, "no usable ace"), (1, "usable ace")):
        for title, cell in (
            (f"Greedy action, {name}", lambda p, d: "." if not any(ql.visits[((p, d, u), a)] for a in ACTIONS)
             else ("=" if len(ql.greedy_actions((p, d, u))) == 2 else ("H" if ql.greedy_actions((p, d, u))[0] == HIT else "S"))),
            (f"Visits N(s, hit) / N(s, stick), {name}", lambda p, d: f"{ql.visits[((p, d, u), HIT)]}/{ql.visits[((p, d, u), STICK)]}"),
            (f"Q(s, hit) / Q(s, stick), {name}", lambda p, d: f"{ql.Q[((p, d, u), HIT)]:+.2f}/{ql.Q[((p, d, u), STICK)]:+.2f}"),
        ):
            lines += [f"**{title}**", "", "| sum \\ dealer | " + " | ".join(map(str, DEALER)) + " |",
                      "| --- |" + " --- |" * len(DEALER)]
            for p in SUMS:
                if u and p < 12:
                    continue                    # a usable ace means a sum of at least 12
                lines.append(f"| {p} | " + " | ".join(cell(p, d) for d in DEALER) + " |")
            lines.append("")
    return lines


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    blocks, evaluation, curves = [], [], {}
    for seed in SEEDS:
        eval_seed = 1000 + seed
        evaluation.append({"training_seed": seed, "policy": "baseline (hit below 20)", "evaluation_seed": eval_seed,
                           **evaluate(baseline(), eval_seed)})
        for eps in EPSILONS:
            ql, rewards, cutoffs = train(seed, eps)
            folder = OUT / f"seed{seed}_eps{eps}"
            folder.mkdir(exist_ok=True)
            with open(folder / "q_table.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["player_sum", "dealer_showing", "usable_ace", "q_stick", "q_hit", "n_stick", "n_hit", "greedy"])
                for s in sorted({s for s, _ in ql.Q}):
                    g = ql.greedy_actions(s)
                    w.writerow([*s, round(ql.Q[(s, STICK)], 6), round(ql.Q[(s, HIT)], 6), ql.visits[(s, STICK)],
                                ql.visits[(s, HIT)], "tie" if len(g) == 2 else ("hit" if g[0] == HIT else "stick")])
            (folder / "policy.md").write_text(
                "\n".join([f"# Q-learning, training seed {seed}, epsilon {eps}, {TRAIN_GAMES} games "
                           f"({cutoffs} cut-offs)", ""] + policy_tables(ql)), encoding="utf-8")
            means = [sum(rewards[i:i + BLOCK]) / len(rewards[i:i + BLOCK]) for i in range(0, len(rewards), BLOCK)]
            curves[(seed, eps)] = means
            blocks += [{"training_seed": seed, "epsilon": eps, "block": b + 1, "games": f"{b * BLOCK + 1}-{(b + 1) * BLOCK}",
                        "mean_training_reward": round(m, 4)} for b, m in enumerate(means)]
            result = evaluate(frozen_greedy(ql, eval_seed), eval_seed)
            evaluation.append({"training_seed": seed, "policy": f"Q-learning, epsilon {eps}", "evaluation_seed": eval_seed,
                               **result, "training_cutoffs": cutoffs,
                               "states_seen": len({s for s, a in ql.visits}),
                               "pairs_never_tried": sum(1 for s in {s for s, _ in ql.visits} for a in ACTIONS
                                                        if ql.visits[(s, a)] == 0)})
            print(f"seed {seed} eps {eps}: training mean {sum(rewards) / len(rewards):+.4f}, "
                  f"evaluation mean {result['mean']:+.4f}")

    with open(OUT / "training_blocks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(blocks[0]))
        w.writeheader()
        w.writerows(blocks)
    keys = ["training_seed", "policy", "evaluation_seed", "wins", "losses", "draws", "cutoffs", "mean", "ties",
            "training_cutoffs", "states_seen", "pairs_never_tried"]
    with open(OUT / "evaluation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: e.get(k, "") for k in keys} for e in evaluation])
    md = ["| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward | "
          "Greedy ties at evaluation | (s, a) pairs never tried |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {e['training_seed']} | {e['policy']} | {e['evaluation_seed']} | {e['wins']} | {e['losses']} | {e['draws']} | "
           f"{e['cutoffs']} | {e['mean']:+.4f} | {e['ties'] if 'Q' in e['policy'] else '—'} | "
           f"{e.get('pairs_never_tried', '—')} |" for e in evaluation]
    (OUT / "evaluation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, seed in zip(axes, SEEDS):
        x = [(b + 1) * BLOCK for b in range(TRAIN_GAMES // BLOCK)]
        for eps, color in ((0.2, "tab:blue"), (0.0, "tab:orange")):
            ax.plot(x, curves[(seed, eps)], color=color, label=f"training, epsilon {eps} (mean per 1,000 games)")
            ev = next(e for e in evaluation if e["training_seed"] == seed and e["policy"] == f"Q-learning, epsilon {eps}")
            ax.axhline(ev["mean"], color=color, linestyle="--", label=f"evaluation, frozen greedy (eps {eps} table)")
        base = next(e for e in evaluation if e["training_seed"] == seed and e["policy"].startswith("baseline"))
        ax.axhline(base["mean"], color="gray", linestyle=":", label="evaluation, baseline hit below 20")
        ax.set_title(f"Training seed {seed} (evaluation seed {1000 + seed})")
        ax.set_xlabel("training games")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean reward")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Q-learning on Blackjack-v1: training blocks (solid) vs. frozen evaluation on 10,000 new games (dashed)")
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=120)


if __name__ == "__main__":
    main()
