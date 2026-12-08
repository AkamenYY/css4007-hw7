"""Part C: replay the four supplied games exactly as on paper and compare with the paper results.

    python paper_replay.py

Input:  data/paper-games.csv, data/states.csv (fixed histories, no new games are dealt)
Output: outputs/paper-replay/replay.txt       every count, sweep, return and update
        outputs/paper-replay/comparison.md    paper vs. program table
        outputs/paper-replay/comparison.csv
"""
import csv
from fractions import Fraction
from pathlib import Path

from learners import ACTION_NAMES, ACTIONS, END, MonteCarlo, ModelBased, QLearning, TD0, fixed_policy_action

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "paper-replay"
ALPHA, GAMMA = 0.1, 1.0

# Paper results. "photo" = what is written on the handwritten pages (paper/*.jpg), None if not written there.
# "typed" = the complete paper calculation typed in SUBMISSION.md (same rules, done by hand).
PAPER = [
    # method, item, step, photo, typed
    ("model-based", "T(A,hit,B)", "counts", 2 / 3, Fraction(2, 3)),
    ("model-based", "T(A,hit,END)", "counts", 1 / 3, Fraction(1, 3)),
    ("model-based", "R(A,hit,B)", "counts", 0, 0),
    ("model-based", "R(A,hit,END)", "counts", -1, -1),
    ("model-based", "T(B,stick,END)", "counts", None, 1),
    ("model-based", "R(B,stick,END)", "counts", None, 0),
    ("model-based", "T(C,hit,D)", "counts", None, 1),
    ("model-based", "T(D,hit,E)", "counts", None, 1),
    ("model-based", "T(E,stick,END)", "counts", None, 1),
    *[("model-based", f"V({s})", "sweep 1", (-0.333 if s == "A" else 0), (Fraction(-1, 3) if s == "A" else 0)) for s in "ABCDE"],
    *[("model-based", f"V({s})", "sweep 2", (-0.333 if s == "A" else None), (Fraction(-1, 3) if s == "A" else 0)) for s in "ABCDE"],
    ("monte carlo", "V(A)", "1 pass, n=3", -1 / 3, Fraction(-1, 3)),
    ("monte carlo", "V(B)", "1 pass, n=2", 0, 0),
    ("monte carlo", "V(C)", "1 pass, n=1", 0, 0),
    ("monte carlo", "V(D)", "1 pass, n=1", 0, 0),
    ("monte carlo", "V(E)", "1 pass, n=1", 0, 0),
    ("TD(0)", "V(A)", "after pass 1", None, -0.08),
    ("TD(0)", "V(B)", "after pass 1", None, -0.01),
    ("TD(0)", "V(A)", "after pass 2", -0.1400, -0.14003),
    ("TD(0)", "V(B)", "after pass 2", -0.181, -0.0181),
    *[("TD(0)", f"V({s})", "after pass 2", 0, 0) for s in "CDE"],
    ("Q-learning", "Q(A,hit)", "pass 1, game 4", -0.08, -0.08),
    ("Q-learning", "Q(B,stick)", "after pass 1", None, -0.01),
    ("Q-learning", "Q(A,hit)", "after pass 2", None, -0.13922),
    ("Q-learning", "Q(B,stick)", "after pass 2", None, -0.0181),
    *[("Q-learning", f"Q({s},{n})", "after pass 2", None, 0)
      for s, n in [("A", "stick"), ("B", "hit"), ("C", "hit"), ("C", "stick"), ("D", "hit"), ("D", "stick"), ("E", "hit"), ("E", "stick")]],
]
NOTES = {
    ("TD(0)", "V(A)", "after pass 2"): "photo: written as -0.1400 under the Monte Carlo heading; it is the TD result, rounded",
    ("TD(0)", "V(B)", "after pass 2"): "photo: -0.181 under the Monte Carlo heading is a copying slip for -0.0181 (a zero dropped)",
    ("model-based", "V(A)", "sweep 1"): "photo writes -0.333 for -1/3",
}


def load():
    labels = {}
    with open(ROOT / "data" / "states.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[row["label"]] = (int(row["player_sum"]), int(row["dealer_showing"]), int(row["usable_ace"]))
    games = {}
    with open(ROOT / "data" / "paper-games.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            nxt = END if row["terminated"] == "true" else row["next_state"]
            games.setdefault(int(row["game"]), []).append((row["state"], int(row["action"]), float(row["reward"]), nxt))
    return labels, [games[g] for g in sorted(games)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels, games = load()
    policy = lambda s: fixed_policy_action(labels[s][0])       # hit below 20, stick at 20/21
    log, program = [], {}

    def say(text=""):
        log.append(text)

    say("# Paper replay: the four supplied games, alpha = 0.1, gamma = 1.0, tables start at 0")
    for lab, (total, dealer, ace) in labels.items():
        say(f"  {lab} = (player sum {total}, dealer shows {dealer}, usable ace {'yes' if ace else 'no'}), "
            f"fixed policy: {ACTION_NAMES[policy(lab)]}")

    # 1. Model-based ---------------------------------------------------------------
    say("\n## 1. Model-based learning")
    mb = ModelBased()
    for game in games:
        for s, a, r, s2 in game:
            mb.observe(s, a, r, s2)
    say("Learned model:  T(s,a,s') = N(s,a,s') / N(s,a);  R(s,a,s') = mean observed reward")
    for s in "ABCDE":
        for a in ACTIONS:
            name = ACTION_NAMES[a]
            if not mb.observed(s, a):
                say(f"  ({s},{name}): unobserved")
                continue
            for p, s2, r in mb.outcomes(s, a):
                n = mb.n_sas[(s, a, s2)]
                say(f"  ({s},{name}) -> {s2}: N = {n}/{mb.n_sa[(s, a)]}, T = {p:.6f}, "
                    f"R = {mb.reward_sum[(s, a, s2)]:+g}/{n} = {r:+.6f}")
                program[("model-based", f"T({s},{name},{s2})", "counts")] = p
                program[("model-based", f"R({s},{name},{s2})", "counts")] = r
    ev = mb.evaluate(policy, sweeps=2)
    say("Two synchronous policy-evaluation sweeps from V0 = 0 (no max over actions):")
    for k, v in enumerate(ev["history"]):
        say(f"  V{k}: " + ", ".join(f"{s} = {v[s]:+.6f}" for s in "ABCDE"))
        if k:
            for s in "ABCDE":
                program[("model-based", f"V({s})", f"sweep {k}")] = v[s]

    # 2. Monte Carlo ---------------------------------------------------------------
    say("\n## 2. Direct evaluation (every-visit Monte Carlo), one pass")
    mc = MonteCarlo(GAMMA)
    for g, game in enumerate(games, 1):
        for s, ret in mc.process_game(game):
            say(f"  game {g}: return from {s} = {ret:+g}")
    for s in "ABCDE":
        say(f"  V({s}) = {mc.return_sum[s]:+g} / {mc.count[s]} = {mc.value(s):+.6f}")
        program[("monte carlo", f"V({s})", f"1 pass, n={mc.count[s]}")] = mc.value(s)

    # 3. TD(0) ----------------------------------------------------------------------
    say("\n## 3. TD(0): V(s) <- V(s) + 0.1 (r + V(s') - V(s)), values kept between games")
    td = TD0(ALPHA, GAMMA)
    for p in (1, 2):
        for g, game in enumerate(games, 1):
            for s, a, r, s2 in game:
                u = td.update(s, r, s2)
                say(f"  pass {p} game {g}: {s} -> {s2}: old {u['old']:+.6f}, r {r:+g}, V(s') {u['successor_value']:+.6f}, "
                    f"target {u['target']:+.6f}, new {u['new']:+.6f}")
        say(f"  after pass {p}: " + ", ".join(f"{s} = {td.V[s]:+.6f}" for s in "ABCDE"))
        for s in "ABCDE":
            program[("TD(0)", f"V({s})", f"after pass {p}")] = td.V[s]

    # 4. Q-learning -----------------------------------------------------------------
    say("\n## 4. Q-learning: Q(s,a) <- Q(s,a) + 0.1 (r + max_a' Q(s',a') - Q(s,a)), fresh zero table")
    ql = QLearning(ALPHA, GAMMA)
    for p in (1, 2):
        for g, game in enumerate(games, 1):
            for s, a, r, s2 in game:
                u = ql.update(s, a, r, s2)
                say(f"  pass {p} game {g}: Q({s},{ACTION_NAMES[a]}): old {u['old']:+.6f}, r {r:+g}, "
                    f"max Q(s',.) {u['max_successor_q']:+.6f}, target {u['target']:+.6f}, new {u['new']:+.6f}")
                if p == 1 and g == 4 and s == "A":
                    program[("Q-learning", "Q(A,hit)", "pass 1, game 4")] = u["new"]
        for s in "AB":
            program[("Q-learning", f"Q({s},{'hit' if s == 'A' else 'stick'})", f"after pass {p}")] = \
                ql.Q[(s, 1 if s == "A" else 0)]
    say("  final Q-table:")
    for s in "ABCDE":
        hit, stick = ql.Q[(s, 1)], ql.Q[(s, 0)]
        greedy = ql.greedy_actions(s)
        tried = {ACTION_NAMES[a]: ql.visits[(s, a)] for a in ACTIONS}
        say(f"    {s}: hit {hit:+.6f}, stick {stick:+.6f}, updates {tried}, greedy: "
            + ("tie" if len(greedy) == 2 else ACTION_NAMES[greedy[0]]))
        program[("Q-learning", f"Q({s},hit)", "after pass 2")] = hit
        program[("Q-learning", f"Q({s},stick)", "after pass 2")] = stick

    # comparison -------------------------------------------------------------------
    rows = []
    for method, item, step, photo, typed in PAPER:
        prog = program[(method, item, step)]
        diff = prog - float(typed)
        rows.append({"method": method, "item": item, "step": step,
                     "paper_photo": "not written" if photo is None else f"{photo:+.4f}",
                     "paper_typed": str(typed), "program": f"{prog:+.10f}", "difference": f"{diff:+.1e}",
                     "photo_difference": "" if photo is None else f"{prog - photo:+.4f}",
                     "note": NOTES.get((method, item, step), "")})
        assert abs(diff) < 1e-9, (method, item, step, prog, typed)   # the program must reproduce the paper
    with open(OUT / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| Method | State / action | Sweep / pass / update | Paper (photo) | Paper (typed) | Program | Difference (program - typed) | Program - photo | Note |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {r['method']} | {r['item']} | {r['step']} | {r['paper_photo']} | {r['paper_typed']} | {r['program']} | "
           f"{r['difference']} | {r['photo_difference']} | {r['note']} |" for r in rows]
    (OUT / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    say(f"\nAll {len(rows)} compared numbers match the typed paper calculation (|difference| < 1e-9).")
    (OUT / "replay.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
