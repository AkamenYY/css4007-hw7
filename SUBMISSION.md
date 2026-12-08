# HW7 submission — Blackjack

## AI-use declaration

I used **Claude (Anthropic)** as an assistant. It helped me check my paper calculations, typed the complete
versions of Parts A and B below, and wrote the learning programs, the experiment scripts and this report.
I wrote the paper pages myself (`paper/`), ran the work with Claude and checked that I can explain every method.
Every number in Parts C and D comes from the saved outputs in `outputs/`.

## Setup and reproduction

- Python **3.13.18**; `gymnasium==1.4.0`, `numpy==2.5.5`, `matplotlib==3.11.2` (`requirements.txt`).
- Environment: `gym.make("Blackjack-v1", natural=False, sab=False)`. No GPU, no API key.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python paper_replay.py               # Part C: replay of the supplied histories  -> outputs/paper-replay/
python fixed_policy_eval.py          # Part D: fixed-policy evaluation, 3 x 10,000 games  -> outputs/logs/, outputs/fixed-policy/
python q_learning_runs.py            # Part D: Q-learning 3 seeds x 2 epsilons + frozen evaluation -> outputs/q-learning/
```

All runs are seeded and give the same files every time (about 25 seconds in total).

| File | Contents |
| --- | --- |
| `learners.py` | the four methods, written by hand: `ModelBased`, `MonteCarlo`, `TD0`, `QLearning` |
| `paper_replay.py` | Part C |
| `fixed_policy_eval.py` | Part D, fixed-policy evaluation |
| `q_learning_runs.py` | Part D, Q-learning training and frozen evaluation |

Order of work in the commit history: starter → **paper photos** (`paper/`) → learners + paper replay →
fixed-policy experiment → Q-learning experiment → this report.

## The game as an MDP

- **State (observation):** (player sum, dealer's showing card, usable ace yes/no). The dealer's hidden card and the
  remaining cards are not observed.
- **Actions:** 0 = stick, 1 = hit.
- **Rewards:** +1 win, −1 loss, 0 draw; a hit that does not bust gives 0.
- **Termination:** the game ends when the player sticks (the dealer draws to at least 17 and the result is decided)
  or busts after a hit. For the learners the step after the end is the marker `END` with continuation value 0.
- γ = 1.0 (only the final result matters), α = 0.1 for TD and Q-learning, all tables start at 0.
- Fixed policy to evaluate: hit below 20, stick at 20 or 21 (a baseline, not optimal play).
- **Why the usable-ace flag must be in the state:** with the same sum the future is different. With a usable ace (counted
  as 11) the next hit cannot bust, because the ace can become 1; without it the same hit can bust. The values and the
  best action differ, so without the flag the state would not be Markov. The learned policies confirm this (Part D).

## Part A — Count states and actions

Original handwritten pages: [`paper/page1_partA_blackjack.jpg`](paper/page1_partA_blackjack.jpg),
[`paper/page2_partA_durak_tictactoe.jpg`](paper/page2_partA_durak_tictactoe.jpg),
[`paper/page3_partA_nim_partB_model.jpg`](paper/page3_partA_nim_partB_model.jpg).
The pages contain the main counts; the full answers are typed below (see "What the photos contain" at the end of Part B).

### 1. Blackjack

- Observations: sums 12–21 (10) × dealer 1–10 (10) × usable ace (2) = **10 · 10 · 2 = 200** — exact for this
  restricted representation.
- Action labels: **2** (stick, hit). Q-table entries: **200 · 2 = 400**.
- Not included: decision observations below 12 (there hitting can never bust, since one card adds at most 11) and the
  terminal marker. It is also only **part** of the environment's state: the hidden dealer card and the order of future
  cards are missing (Gymnasium itself encodes 32 · 11 · 2 observation values).
- Same observation (18, 6, no usable ace), different situations: (a) player 10 + 8, dealer hides K; (b) player 7 + 5 + 6,
  dealer hides 2. The observation is equal, the hidden card and the likely result are not.
- The learner must not receive the hidden card because a real player cannot see it: a policy that depends on it could
  not be played, and the estimates would describe a different (cheating) game.

### 2. Durak (two players, 36 cards, no transfers)

- Unordered six-card hands: **C(36, 6) = 36! / (6! · 30!) = 1,947,792**. Order is ignored because the same six cards in
  another order are the same hand. A hand alone is not a game state: the opponent's hand, the trump, the stock order,
  the table, the discard pile, the phase and whose turn it is are missing.
- Candidate opponent hands: 36 − 6 (mine) − 1 (exposed trump, it stays in the stock) = 29 unknown cards →
  **C(29, 6) = 475,020**. This is still not the number of hidden states: the 24-card stock (trump at the bottom and 23
  unknown cards) has an order, which decides future draws (23! orders for each candidate hand).
- Opening on an empty table with six distinct cards: **6** legal actions (one per card; ending or picking up is not
  possible yet). This counts only part of the decision.
- Defense against **10♣**, hearts trump, hand 6♣ 9♣ A♣ 7♥ Q♥ 8♠: A♣ (higher club) ✔, 7♥ and Q♥ (trumps) ✔,
  6♣ and 9♣ (lower) ✘, 8♠ (other suit, not trump) ✘, pick up ✔ → **4 legal actions** (A♣, 7♥, Q♥, pick up).
- A full simulator state stores both hands, the trump card and suit, the stock in order, the discard pile, the
  attack/defense pairs on the table, the phase, the attacker/defender and whose turn it is. A player observes their own
  hand, the table, the trump card, the stock size, discarded cards and the opponent's hand size. Yes — the same visible
  table can hide different opponent hands and different futures.

### 3. Tic-tac-toe

- Board encodings: **3⁹ = 19,683**. This is an **upper bound**, not the number of legal reachable positions:
  (1) X moves first and players alternate, so #X = #O or #X = #O + 1 (a board full of X is impossible);
  (2) play stops at the first win, so boards with two winners or moves after a win cannot occur.
- Action labels: **9** (one per square). In the position `X O X / . O . / . . .`: X = 2, O = 2 → **X to move**;
  legal placements (2,1), (2,3), (3,1), (3,2), (3,3) → **5** legal actions.
- The board determines the turn (#X = #O → X moves, #X = #O + 1 → O moves), so multiplying every encoding by two
  would count impossible board–turn pairs; it is not a count of legal states.

### 4. Nim (labeled piles, start 2, 3, 4)

- Pile configurations within the limits: (0–2) × (0–3) × (0–4) = **3 · 4 · 5 = 60**; with the player to move:
  **60 · 2 = 120 encodings**. This is an encoding count, not a reachable count: e.g. (2,3,4) with the second player to
  move never occurs, because the first player starts and stones only decrease.
- Actions as (pile, number removed): at (2,3,4) (1,1) (1,2) (2,1) (2,2) (2,3) (3,1) (3,2) (3,3) (3,4) → **9**;
  at (0,1,2) (2,1) (3,1) (3,2) → **3**; at the terminal (0,0,0) → **0**.
- "Choose a pile" is incomplete: the number removed must also be given (from pile 3 there are four different moves).
  With unlabeled piles, configurations that are permutations of each other, e.g. (1,2,0) and (2,1,0), become one state,
  so there are fewer states, and moves from equal piles merge into one action.

### Comparison

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in the example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (sum 12–21, dealer 1–10, usable ace) | 10 · 10 · 2 = 200 | exact for this representation; part of the full state | stick / hit (2 labels) | 2 | dealer's hidden card, card order |
| Durak | own hand; candidate opponent hands | C(36,6) = 1,947,792; C(29,6) = 475,020 | count of only part of the state | one card / pick up / end attack | 6 (opening), 4 (defense) | opponent's hand, stock order |
| Tic-tac-toe | 9 squares | 3⁹ = 19,683 | upper bound (encodings) | square (9 labels) | 5 | none |
| Nim | 3 labeled piles + player to move | 3 · 4 · 5 · 2 = 120 | encoding count | (pile, number) (9 labels at start) | 9 / 3 / 0 | none |

**Durak** would need by far the largest Q-table (combinatorial hands plus hidden information). The number of action
labels is not the number legal now: tic-tac-toe has 9 labels but only 5 legal placements in the example; Nim has 9
labels at the start but 3 at (0,1,2).

## Part B — Paper calculations

Original pages: [`paper/page3_partA_nim_partB_model.jpg`](paper/page3_partA_nim_partB_model.jpg),
[`paper/page4_partB_model_mc_td_q.jpg`](paper/page4_partB_model_mc_td_q.jpg),
[`paper/page5_partB_q_learning.jpg`](paper/page5_partB_q_learning.jpg) — committed before any learner code and left
unchanged. Complete typed calculation:

A = (18,6,no) hit · B = (20,6,no) stick · C = (17,6,yes) hit · D = (17,6,no) hit · E = (21,6,no) stick; γ = 1, α = 0.1.

### 1. Model-based learning

T̂(s,a,s') = N(s,a,s') / N(s,a); R̂(s,a,s') = mean observed reward.

| (s, a) | N(s,a) | s' | N | T̂ | R̂ |
| --- | --- | --- | --- | --- | --- |
| (A, hit) | 3 | B | 2 | 2/3 | 0 |
| | | END | 1 | 1/3 | −1 |
| (B, stick) | 2 | END | 2 | 1 | (+1 − 1)/2 = 0 |
| (C, hit) | 1 | D | 1 | 1 | 0 |
| (D, hit) | 1 | E | 1 | 1 | 0 |
| (E, stick) | 1 | END | 1 | 1 | 0 |

Unobserved: (A,stick), (B,hit), (C,stick), (D,stick), (E,hit).
Synchronous evaluation, no max: V_{k+1}(s) = Σ T̂(s,π(s),s') [R̂ + V_k(s')].

- V1(A) = 2/3·(0 + 0) + 1/3·(−1 + 0) = −1/3; V1(B) = 0; V1(C) = 0 + V0(D) = 0; V1(D) = 0 + V0(E) = 0; V1(E) = 0.
- V2(A) = 2/3·(0 + V1(B)) + 1/3·(−1) = −1/3; V2(B) = 0; V2(C) = V1(D) = 0; V2(D) = V1(E) = 0; V2(E) = 0.

| | A | B | C | D | E |
| --- | --- | --- | --- | --- | --- |
| V1 | −1/3 | 0 | 0 | 0 | 0 |
| V2 | −1/3 | 0 | 0 | 0 | 0 |

Sample probabilities need not match the real game: four constructed games are not a representative sample
(e.g. busting from 18 in 1 of 3 tries is just what happened here).

### 2. Direct evaluation (every-visit Monte Carlo)

Returns: game 1 A = 0 + 1 = 1, B = 1; game 2 A = −1; game 3 C = D = E = 0; game 4 A = 0 − 1 = −1, B = −1.

| State | Returns | n | V |
| --- | --- | --- | --- |
| A | 1, −1, −1 | 3 | −1/3 |
| B | 1, −1 | 2 | 0 |
| C | 0 | 1 | 0 |
| D | 0 | 1 | 0 |
| E | 0 | 1 | 0 |

### 3. TD(0): target = r + V(s') (0 at END); V ← V + 0.1 (target − V)

| Pass | Game | s → s' | old | r | V(s') | target | new |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | A → B | 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | B → END | 0 | +1 | 0 | 1 | 0.1 |
| 1 | 2 | A → END | 0 | −1 | 0 | −1 | −0.1 |
| 1 | 3 | C → D | 0 | 0 | 0 | 0 | 0 |
| 1 | 3 | D → E | 0 | 0 | 0 | 0 | 0 |
| 1 | 3 | E → END | 0 | 0 | 0 | 0 | 0 |
| 1 | 4 | A → B | −0.1 | 0 | 0.1 | 0.1 | −0.1 + 0.1·0.2 = −0.08 |
| 1 | 4 | B → END | 0.1 | −1 | 0 | −1 | 0.1 + 0.1·(−1.1) = −0.01 |
| 2 | 1 | A → B | −0.08 | 0 | −0.01 | −0.01 | −0.073 |
| 2 | 1 | B → END | −0.01 | +1 | 0 | 1 | 0.091 |
| 2 | 2 | A → END | −0.073 | −1 | 0 | −1 | −0.1657 |
| 2 | 3 | C → D | 0 | 0 | 0 | 0 | 0 |
| 2 | 3 | D → E | 0 | 0 | 0 | 0 | 0 |
| 2 | 3 | E → END | 0 | 0 | 0 | 0 | 0 |
| 2 | 4 | A → B | −0.1657 | 0 | 0.091 | 0.091 | −0.14003 |
| 2 | 4 | B → END | 0.091 | −1 | 0 | −1 | −0.0181 |

After pass 1: A −0.08, B −0.01, C = D = E = 0. After pass 2: **A −0.14003, B −0.0181**, C = D = E = 0.

### 4. Q-learning: target = r + max_a' Q(s',a') over hit and stick (0 at END); fresh zero table

| Pass | Game | Q(s,a) | old | r | max Q(s',·) | target | new |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | Q(A,hit) | 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | Q(B,stick) | 0 | +1 | 0 | 1 | 0.1 |
| 1 | 2 | Q(A,hit) | 0 | −1 | 0 | −1 | −0.1 |
| 1 | 3 | Q(C,hit) | 0 | 0 | 0 | 0 | 0 |
| 1 | 3 | Q(D,hit) | 0 | 0 | 0 | 0 | 0 |
| 1 | 3 | Q(E,stick) | 0 | 0 | 0 | 0 | 0 |
| 1 | 4 | Q(A,hit) | −0.1 | 0 | max(0.1, 0) = 0.1 | 0.1 | −0.08 |
| 1 | 4 | Q(B,stick) | 0.1 | −1 | 0 | −1 | −0.01 |
| 2 | 1 | Q(A,hit) | −0.08 | 0 | max(−0.01, 0) = 0 | 0 | −0.072 |
| 2 | 1 | Q(B,stick) | −0.01 | +1 | 0 | 1 | 0.091 |
| 2 | 2 | Q(A,hit) | −0.072 | −1 | 0 | −1 | −0.1648 |
| 2 | 3 | Q(C,hit) | 0 | 0 | 0 | 0 | 0 |
| 2 | 3 | Q(D,hit) | 0 | 0 | 0 | 0 | 0 |
| 2 | 3 | Q(E,stick) | 0 | 0 | 0 | 0 | 0 |
| 2 | 4 | Q(A,hit) | −0.1648 | 0 | max(0.091, 0) = 0.091 | 0.091 | −0.13922 |
| 2 | 4 | Q(B,stick) | 0.091 | −1 | 0 | −1 | −0.0181 |

| State | Q(hit) | Q(stick) | Greedy |
| --- | --- | --- | --- |
| A | −0.13922 | 0 (never tried) | stick |
| B | 0 (never tried) | −0.0181 | hit |
| C | 0 | 0 (never tried) | tie |
| D | 0 | 0 (never tried) | tie |
| E | 0 (never tried) | 0 | tie |

An untried action's zero is only the initial value, not evidence: at A "stick" looks greedy only because "hit" had bad
results and "stick" was never tried; at B "hit" looks greedy for the same reason. Finding out needs exploration.

### Why the four tables differ

Model-based and Monte Carlo agree here (A = −1/3, others 0): both use all four complete games and average them.
TD and Q-learning move only 10 % toward each target, so after two passes they are still far from −1/3.
Q-learning evaluates actions and takes a max over both actions at the successor, so in pass 2, game 1 it used
max(Q(B,stick) = −0.01, Q(B,hit) = 0) = 0 where TD used V(B) = −0.01, giving −0.13922 instead of −0.14003.
The data are tiny and each method processes them a different number of times (2 sweeps, 1 pass, 2 passes, 2 passes).
Replaying fixed games checks the update rules only; it does not test action selection or exploration.

### What the photos contain, and corrections

The photos are left exactly as written; nothing was changed after committing them.

| On the photos | Status |
| --- | --- |
| Blackjack MDP description, 10 · 10 · 2 = 200, 200 · 2 = 400, two hands with observation (18, 6, no) | ✔ |
| Durak C(36,6) = 1,947,792; 36 − 6 − 1 = 29; C(29,6) = 475,020; what a state contains | ✔ (opening actions, the concrete defense and the stock-order argument are only typed above) |
| Tic-tac-toe 3⁹ = 19,683; X = 2, O = 2, 5 empty squares; board determines the turn; cannot multiply by 2 | ✔ (the two reasons and the listed placements are typed above) |
| Nim 3·4·5 = 60, 60·2 = 120; (2,3,4) → 9, (0,1,2) → 3, (0,0,0) → 0; Durak needs the largest Q-table | ✔ (written as "stones" next to the counts; they are the action counts) |
| Model-based: T = N(s,a,s')/N(s,a), A: 2/3 to B with R = 0, 1/3 with −1; V1(A) = V2(A) = −0.333; V1 of B–E = 0 | ✔ (B, C, D, E model entries and V2 of B–E typed above) |
| Monte Carlo: A 1, −1, −1 → −1/3; B 1, −1 → 0; C, D, E 0 | ✔ |
| "A = −0.1400, B = −0.181" written under the Monte Carlo heading | **correction:** these are the TD(0) results after two passes, not Monte Carlo; B is a copying slip, correct value **−0.0181** (A = −0.14003 rounded) |
| TD(0) rule V + 0.1(r + V(s') − V) | ✔ (the full update table is typed above) |
| Q-learning idea and one update: Q(A,hit) = −0.1 + 0.1(0 + 0.1 + 0.1) = −0.08 | ✔ (all other updates typed above) |

## Part C — Reproduce the calculations

`python paper_replay.py` loads `data/paper-games.csv` and `data/states.csv` unchanged and prints every count,
probability, mean reward, both sweeps, every return, every TD and Q update and the final tables:
[`outputs/paper-replay/replay.txt`](outputs/paper-replay/replay.txt). Full table with all 43 numbers:
[`outputs/paper-replay/comparison.md`](outputs/paper-replay/comparison.md) (also `.csv`). The program keeps full
precision; the script stops with an error if any number differs from the paper by more than 1e-9.

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-based | T(A,hit,B) / T(A,hit,END) | counts | 2/3 / 1/3 | 0.6666666667 / 0.3333333333 | 0 | |
| Model-based | R(B,stick,END) | counts | (+1 − 1)/2 = 0 | 0 | 0 | both stick outcomes averaged |
| Model-based | V(A) | sweep 1 and 2 | −1/3 (photo −0.333) | −0.3333333333 | 0 | photo rounds −1/3 |
| Model-based | V(B), V(C), V(D), V(E) | sweep 1 and 2 | 0 | 0 | 0 | |
| Monte Carlo | V(A), n = 3 | 1 pass | −1/3 | −0.3333333333 | 0 | |
| Monte Carlo | V(B), n = 2 | 1 pass | 0 | 0 | 0 | |
| TD(0) | V(A) / V(B) | after pass 1 | −0.08 / −0.01 | −0.08 / −0.01 | < 1e-17 | float rounding only |
| TD(0) | V(A) | after pass 2 | −0.14003 (photo −0.1400) | −0.1400300000 | < 1e-16 | |
| TD(0) | V(B) | after pass 2 | −0.0181 (photo −0.181) | −0.0181000000 | < 1e-17 | photo: a zero was dropped when copying |
| Q-learning | Q(A,hit) | pass 1, game 4 | −0.08 (photo) | −0.08 | 0 | |
| Q-learning | Q(A,hit) / Q(B,stick) | after pass 2 | −0.13922 / −0.0181 | −0.13922 / −0.0181 | < 1e-17 | |
| Q-learning | other eight Q-values | after pass 2 | 0 | 0 | 0 | never-tried actions stay 0 |

The only discrepancies are on the photos (rounding of −1/3, the slip −0.181, the TD values under the wrong heading);
the program agrees with the corrected paper calculation everywhere.

## Part D — Simulated games

### Fixed-policy value estimates

Logs (one row per player action: seed, game, step, observation, action, reward, next observation, terminated,
truncated, and the learner's next state with `END` for terminal steps): `outputs/logs/fixed_policy_seed{11,22,33}.csv`.
Estimates after 100, 1,000 and 10,000 games: `outputs/fixed-policy/estimates_seed*.csv`; tables by player sum ×
dealer card, **separately for usable ace and no usable ace**, with visit counts and "—" for missing estimates:
`outputs/fixed-policy/tables_seed*.md`; overview: [`outputs/fixed-policy/summary.md`](outputs/fixed-policy/summary.md).

| Seed | Games | Player actions | Cut-offs | Wins | Losses | Draws | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 10,000 | 17,958 | 0 | 2,991 | 6,415 | 594 | −0.3424 |
| 22 | 10,000 | 18,036 | 0 | 2,940 | 6,447 | 613 | −0.3507 |
| 33 | 10,000 | 17,912 | 0 | 2,904 | 6,489 | 607 | −0.3585 |

Coverage (280 possible decision observations: sums 4–21 × dealer 1–10 without usable ace, sums 12–21 with it):

| Games | States visited (seeds 11 / 22 / 33) | Model-based sweeps to change < 1e-6 |
| --- | --- | --- |
| 100 | 96 / 116 / 118 | 6 / 6 / 5 |
| 1,000 | 243 / 245 / 247 | 12 / 10 / 11 |
| 10,000 | 280 / 280 / 280 | 11 / 11 / 11 |

**Missing and unobserved.** A state never visited has no estimate in any method; it is shown as "—", never as 0
(TD's initial zero is not reported as an estimate). With the fixed policy only the policy action is ever tried, so the
other action is unobserved in every visited state (e.g. 280 unobserved pairs after 10,000 games): the learned model can
evaluate this policy but says nothing about the other action. No value was affected by missing successor information:
every observed successor was itself visited with its policy action (no game was cut off), so the model-based sweeps
always found a model for the next state. All model-based evaluations converged (at most 12 sweeps, far below 10,000);
the episodes cannot loop because the sum only grows or the usable ace is used up.

**Chosen states** (full table in `outputs/fixed-policy/summary.md`):

| State (sum, dealer, ace) | Seed | Games | Visits | Model-based | Monte Carlo | TD(0) |
| --- | --- | --- | --- | --- | --- | --- |
| frequent (20, 10, no) | 11 | 100 / 1,000 / 10,000 | 6 / 60 / 606 | +0.333 / +0.467 / +0.416 | +0.333 / +0.467 / +0.416 | +0.173 / +0.511 / +0.439 |
| frequent (20, 10, no) | 22 | 10,000 | 633 | +0.417 | +0.417 | +0.094 |
| frequent (19, 10, no) | 11 | 100 / 1,000 / 10,000 | 7 / 61 / 447 | −0.295 / −0.665 / −0.729 | −0.286 / −0.689 / −0.736 | −0.279 / −0.775 / −0.723 |
| paper state A (18, 6, no) | 11 / 22 / 33 | 10,000 | 116 / 97 / 108 | −0.758 / −0.614 / −0.696 | −0.759 / −0.557 / −0.694 | −0.835 / −0.517 / −0.761 |
| rare (4, 6, no) | 11 | 1,000 / 10,000 | 1 / 1 | −0.620 / −0.693 | −1.000 / −1.000 | +0.000 / +0.000 |
| rare (12, 4, yes) | 11 / 22 / 33 | 10,000 | 1 / 2 / 4 | −0.666 / −0.616 / −0.574 | −1.000 / −0.500 / +0.000 | −0.074 / −0.044 / −0.104 |
| paper state C (17, 6, yes) | 11 / 22 / 33 | 10,000 | 17 / 6 / 12 | −0.347 / −0.544 / −0.349 | −0.294 / −0.500 / −0.167 | −0.351 / −0.251 / −0.127 |

How the estimates behave:
- **Frequent states:** model-based and Monte Carlo are almost equal and settle as games accumulate (e.g. (20,10,no):
  +0.333 → +0.467 → +0.416, and +0.417 / +0.455 for the other seeds). Both average all data.
- **TD(0)** with a constant α = 0.1 keeps following the most recent ~10 visits and bootstraps from noisy successor
  values, so even after 600 visits it can be off (seed 22: +0.094 vs. +0.417).
- **Rare states:** Monte Carlo is the average of one or two ±1 results (−1.000 from a single visit). The model-based
  value is calmer because it combines the few observed transitions with successor values learned from many other games
  (−0.693). TD has barely moved from its starting point (one update of 10 %).
- More games help all three methods; the differences between seeds shrink at frequent states and stay large at rare ones.
  No exact reference value was supplied, so these are comparisons, not error measurements.

### Q-learning and baseline evaluation

Training: 50,000 games per seed, α 0.1, γ 1.0, ε 0.2 or 0; exploration picks hit/stick uniformly; greedy ties are broken
by `random.Random(training seed)`. Evaluation: frozen greedy table, no exploration, no updates, 10,000 new games;
the environment is restarted with the evaluation seed for each policy (ties would be broken by
`random.Random(evaluation seed)`; none occurred).
Source: [`outputs/q-learning/evaluation.md`](outputs/q-learning/evaluation.md).

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | baseline (hit below 20) | 1011 | 2,962 | 6,462 | 576 | 0 | −0.3500 |
| 11 | Q-learning, ε = 0.2 | 1011 | 4,260 | 4,819 | 921 | 0 | **−0.0559** |
| 11 | Q-learning, ε = 0 | 1011 | 4,102 | 4,857 | 1,041 | 0 | −0.0755 |
| 22 | baseline (hit below 20) | 1022 | 2,935 | 6,481 | 584 | 0 | −0.3546 |
| 22 | Q-learning, ε = 0.2 | 1022 | 4,209 | 4,881 | 910 | 0 | **−0.0672** |
| 22 | Q-learning, ε = 0 | 1022 | 4,120 | 4,948 | 932 | 0 | −0.0828 |
| 33 | baseline (hit below 20) | 1033 | 2,950 | 6,496 | 554 | 0 | −0.3546 |
| 33 | Q-learning, ε = 0.2 | 1033 | 4,211 | 4,945 | 844 | 0 | −0.0734 |
| 33 | Q-learning, ε = 0 | 1033 | 4,232 | 4,846 | 922 | 0 | **−0.0614** |

No cut-offs occurred anywhere (all training, fixed-policy and evaluation games ended by sticking or busting within the
100-action limit), so no game was excluded.

### Plots and learned policies

- Training curves (mean reward per block of 1,000 games, solid) with the frozen evaluation results (dashed) and the
  baseline (dotted): [`outputs/q-learning/training_curves.png`](outputs/q-learning/training_curves.png);
  block values in `outputs/q-learning/training_blocks.csv`.
- For each run `outputs/q-learning/seed{seed}_eps{eps}/`: `q_table.csv` (Q-values and visit counts for every
  state-action pair) and `policy.md` (greedy hit/stick table, visit counts and Q-values, **separately for usable ace and
  no usable ace**).

![training curves](outputs/q-learning/training_curves.png)

### Explain your results

- **Prediction vs. control.** Model-based learning learns a **model** (T̂, R̂) and then evaluates the supplied policy;
  Monte Carlo and TD(0) learn **state values** of the supplied policy directly. These three are *prediction*: they
  estimate how good "hit below 20" is (about −0.35 per game) but never choose actions. Q-learning learns **action
  values** and its greedy table *chooses* actions — *control*.
- **Terminal transitions.** At `END` the continuation is 0, so the target is just the final reward (+1, −1 or 0) —
  for TD, for Q-learning (no max over a terminal state) and in the model's sweeps. Gymnasium still returns an
  observation after the game ends; it is replaced by `END` so that no value is bootstrapped from it.
- **Usable aces.** They change the decision. In sums 17–18 the learned greedy policy hits in **16–19 of 20** states with a
  usable ace but in only **0–2 of 20** without one (all six runs): with a usable ace a hit cannot bust, so taking another
  card is cheap. The fixed policy ignores this flag.
- **Exploration and coverage.** With ε = 0.2 every state-action pair was tried at least once; with ε = 0, 17–19 pairs were
  never tried (see `evaluation.csv`). ε = 0 still learned well because the table starts at 0 and most tried actions
  quickly become negative, so an untried action (still 0) looks best and gets tried — the zero start acts as
  optimistic exploration, plus random tie-breaking. Its training curve is higher only because it never takes deliberately
  random actions; the frozen tables are what count. Rarely visited states (e.g. sums 4–7, usable-ace 12–13) have few
  visits and their greedy action is still noisy (some "stick on 5"-type entries), so the tables are not a clean basic
  strategy.
- **Variation across seeds.** The baseline gives −0.350 to −0.355 on the evaluation seeds. Q-learning gives −0.056 to
  −0.083. Neither ε was better on every seed: ε = 0.2 was better for seeds 11 and 22, ε = 0 for seed 33.
- **Did Q-learning improve on the baseline?** **Yes, for all six trained tables and all three evaluation seeds**: about
  +0.27 to +0.30 more reward per game, mostly by losing far less (≈ 4,800–4,950 losses instead of ≈ 6,500). The baseline
  hits on every sum up to 19, so it busts often; the learned policies stick much earlier against weak dealer cards.
  The tables are still not optimal: 50,000 games leave rare states under-explored, and finite training does not
  guarantee improvement in general — here it happened on every seed we ran.
