# Follow-up probes: when does history beat a fixed rule?

Three probes on top of the KAIROS experiment (6 seeds each, train 240,
test 160 unless noted; positive "plateau − kairos" favors KAIROS).

## 1. More training data (original environment, 4 seeds)

| train | kairos | plateau | plateau − kairos |
|---|---|---|---|
| 60 | 4.3055 | 3.9980 | −0.3075 |
| 240 | 3.9949 | 3.9980 | +0.0031 |
| 960 | 3.9986 | 3.9980 | −0.0006 |

More data makes KAIROS converge *to* the fixed rule, not past it. On
this problem the rule is already near-optimal for every frequent
context: the learned table and the rule pick the same action almost
everywhere, and they differ only in the rarest contexts (as few as
1–7 training samples), where the history is least reliable.

## 2. Making the low band frequent (near-optimal starts 25% → 60%)

plateau 2.1342, kairos 2.2709 (plateau − kairos = −0.1367). KAIROS
lost *more*. The frequent low context is Plateau-low, where "hold" is
both the learned choice and the rule's choice — frequency alone does
not create an opening. A shrinkage history (local means pulled toward
pooled means) changed nothing on either environment.

## 3. A context variable the rule cannot see (`variant_amp.py`)

Each trial draws a noise amplitude ("calm" ×0.5 / "wild" ×2.0) that
scales the Langevin noise; the label is part of the context, so the
history can condition on it while the plateau rule cannot.

Result: kairos 4.7079, plateau 4.8313 (plateau − kairos = **+0.1234**).
KAIROS wins.

## Condition (as far as these probes show)

Remembered experience beats a fixed rule when **the context contains
a decision-relevant variable that the rule does not use, and each
context cell receives enough samples**. Data volume alone does not do
it; context frequency alone does not do it.

Honest limits: the amplitude label was given to the history directly.
In a real problem it must be *estimated* from the warmup trace — that
estimator is the next piece of work. The variable was also designed
to be decision-relevant; this demonstrates the condition, it does not
discover it in the wild. 6 seeds per probe.

## 4. Estimating the amplitude from the loss trace (`kairos_estimated.py`)

The label is no longer given. An estimator reads only the pre-intervention
loss trace — jitter J = median |L(t) − L(t−2)| over the last 30 warmup
losses, threshold = per-band median jitter of the training set — and the
history conditions on the *estimated* label. Two environments: warmup
temperature 0 (amplitude unobservable; control) and 0.001 (amplitude
leaks into the warmup noise). 12 seeds, train 240, test 160.

| | T = 0 | T = 0.001 |
|---|---|---|
| estimator accuracy | 0.5000 | 0.9318 |
| plateau | 4.91702 | 5.19105 |
| pooled | 4.78990 | 4.70278 |
| blind (history, no amp) | 4.60061 | 4.61730 |
| **estimated (KAIROS + estimate)** | **4.61683** | **4.50515** |
| oracle (true label) | 4.45360 | 4.40450 |
| simple (rule + same estimate) | 4.88043 | 4.60173 |

Checks that matter:

- At T = 0 the estimator is exactly at chance (0.5000) and estimated
  collapses onto blind (difference −0.016, CI crosses zero). No leakage.
- At T = 0.001, estimated beats blind by +0.112 (95% CI [+0.063, +0.166],
  10W/2T/0L) — the estimate adds real value on top of history alone.
- Estimated recovers about 87% of the oracle's edge over the fixed rule
  (0.686 of 0.787). The oracle gap that remains (−0.101, CI [−0.229,
  +0.004]) is the price of the ~7% estimation errors.
- Still open: estimated vs simple — a fixed rule given the *same*
  estimate. Estimated is ahead by +0.097 but the CI crosses zero
  ([−0.036, +0.198]) at 12 seeds. Whether history adds anything beyond
  the information itself is not yet resolved.

## 5. Sequential, 10-dimensional version (`kairos_seq.py`)

The one-decision trial is replaced by a trajectory in 10-D Ackley:
60 warmup steps, then 5 decision points 80 steps apart. Each choice
changes the state the next diagnosis sees. History learns from segment
gains. Policies are compared on paired trajectories (same start, same
noise). 4 seeds, train 80 trajectories, test 30. A UCB1 policy (bandit
baseline selecting from the same estimated table) is included.

Warmup temperature 0.001 (amplitude observable, estimator accuracy
0.9167), final loss after 460 steps (lower is better):

| policy | final loss | vs estimated |
|---|---|---|
| plateau (fixed rule) | 8.0431 | +2.5197 |
| simple (rule + same estimate) | 6.7160 | +1.1927 |
| blind (history, no amp) | 5.7647 | +0.2414 |
| pooled | 5.7009 | +0.1775 |
| **estimated** | **5.5234** | — |
| ucb (same table, UCB1) | 5.5235 | +0.0002 |
| oracle (true label) | 5.3793 | −0.1440 |

Findings:

- The comparison left open in section 4 resolves here: given the
  *same* estimated information, history beats the fixed rule by
  +1.19 (95% CI [+0.74, +1.64]). In a trajectory, the rule's single
  heuristic compounds at every decision point; the learned table
  conditions on diagnosis × band × amplitude jointly.
- UCB1 ties greedy selection on the same table (+0.0002). The gain
  is in the information and the table, not the selection rule.
- Control at temperature 0: estimator accuracy 0.4833 (chance), and
  estimated / blind / pooled / ucb all coincide near 5.63, while the
  oracle (5.2757) keeps its edge. No leakage, and when nothing is
  observable the history variants collapse onto each other.
- Even blind history beats the fixed rule by a wide margin in this
  setting (5.76 vs 8.04), unlike the one-decision 2-D case where the
  rule was near-optimal.

Limits: still a synthetic landscape, and final losses (~5.5) are far
from the Ackley optimum of 0 — this compares policies, it does not
solve the problem. Smaller config than sections 1–4 (4 seeds).

## 6. Real data: neural-network training control (`kairos_real.py`)

The history, estimator and UCB from the sections above, applied to
real supervised training (handwritten digits; the digits-calibrated
history then reused unchanged on wine classification). Five recovery
decisions in the late phase of training (warmup 1200 steps, segments
of 120), 64 test seeds. Test loss, lower is better. Reproduced
independently from the author's code; every reported number matched.

| policy | digits | wine |
|---|---|---|
| simple (fixed rule) | 0.09704 | 0.04402 |
| **estimated (KAIROS, short-term reward)** | **0.10155** | **0.04597** |
| ucb | 0.09585 | 0.04510 |
| keep (no intervention) | 0.09486 | 0.04383 |
| increase (always double LR) | 0.08911 | 0.04523 |
| reduce (always halve LR) | 0.09975 | 0.04368 |
| delayed (long-term reward) | 0.08911 | 0.04523 |

KAIROS lost on real data. It also lost to doing nothing. The cause
was localized by rescoring the *same* history with a long-term
reward R(t) = L(t) − L(T) instead of the segment gain
R(t) = L(t) − L(t+1): the choices reversed, digits improved from
0.10155 to 0.08911 — and the long-term version's actions became
identical to the always-double-LR fixed rule on both tasks. Under
short-term reward the history had learned the reward's artifact
(restore-best + lower LR looks good for one segment), not a
context-dependent judgment.

Also observed in the full output: blind, pooled and rollback finish
with exactly the estimated policy's losses on both tasks — in the
late phase the learned table's choices coincide with them.

Next verification targets, as posed by the author: what should
KAIROS remember? Current state plus the previous intervention, the
intervention streak count, the current learning rate, and delayed
effects. Context-dependent judgment on real data is still unproven.

## 7. Counterfactual forks (kairos_fork.py)

The history is no longer scored by what happened after the action
that was taken. At every decision point, all four actions are
branched from the same checkpoint with the same minibatch sequence
and rolled out to the same terminal point, so every state carries
all four counterfactual terminal losses. The learned target is the
advantage over holding, G(s,a) = log(L_end(hold) / L_end(a)),
fit by an ExtraTrees regressor on 14 features: stage, normalized
loss, drift, jitter, gap from best, estimated amplitude, log2 of
the current learning rate, the previous action (one-hot), the
intervention streak, and the last two loss changes. Ablations:
state (first 6 features), rate (first 7), short (all features,
next-segment target), clock (stage only). A swap audit replays
each seed's chosen action sequence on the other seeds.

Calibration: 96 digit trials, 448 fork rows, 760,320 updates.
Evaluation: 64 fresh seeds per task. Muse ran the author's code
and reproduced every printed number.

| policy | digits | wine | iris |
|---|---|---|---|
| **memory (14 features, terminal target)** | **0.093955** | **0.048872** | **0.119072** |
| state | 0.093427 | 0.048829 | 0.117484 |
| rate | 0.093320 | 0.048698 | 0.118470 |
| short (near target) | 0.096275 | 0.049001 | 0.114904 |
| clock (stage only) | 0.091516 | 0.047892 | 0.132294 |
| simple | 0.097136 | 0.047085 | 0.105014 |
| ucb | 0.101696 | 0.049349 | 0.107029 |
| keep | 0.095079 | 0.047461 | 0.116767 |
| increase | 0.090221 | 0.049018 | 0.158657 |

What this established:

- On the calibration task, memory significantly beat simple,
  keep, reduce, ucb and short — the first wins over doing nothing
  and over the fixed rule. It still lost significantly to
  increase and to clock.
- Memory beat short on digits (+0.00232) and iris (+0.00417):
  the reward-horizon diagnosis of section 6 was confirmed with
  clean counterfactual labels.
- Clock — a policy that sees only the decision index — beat
  memory on digits and wine. What the regressor learned is
  mostly a schedule, not state-dependent judgment.
- rate and state matched memory almost everywhere: the added
  features (learning rate, previous action, streak, changes)
  carried no measurable signal at 448 rows.
- Swap audit (test split, shuffled minus own): digits −0.000206
  [−0.000873, +0.000418], wine +0.000049 [−0.000241, +0.000316],
  iris +0.000463 [−0.000199, +0.001094]. No evidence that the
  chosen paths are matched to their seeds. An oracle assignment
  bound does exist (headroom 0.0030 digits, 0.0017 wine,
  0.0042 iris), and validation-based assignment recovered about
  38% of it on digits — the room is real, memory takes none of it.

## 8. Ten times the calibration (kairos_scale.py)

Author's run: 960 calibration trials, 4,467 fork rows, about
7.55M updates, 106.9 s including the swap audit; the same
conclusions held on an additional 64 evaluation seeds.

| policy | digits | wine | iris |
|---|---|---|---|
| memory, 96 trials | 0.093955 | 0.048872 | 0.119072 |
| memory, 960 trials | 0.093768 | 0.048523 | 0.125269 |
| state, 960 trials | 0.092849 | 0.048436 | 0.125656 |
| clock | 0.091516 | 0.047892 | 0.132294 |

Paired bootstrap (10,000 resamples): scaling the calibration did
not significantly improve digits or wine, and significantly
worsened iris. More experience alone does not fix it.

Removing the progress gate from clock exposed what was learned:
at both 96 and 960 trials the learned procedure is the same fixed
schedule — (warm, warm, warm, hot, hot), i.e. double the learning
rate three times, then restore the best checkpoint at a quarter
of the learning rate twice. (The restore target uses the
validation trace.) Played as a stateless fixed five moves it
scores 0.091032 on digits and 0.047956 on wine, beating memory
(960) significantly on both — values Muse reproduced exactly
with an independent run. On iris the same schedule collapses to
0.148283, far worse than memory's 0.119072: the schedule is
specific to the digits/wine regime.

The bottleneck is also in generation, not only in assignment:
optimally reassigning the paths memory (960) itself generated on
digits — with test knowledge and the original usage counts —
gives 0.091972, still worse than clock's 0.091516. (With free
usage counts some room remains; checked by an integer
certificate.)

## 9. Next design: learn the deviation, not the action

Proposed by the author, not yet tested. Keep a strong fixed
schedule as the default. Learn only the value of breaking it at
this moment:

    advantage = loss_following_schedule
                − loss_after_one_deviation
    action    = best alternative
                if predicted advantage > uncertainty margin
                else scheduled action

Both branches share the subsequent steps and minibatches. When
experience is thin, the schedule is followed; a deviation is
taken only where the recorded evidence says breaking the rule
pays. Open point from section 8: the base schedule is
task-dependent (it collapses on iris), so choosing the schedule
is part of the design, not a constant.

## 10. Deviation learning, first test (kairos_deviate.py)

Built on the fork machinery. The default is the fixed schedule
of section 8, (warm, warm, warm, hot, hot), used unchanged for
all tasks. Calibration follows the schedule itself; at every
step, each alternative is branched once and then returned to
the schedule, giving the one-deviation advantage
log(L_end(scheduled) / L_end(a)) for every on-schedule state
(96 digit trials, 480 rows). The policy deviates only when the
predicted advantage of the best alternative exceeds k times
the forest's tree disagreement (dev0: k = 0, dev1: k = 1).

| policy | digits | wine | iris |
|---|---|---|---|
| schedule | 0.091032 | 0.047956 | 0.148283 |
| dev0 | 0.091021 | 0.048073 | 0.147787 |
| dev1 | 0.091021 | 0.048036 | 0.148283 |
| memory (§7) | 0.093955 | 0.048872 | 0.119072 |
| simple | 0.097136 | 0.047085 | 0.105014 |

Findings:

- The safety property works: the deviation policy never does
  worse than its schedule by more than noise on digits/wine,
  and dev1 collapses to the schedule exactly on iris.
- But it also gains almost nothing: −0.000011 on digits,
  +0.0001 on wine. At on-schedule states, profitable one-step
  deviations are rare or absent — the schedule was itself
  distilled from what worked, and the alternatives, once
  returned to the schedule, rarely beat it.
- The anchor dominates: on iris the schedule is bad (0.148283)
  and no deviation policy anchored to it comes close to simple
  (0.105014). Deviation learning polishes a right default; it
  cannot rescue a wrong one. Schedule selection per task is
  therefore not a detail but the main open problem.
- Unmeasured by construction: deviations from off-schedule
  states, and interactions between two deviations.

Also fixed: requirements.txt now lists scikit-learn and scipy
alongside numpy (kairos_real and kairos_fork need them).

## 11. Schedule selection, measured on its own (kairos_sched.py)

Seven fixed five-move schedules were evaluated on all tasks,
and each task's schedule was then selected using only
validation losses on disjoint selection seeds (9100-9163);
test data never entered the selection.

Test losses (eval seeds 8100-8163):

| schedule | digits | wine | iris |
|---|---|---|---|
| warm warm warm hot hot (§8) | 0.091032 | 0.047956 | 0.148283 |
| hold x5 | 0.095079 | 0.047461 | 0.116767 |
| usd x5 | 0.100091 | 0.047216 | 0.102417 |
| warm x5 | 0.089776 | 0.049253 | 0.202968 |
| hot x5 | 0.102016 | 0.049355 | 0.104713 |
| hold warm warm hot hot | 0.093653 | 0.048689 | 0.124253 |
| warm hot warm hot hot | 0.097842 | 0.048882 | 0.112498 |

The validation-based selection picked the test-best candidate
on all three tasks: warm x5 for digits (0.089776, better than
the section-8 schedule and than the gated increase rule),
usd x5 for wine (0.047216; the state-based simple rule, 0.047085,
remains marginally ahead there), and usd x5 for iris (0.102417,
better than simple at 0.105014 and memory at 0.119072, where the
section-8 schedule collapses to 0.148283).

Conclusion: choosing the default per task is cheap and
reliable, and a selected constant schedule is currently the
strongest policy on two of the three tasks. The deviation
learner of section 10 now has a correct anchor per task.
Caveat: the pool is small and hand-made, and selecting among
seven candidates with 64 seeds is an easy problem; whether
selection scales to large pools is untested.
