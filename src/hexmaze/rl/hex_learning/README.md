# hexmaze.rl.hex_learning

Learns a value for each hex of the maze from the paths the rat runs, and turns those values into choices.

**NOTE: hex learning agents are still in progress**

Start with the tutorial: [50_Hex_Value_Learning](../../../../Tutorials/50_Hex_Value_Learning.ipynb).
It covers fitting a model to a real session, looking at the learned hex values (and how they change
after each trial), and animating learning, plus how to fit a session with barrier changes, get the value of every
hex after each trial, get the value of where the rat is at every step, and compare models.

```text
hex_learning/
├── base_learner.py     # BaseHexLearner: value table, learning loop, fitting, animation
├── td_learner.py       # HexMazeTDLearner  (TD(λ))
├── dual_learner.py     # KrauszDualLearner (TD(λ) + model-based memory trace)
├── swr_learner.py      # SWRDualLearner    (TD(λ) + SWR replay)
├── persistence_learner.py  # PersistenceLearner (persistence only, no value learning)
├── update_rules.py     # UpdateRule, TDLambdaRule, ModelBasedRule, SWRRule
├── choice_rules.py     # ChoiceRule, PersistenceRule
└── retrieval_rules.py  # RetrievalRule, LocalRetrieval, BestSwept..., FurthestSweptRetrieval
```

## How a learner is built

A learner is a `BaseHexLearner` with:

- a list of **update rules**, which decide how the rat's experience changes hex values
- one **retrieval rule**, which decides how the agent values each possible move when it makes a choice
- optionally, a list of **choice rules**, which bias its choices directly instead of through the values (e.g. a habit
  of repeating the last turn)
- a **state space**, which decides what gets a value

All learners share the same value table `V`, learning loop, fitting, and animation code.
Each update rule is called at 3 points in a trial: before the first step, after every hex-to-hex step,
and once the rat reaches the port. Several rules can run on the same value table at once.

## Learners

| Learner | Update rule(s) | Parameters (defaults) |
|---|---|---|
| `HexMazeTDLearner` | TD(λ) | `alpha=0.3`, `gamma=0.95`, `lam=0.0`, `beta=1.0` |
| `KrauszDualLearner` | TD(λ) + model-based memory trace (Krausz et al. 2023) | + `gamma_mb=0.9`, `a_T=0.1`, `a_mb=0.1` |
| `SWRDualLearner` | TD(λ) + SWR replay | + `a_swr=0.1` |
| `PersistenceLearner` | none (only `PersistenceRule`, see Choice rules) | `persistence=0.0` (the only parameter that gets fit) |
| `BaseHexLearner` | any list you pass as `rules=` | whatever those rules read |

Any other combination of rules can be built directly:

```python
BaseHexLearner(
    maze,
    rules=[TDLambdaRule(), ModelBasedRule(), SWRRule()],
    alpha=0.3, gamma=0.95, lam=0.0,      # TDLambdaRule reads these
    gamma_mb=0.9, a_T=0.1, a_mb=0.1,     # ModelBasedRule reads these
    a_swr=0.1,                           # SWRRule reads this
    goal_conditioned_states=True, directional_states=False,
)
```

## Update rules

**`TDLambdaRule`**: on every hex-to-hex step, the hex the rat is leaving moves toward the discounted value of
the hex it's entering. At the port, the port's value also moves toward the reward. Both updates go through an
eligibility trace, so with `lam > 0` hexes visited earlier in the trial are updated too.

```text
td_error = gamma * V(next hex) - V(current hex)     # every step
td_error = reward - V(port)                         # also on the step into the port
V(hex) <- V(hex) + alpha * td_error * e(hex)        # e(hex) += 1 on visit, decays by gamma * lam per step
```

`lam = 0` is TD(0): value creeps back one hex per traversal. `lam = 1` is Monte Carlo.

**`ModelBasedRule`** (Krausz et al.): keeps a memory trace `m` of where the rat has been this trial, averages it
into a persistent map `T(port, state)` when the rat reaches a port, then moves every state linked to that port
toward the reward.

```text
m(state) <- gamma_mb * m(state)      # every step;  m(state just entered) <- 1
T(port, state) <- (1 - a_T) * T(port, state) + a_T * m(state)       # at the port
V(state) <- V(state) + a_mb * T(port, state) * (reward - V(state))  # at the port
```

For a goal-conditioned learner, set `mb_all_start_ports=True` to also update the value table for the other start port
that could have led to the reached port (`T` is already shared across start ports, since it's indexed by the port
reached).

**`SWRRule`**: at the port, each hex replayed during that trial's SWRs moves toward the reward.
Pass the replayed hexes for each trial as `replayed_hexes`.

```text
V(hex) <- V(hex) + a_swr * (reward - V(hex))
```

For a directional learner, a replayed hex updates the directions of travel through it that head toward the port.
For a goal-conditioned learner, set `swr_all_start_ports=True` to also update the value table for the other start
port that could have led to the reached port (a model-based update of paths to the port, not just the trip the rat
took).

## Retrieval rules

Pass one as `retrieval=` (defaults to `LocalRetrieval`). The sweep-based rules need `swept_hexes`:
the sweeps the rat made at each hex of each trial's path.

| Rule | Value of a move |
|---|---|
| `LocalRetrieval` | the value of the hex the move steps into |
| `BestSweptRetrieval` | the best value among the hexes swept to down that way |
| `BestSweptOrCachedRetrieval` | the better of those two (so a sweep can only raise a move's value) |
| `FurthestSweptRetrieval` | the value of the last hex the sweep down that way reached |

A move with no sweeps down it gets the value of the hex it steps into.

Which way each swept hex is read (for a directional learner), and which move it's down:
- **Sweeps split into separate sweeps** (each a list of hexes, in order): a sweep is down the move it starts with,
  and each hex is read the way the sweep came into it.
- **A single list of represented hexes**: from the rat's point of view (`ahead_of_rat`). Walking out from the rat,
  the way it's facing, without crossing its trail (the hexes it came through since it last turned around), each
  hex is down the move that gets to it in the fewest steps, and is read the way we walk into it coming down that
  move. A hex the same number of steps down both moves is down both, read a different way for each. Hexes behind
  the rat aren't down any move. `value_timeseries` reads V(represented) the same way (`directions_from_rat`), taking
  the max for a hex that's down both moves.

By default, a choice only uses what the rat represented while at the hex it's choosing from. To also use what it
represented on the way there, set `sweep_window` (and pass in the sweeps as recorded):

```python
fit = HexMazeTDLearner.fit_choices(maze, trajectories, rewards, swept_hexes=swept_hexes,
                                   retrieval=BestSweptRetrieval(), sweep_window=3, ...)  # this hex and the 2 before it
```

`sweep_window` is a number of hexes, or `"trial"` for every hex of the trial so far. The fitted learner keeps it, so
`choice_nll` and `animate_learning` use the same window. `pool_sweeps` does the pooling, if you want the pooled
sweeps themselves.

Every window scores the same choices, so the NLLs of fits with different windows can be compared directly.

## Choice rules

Choice rules bias the agent's choices directly, instead of through the values. Each one adds its own term to each
move's logit in the softmax, next to `beta * value` (so it isn't scaled by beta), and doesn't change any values. Pass
any number of them as `choice_rules=`, to any learner. They see every move the rat makes, so they can remember what
it did, and their parameters get fit like any other.

**`PersistenceRule`**: remembers the move the rat made the last time it was in each state, and biases the next choice
from that state toward the same move. For a directional learner, that's the turn the rat made the last time it came
through a junction the same way. This lets habits (e.g. a rat shuttling between the same two ports whatever the reward
probabilities are) be captured by the bias, instead of by the values.

```text
logit(move) = beta * value(move) + persistence * [move is the last move from this state]
```

So the last move is `e^persistence` times as likely as it would be from the values alone. `persistence` can be any
number (negative is a bias toward switching).

```python
fit = KrauszDualLearner.fit_choices_hierarchical(sessions, choice_rules=[PersistenceRule()], lam=0.0, ...)
```

`PersistenceLearner` is persistence alone, with no value learning (every move is worth the same, so gamma and beta
don't do anything and aren't fit). It's the habit-only baseline: if a learner with persistence beats it, value
learning explains choices on top of habit.

```python
fit = PersistenceLearner.fit_choices_hierarchical(sessions, score_at="junctions", ...)
```

## State space

Use exactly one of these:

- **`directional_states=True`** (the default): one value per direction of travel through each hex, `(prev_hex, hex)`.
  The same hex can have a different value depending on which way the rat is going.
- **`goal_conditioned_states=True, directional_states=False`**: one value per hex, with a separate value table for
  each start port (if the rat starts at A, only B and C are possible goals, so the values should reflect that).

## Other options

- **`priors`**: starting values. `None` (all 0, default), `"uniform"` (0.5 at ports, decaying by `gamma` per hex
  of empty-maze distance), `("flat", value)` (every hex starts at `value`, e.g. `("flat", 0.2)` matches Tim's paper),
  or `[pA, pB, pC]` (like `"uniform"` but with your own port values). With directional states, a move only gets the
  value of the ports it heads toward.
- **`beta`**: softmax inverse temperature for choices. Higher beta means the agent more reliably picks the
  higher-valued move (beta=0 is random).
- **`reward_probs`**: `[pA, pB, pC]`, only used to sample rewards in `simulate`.
- **`no_backtrack`**: if True (default), the simulated agent avoids revisiting hexes in a trial. Only affects `simulate`.
- **`sweep_window`**: which sweeps a choice uses (see [Retrieval rules](#retrieval-rules)). None (default) is just the hex
  the rat is choosing from, a number is that many hexes back along the path, and `"trial"` is the whole trial so far.

## Data format

- `trajectories`: one list of hexes per trial, e.g. `[1, 4, 5, 7, ..., 2]`. Each trial should start and end at a port
  (the session's first trial is allowed to start somewhere else).
- `rewards`: one 0/1 per trial.
- `mazes`, `trials_per_block`: for sessions with barrier changes, the maze for each block and how many trials are in
  each block. The learner swaps in each new maze at the right trial. Hexes that become barriers lose their values,
  and newly opened hexes start at their prior.
- `replayed_hexes` (optional): one list of replayed hexes per trial (used by `SWRRule`).
- `swept_hexes` (optional): for each trial, one entry per hex of the path, holding the sweeps made at that hex
  (each a list of hexes), or a single list of represented hexes (used by the sweep-based retrieval rules).
- `dopamine` (optional): for each trial, one dopamine value per hex of the path, NaN for hexes to leave out (used by
  `dopamine_nll` and `fit_dopamine_hierarchical`).

Tracking errors in a trajectory (e.g. a jump between two hexes that aren't neighbors) are warned about and skipped.

## Methods

| Method | What it does |
|---|---|
| `learn(trajectories, rewards, ...)` | Learn from the rat's trajectories. `record="trial"` or `"step"` returns value snapshots |
| `fit_choices(maze, trajectories, rewards, ...)` | (classmethod) Fit parameters to the rat's choices (see [How fitting works](#how-fitting-works)). Returns a fresh learner with `.choice_nll_`, `.choice_bic_`, `.choices_scored_` |
| `fit_choices_hierarchical(sessions, ...)` | (classmethod) Fit many sessions at once, hierarchically (see [Hierarchical fitting](#hierarchical-fitting)). Returns a `HierarchicalFit` |
| `fit_dopamine_hierarchical(sessions, ...)` | (classmethod) Fit many sessions at once to the rat's dopamine instead of its choices (see [Fitting to dopamine](#fitting-to-dopamine)). Returns a `HierarchicalFit` |
| `choice_nll(trajectories, rewards, ...)` | NLL of the rat's choices under the current parameters. `record=True` also returns per-choice probabilities |
| `dopamine_nll(trajectories, rewards, dopamine, ...)` | NLL of the rat's dopamine under the current parameters and dopamine regression. `record=True` also returns each hex's value, dopamine and prediction |
| `value_timeseries(trajectories, rewards, sampled_hexes, represented_hexes=None, ...)` | Value of where the rat is (and what it's representing) at every sample, as a DataFrame |
| `animate_learning(trajectories, rewards, ...)` | Animate learning one update at a time. `save_to=` writes an .mp4 or .gif |
| `get_state_values(start_port)` | Current values as `{hex: value}` from one start port |
| `snapshot_values(snapshot, start_port=None)` | Turn a recorded snapshot into `{hex: value}` |
| `simulate(start_state, n_trials)` | Let the agent run the maze itself (using `reward_probs`) |
| `reset()` | Clear all values back to the priors |
| `set_graph(maze)` | Swap in a new maze (e.g. on a barrier change) |
| `critical_choice_points(start_port=None)` | The critical choice point(s) of the current maze |

`fit_many(jobs)` (in `rl/fitting/optimize.py`) runs a dict of `{key: (learner class, fit_choices arguments)}` fits in parallel and returns
`{key: fitted learner}` (each fit runs its starting points one at a time, since the fits themselves are already in
parallel).

**`score_at`** (for `fit_choices` and `choice_nll`) picks which of the rat's moves are scored:

- `"steps"` (default): every step, against all neighbors
- `"junctions"`: only left/right choices at 3-way junctions (backtracking at a junction isn't scored)
- `"choice_points"`: only left/right choices at the critical choice point for the trial's start port

## How fitting works

`fit_choices` fits the same way as the Daw lab's [em](https://github.com/ndawlab/em) package (the port learners fit
the same way, see `fit_from_starts` in `rl/fitting/optimize.py`):

- **Which parameters are fit**: `gamma` and `beta` for every learner, plus the parameters each of its update rules
  reads (each rule lists them in its `FIT_PARAMS`, e.g. `alpha` and `lam` for `TDLambdaRule`). Pass a value to fix a
  parameter instead of fitting it (e.g. `lam=0.0` for TD(0)). A new update rule just has to list its parameters in
  `FIT_PARAMS` to be fittable.
- **Unbounded parameters**: each parameter is fit as an unbounded number (the logit of a parameter between 0 and 1,
  and the log of `beta`, the inverse temperature), so the optimizer never gets stuck against a bound. The fitted
  learner has the parameters back in their normal units.
- **Multiple starting points** (`n_starts=8`): the likelihood can have more than one local optimum, so we fit from
  the default starting values plus random ones, and keep the best fit. The starting points run in parallel
  (`max_workers`), and `seed` makes the random ones reproducible. `choice_results_` has the result from every
  starting point, so you can check whether they found different fits.

## Hierarchical fitting

`fit_choices_hierarchical(sessions, ...)` fits the same model to many sessions at once, hierarchically, like the Daw
lab's em package (the EM method from [Huys et al. 2011](https://doi.org/10.1371/journal.pcbi.1002028), see
`rl/fitting/hierarchical.py`). Each session gets its own parameters, but they're all drawn from one group distribution, which
we fit too. So a parameter a session can't pin down on its own (e.g. a learning rate it would fit at 1) gets pulled
toward what's typical across sessions, while parameters it pins down well barely move.

```python
sessions = {
    "20250802": dict(maze=..., trajectories=..., rewards=...),
    "20250803": dict(maze=..., trajectories=..., rewards=..., mazes=..., trials_per_block=...),
    ...
}
group_fit = KrauszDualLearner.fit_choices_hierarchical(
    sessions, lam=0.0, score_at="junctions", directional_states=True, verbose=True,
)
group_fit.group_params()        # each parameter's median and 5-95% range across sessions
group_fit.session_params()      # each session's parameters
group_fit.learners["20250802"]  # an untrained learner with that session's parameters
group_fit.ibic                  # for comparing models (lower is better)
```

To let the group mean depend on things we know about each session, pass `covariates`: a DataFrame with one row per
session (indexed by the same keys as `sessions`) and one column per covariate. A column of text (e.g. rat, or barrier
vs probability change) gets its own group mean for each category, and a column of numbers (e.g. day, centered) shifts
the group mean in proportion to it.

```python
covariates = pd.DataFrame({"rat": [rat for rat, date in sessions]}, index=list(sessions))  # (rat, date) keys
rat_fit = KrauszDualLearner.fit_choices_hierarchical(sessions, covariates=covariates, lam=0.0, score_at="junctions")
rat_fit.group_effects                # how each covariate shifts each parameter's group mean (unbounded numbers)
rat_fit.group_params(rat="IM-1871")  # the group distribution for IM-1871's sessions
rat_fit.group_effect_tests           # each effect's standard error, t value and p-value (is it different from 0?)
```

To give each rat its own group distribution (its own group mean and its own spread, the way Krausz et al. 2023 fit
each rat), pass `groups`: {session key: its group}. This gives back one fit per group. It's the same as fitting each
rat on its own, but every rat's sessions run in parallel. Covariates then work within each rat (e.g. a session type
covariate gives each rat its own barrier vs probability effect). Each rat needs more sessions than it has group means
per parameter, and a rat with only a few sessions won't pin down its spread well.

```python
rat_fits = KrauszDualLearner.fit_choices_hierarchical(
    sessions, groups={key: key[0] for key in sessions}, lam=0.0, score_at="junctions",  # (rat, date) keys
)
rat_fits["IM-1871"].group_params()          # IM-1871's group distribution
sum(fit.ibic for fit in rat_fits.values())  # for comparing models across every rat
```

To compare models on sessions they weren't fit to, pass `cross_validate=True` (leave-one-session-out cross
validation, like em's `loocv`). Each session is held out in turn: its rat's group distribution is refit on the rat's
other sessions, and the held-out session is scored by how likely its choices are under that group distribution
(`held_out_nll`, lower is better). It's how well the model predicts a new session, so unlike iBIC it doesn't need a
penalty for the number of parameters. It refits once per session, but each refit starts from the full fit, and they
all run in parallel.

```python
rat_fits = KrauszDualLearner.fit_choices_hierarchical(sessions, groups=..., cross_validate=True, ...)
held_out = sum(sum(fit.held_out_nll.values()) for fit in rat_fits.values())  # lower is better
```

### Fitting to dopamine

`fit_dopamine_hierarchical(sessions, ...)` fits the learner to the rat's dopamine instead of its choices, like Krausz
et al. 2023's dopamine regression. The dopamine at each hex is modeled as a linear function of the value of the state
the rat is in there, plus noise:

    DA = da_intercept + da_slope * V(state) + noise,   noise ~ Normal(0, da_sd^2)

V(state) is read right before the rat leaves that hex (so before that move updates anything), and the port the rat
runs to isn't scored (there's no move out of it). Each session fits the learning parameters (not beta, which only
affects choices) and `da_intercept`, `da_slope` and `da_sd`, and every one of them gets a group distribution.
`da_intercept` and `da_slope` can be any number. Each session needs a `dopamine` entry (see
[Data format](#data-format)), in the same units in every session (e.g. z-scored within each session), since they all
share one group distribution. Groups, covariates and `cross_validate` work the same as for choices.

```python
rat_fits = KrauszDualLearner.fit_dopamine_hierarchical(
    sessions, groups={key: key[0] for key in sessions}, lam=0.0,  # each session has a "dopamine" entry
)
rat_fits["IM-1871"].group_params()                   # including da_slope: how dopamine follows value
rat_fits["IM-1871"].learners[key].dopamine_nll(...)  # record=True for each hex's value, dopamine and prediction
```

How it works:
- Each parameter is fit as an unbounded number (see [How fitting works](#how-fitting-works)), and across sessions
  these are normally distributed (with a separate mean and sd for each parameter, or a full covariance with
  `full_covariance=True`).
- Starting from a broad group distribution, EM repeats two steps until the group distribution stops changing (by less
  than 0.1%):
  1. **E-step**: fit each session given the group distribution (the most likely parameters given both the session's
     choices and the group), and get the Hessian there, which says how well the session pins down each parameter.
     Sessions run in parallel.
  2. **M-step**: set the group mean to the mean of the sessions' fits (or with covariates, regress the sessions' fits
     on the covariates), and the group spread to their spread plus how unsure each session's fit is.
- To compare models (or check whether a covariate matters), use the integrated BIC (`ibic`, lower is better):
  -log marginal likelihood + (number of group parameters) / 2 * ln(number of sessions), the same as em's. This is
  half the scale of BIC, so don't compare it to `choice_bic_`.
- To test whether a group effect is different from 0, use `group_effect_tests`, the same as em's `emerrors`. The
  standard errors come from the information matrix over the group parameters, corrected for not knowing each
  session's parameters exactly (the "missing information"), and the p-values are from a t test. These are in unbounded
  numbers, so the intercept's test (is the group mean 0, e.g. a median of 0.5 for a learning rate) usually isn't
  useful, but the covariates' tests are.

Long fits can take a while, so pass `checkpoint="some_file.pkl"` to save the fit after every EM iteration. If it
stops partway, running it again with the same file picks up where it left off (and if it already finished, gives
back that fit).

`fit_hierarchical` (in `rl/fitting/hierarchical.py`) is the general version: it takes one NLL function per session, so it
works for any model. `tests/test_hierarchical.py` checks that it gets the same answers as em.

## Things to watch out for

- A learner remembers what it has learned and where it is in the session, so call `reset()` before running
  through the session again.
- `reset()` clears values but keeps the current maze. Anything you pass `mazes` to swaps in the right maze itself,
  but if you only use some of the trials, call `set_graph(mazes[0])` first.
- `fit_choices` returns an **untrained** learner, so call `learn` on it to get the learned values.
- `animate_learning` actually updates the learner as it builds frames.
- `fit_many` runs fits in separate processes, so `warnings.catch_warnings()` around it doesn't hide their warnings
  (each worker process prints its own).
- To check that a fit recovers the parameters you simulated with, simulate with `no_backtrack=False`. With the
  default (`True`), the agent never goes back to a hex it already visited that trial, but a fit assumes it could.

## Quick start

```python
from hexmaze import plot_hex_maze
from hexmaze.rl import KrauszDualLearner

# trajectories, rewards, mazes, trials_per_block loaded from a session (see the tutorial)
session_data = dict(trajectories=trajectories, rewards=rewards,
                    mazes=mazes, trials_per_block=trials_per_block)

learner = KrauszDualLearner.fit_choices(
    maze=mazes[0], **session_data, lam=0.0, score_at="junctions",
    directional_states=True,  # one value per direction of travel (the default)
)
print(learner.choice_bic_)

learner.learn(**session_data)
plot_hex_maze(learner.graph, color_by=learner.get_state_values(start_port="A"))
```
