"""
base_learner.py

A hex maze agent that learns a value for each maze hex from the paths
a rat runs, and chooses where to go next from those values.

What the agent learns is held in V, a value per state. What counts as a
state depends on how the agent is set up: one value per hex, or one value
per direction of travel through a hex (previous hex + current hex). 
When the agent is "goal-conditioned" it keeps a separate value table for 
each start port (the idea being that if the rat starts from e.g. port A,
only ports B and C are valid goals, so the hex values should reflect that.
This state space is especially useful for "simulate" mode so the rat doesn't 
turn around and run back towards the port it just left).

How the state values change is supplied by a list of UpdateRule objects (see
update_rules.py). A rule is called at three potential moments as a trial is 
replayed hex by hex: 
- once before the first step (e.g. to reset a per-trial memory trace vector)
- once per hex-to-hex transition (e.g. for a TD(lambda) update)
- once after the rat reaches the port (e.g. for a model-based or SWR update)

Each call returns a list of UpdateEvent describing which states moved and 
how to display that, which is what lets animate_learning show any rule's 
updates using only `event.changed` and `event.describe()`. This makes it
easy for us to implement new rules and animate everything to visualize/debug 
what's going on each time a value changes.

Several rules can run at once on the same value table, so a dual-process
agent is a learner holding two rules (e.g. both a model-free TD(0) update
on each hex transition plus an SWR replay update at reward).

How the agent turns values into a choice is supplied by a single RetrievalRule
(see retrieval_rules.py). By default a move is worth the value of the hex it
steps into. A retrieval rule can also read the hexes the rat swept to while
deciding, and value a move by what it found by sweeping down that way.

The agent can also have ChoiceRules (see choice_rules.py), which bias its choices
directly instead of through the values, e.g. toward repeating the turn it made the
last time it came through a junction (PersistenceRule). Each adds its own term to
each move's logit in the softmax, next to beta * value.
"""

import copy
import random
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap

from ...utils import create_empty_hex_maze, maze_to_graph
from ...core import get_safe_hex_distance, get_pairwise_distance_matrix, get_critical_choice_points
from ...utils import REWARD_PORTS, resolve_port
from ...plotting import plot_hex_maze
from ..fitting import bic, fit_from_starts, fit_hierarchical
from .retrieval_rules import LocalRetrieval, pool_sweeps


class _ChoiceFit:
    """Everything fit_choices needs to score a set of parameters, kept together so each
    starting point can be fit in its own process (see fit_from_starts)."""

    def __init__(self, cls, maze, reward_probs, rules, fixed, free_names, kwargs, data, score_at):
        self.cls = cls
        self.maze = maze
        self.reward_probs = reward_probs
        self.rules = rules
        self.fixed = fixed
        self.free_names = free_names
        self.kwargs = kwargs
        self.data = data
        self.score_at = score_at

        # Pooling the sweeps (see sweep_window) doesn't depend on the parameters, so pool
        # them once here instead of on every NLL. The learners we score with then use the
        # pooled sweeps as they are (sweep_window=None)
        self.scoring_data, self.scoring_kwargs = data, kwargs
        if kwargs.get("sweep_window") is not None and data.get("swept_hexes") is not None:
            self.scoring_data = {**data, "swept_hexes": pool_sweeps(data["swept_hexes"], kwargs["sweep_window"])}
            self.scoring_kwargs = {**kwargs, "sweep_window": None}

    def build(self, free_values, kwargs=None):
        """Build a fresh learner with these values for the free parameters (and these
        constructor arguments, instead of the fit's)."""
        kwargs = self.kwargs if kwargs is None else kwargs
        params = dict(self.fixed)
        params.update(zip(self.free_names, free_values))
        if self.rules is None:
            # The class builds its own fresh rules on every call
            return self.cls(self.maze, reward_probs=self.reward_probs, **params, **kwargs)
        return self.cls(
            self.maze, rules=copy.deepcopy(self.rules), reward_probs=self.reward_probs,
            **params, **kwargs,
        )

    def nll(self, free_values):
        """Get the choice NLL with these values for the free parameters."""
        return self.build(free_values, self.scoring_kwargs).choice_nll(**self.scoring_data, score_at=self.score_at)


class _DopamineFit(_ChoiceFit):
    """Everything fit_dopamine_hierarchical needs to score a set of parameters (the same
    as _ChoiceFit, but scoring the dopamine instead of the choices)."""

    def nll(self, free_values):
        """Get the dopamine NLL with these values for the free parameters."""
        return self.build(free_values).dopamine_nll(**self.data)


# Map each outline color name to a colormap used to shade a changed hex's outline by
# its update weight (see UpdateEvent.changed and build_outlines in animate_learning).
# Each goes from dim (lowest weight) to bright (highest), so we can see a trace fading
# back along the path, and the hexes that changed most stand out even where the maze
# is dark (low value). Each UpdateEvent uses one of these color names.
_COLOR_TO_CMAP = {
    name: LinearSegmentedColormap.from_list("outline", [dim, bright])
    for name, (dim, bright) in {
        "red": ("#7f1d1d", "#ff8585"),
        "green": ("#14532d", "#6ee7a0"),
        "lightgreen": ("#2f7d3a", "#9dff8a"),
    }.items()
}


def represented_hexes(sweeps):
    """
    Get the set of all hexes the rat represented (in either sweep format).

    Parameters:
        sweeps (list[list[int]] or list[int]): The sweeps the rat made from one
            hex (each a list of hexes), or a single list of represented hexes

    Returns:
        set[int]: The hexes represented
    """
    if not sweeps:
        return set()
    if isinstance(sweeps[0], (list, tuple, set)):
        return {hex for sweep in sweeps for hex in sweep}
    return set(sweeps)


class BaseHexLearner:
    """
    Hex maze value learner that uses a list of UpdateRules to update values (see
    module docstring). The learner holds the value table V, steps through trials
    hex by hex, and calls each rule at the start of a trial, on every step, and at
    the port. The rules decide how the values change.

    Each rule's parameters (e.g. TDLambdaRule's alpha/lam,
    ModelBasedRule's gamma_mb/a_T/a_mb) are passed to the constructor and
    stored as attributes of the learner, so all of a model's parameters live
    in one place, and each rule reads the ones it needs from the learner.
    `gamma` is a named argument here because it also sets how quickly prior
    values decay with distance from a port, regardless of which rules are active.

    HexMazeTDLearner, KrauszDualLearner and SWRDualLearner each fix their own
    rules. Any other combination is built here directly, e.g.:

        BaseHexLearner(
            maze,
            rules=[TDLambdaRule(), ModelBasedRule()],
            alpha=0.3, gamma=0.95, lam=0.3,      # TDLambdaRule reads these
            gamma_mb=0.8, a_T=0.1, a_mb=0.05,    # ModelBasedRule reads these
            goal_conditioned_states=True,
        )
    """

    # The parameters every learner has, no matter which update rules it uses:
    # {name: (first starting value for fit_choices, kind)}. Each update rule and choice
    # rule adds its own (see UpdateRule.FIT_PARAMS and ChoiceRule.FIT_PARAMS). The
    # starting values are about where the rats' fits end up (the median across sessions
    # of the rats' hierarchical fits), so fits start close to where they're going
    FIT_PARAMS = {"gamma": (0.95, "unit"), "beta": (5.0, "positive")}

    # The parameters of the dopamine regression, DA = da_intercept + da_slope * V(state) +
    # noise with sd da_sd (see dopamine_nll), fit in place of beta when we fit to dopamine
    DOPAMINE_PARAMS = {"da_intercept": (0.0, "real"), "da_slope": (1.0, "real"), "da_sd": (1.0, "positive")}

    def __init__(
        self,
        maze,
        rules=None,
        gamma=0.95,
        beta=1.0,
        directional_states=True,
        goal_conditioned_states=False,
        priors=None,
        no_backtrack=True,
        retrieval=None,
        sweep_window=None,
        choice_rules=None,
        reward_probs=None,
        da_intercept=0.0,
        da_slope=1.0,
        da_sd=1.0,
        **rule_kwargs,
    ):
        """
        Parameters:
            maze (set, frozenset, list, np.ndarray, str, networkx.Graph, or list of
                these): The hex maze in any valid format. A list of mazes describes a
                session with barrier changes, and the first one is what the agent
                starts on (see learn).
            rules (list of UpdateRule): The active value-update mechanisms, e.g.
                [TDLambdaRule()] or [TDLambdaRule(), ModelBasedRule()]. At each moment of a
                trial the rules are called in this order, so a later rule reads any value
                an earlier one has just changed, and their animation frames come in this
                order.
            gamma (float): Discount per hex. Used for the priors, and by any rule that
                discounts (like TDLambdaRule).
            beta (float): Softmax inverse temperature for choices (this is used for every
                learner, no matter which update rules it has). Higher beta means the agent
                more reliably picks the higher-valued move, and beta=0 means random choices.
            directional_states (bool): If True, each state is a direction of travel through a
                hex, (prev_hex, cur_hex). If False, each state is a hex.
            goal_conditioned_states (bool): If True, keep a separate value table for each start
                port (3 value tables). If False, use one shared value table. Use exactly one of
                directional_states and goal_conditioned_states.
            priors (None, "uniform", ("flat", value), or list of 3 floats): What values
                every state starts at (see distance_priors/build_prior_table).
            no_backtrack (bool): If True, the simulated agent avoids revisiting hexes
                within a trial when it can (see choose_action/simulate). This only
                applies to simulated behavior, so scoring and the update rules still
                see every neighbor. Defaults to True, which keeps simulated trials
                closer in length to the rats' runs (a simulated trial only ends when
                the agent reaches a port, and an agent allowed to turn around wanders
                back and forth for a lot longer before getting there). Note a fit
                assumes the agent could have taken any move, so to check that a fit
                recovers the parameters sessions were simulated with, simulate with
                no_backtrack=False.
            retrieval (RetrievalRule): How the agent values each possible move.
                Defaults to LocalRetrieval, which values a move by the hex it
                would step into.
            sweep_window (int, "trial", or None): Which sweeps a choice uses (for retrieval
                rules that use sweeps). None (default) uses only what the rat represented at
                the hex it's choosing from. A number of hexes (e.g. 3 is that hex and the 2
                before it on the path) or "trial" (every hex of the trial so far) also uses
                what it represented on the way there (see pool_sweeps)
            choice_rules (list of ChoiceRule): Biases on the agent's choices that don't
                come from the values, e.g. [PersistenceRule()] (see choice_rules.py). Each
                adds a term to each move's logit, next to beta * value. None (default) is
                none
            reward_probs (list of float): [p1, p2, p3] reward probability at ports 1/A,
                2/B, 3/C. Read when simulating only, to sample whether a reward is delivered.
            da_intercept, da_slope, da_sd (float): The dopamine regression, DA = da_intercept +
                da_slope * V(state) + noise with sd da_sd (see dopamine_nll). Only used to
                score dopamine
            **rule_kwargs: Parameters for the update rules (e.g. alpha=, lam= for
                TDLambdaRule; gamma_mb=, a_T=, a_mb= for ModelBasedRule), set as plain
                attributes on this instance.
        """
        # A list of mazes is a session with barrier changes. The agent starts on
        # the first maze (its graph and priors are built from this one), and learn
        # swaps in the later ones. A list of ints is a single maze (barrier hexes).
        if isinstance(maze, (list, tuple)) and not all(
            isinstance(hex, (int, np.integer)) for hex in maze
        ):
            maze = maze[0]

        self.graph = maze_to_graph(maze)
        
        # A learner with no rules just holds its priors and never updates them
        self.rules = [] if rules is None else rules
        self.gamma = gamma
        self.beta = beta
        self.directional_states = directional_states
        self.goal_conditioned_states = goal_conditioned_states
        self.priors = priors
        
        # Reward probabilities and no backtrack are used when simulating only
        self.reward_probs = {} if reward_probs is None else {i + 1: reward_probs[i] for i in range(3)}
        self.no_backtrack = no_backtrack
        self.retrieval = LocalRetrieval() if retrieval is None else retrieval
        self.sweep_window = sweep_window
        # Each learner gets its own copy of its choice rules, since they remember what the
        # rat did (so two learners built from the same rules don't share a memory)
        self.choice_rules = [copy.deepcopy(rule) for rule in choice_rules or []]
        self.da_intercept = da_intercept
        self.da_slope = da_slope
        self.da_sd = da_sd

        for key, value in rule_kwargs.items():
            setattr(self, key, value)

        # Contexts: one value table per start port, or a single shared one.
        self.contexts = list(REWARD_PORTS) if goal_conditioned_states else [None]

        self.prior_table = None  # {context: {hex: value}} or None
        self._hex_distances = None
        self._choice_points = {}
        self._entry_directions = {}
        self._directions_from_rat = {}
        self.V = {}
        self.reset()

    #  Setup / priors

    def hex_distances(self):
        """
        Get the distance (in hexes) between every pair of open hexes in this maze.

        This is computed the first time it's needed and cached until the maze
        changes. SWRRule uses it to find which directions of travel through a
        replayed hex lead toward the port.

        Returns:
            pd.DataFrame: Distance matrix indexed by hex
        """
        if self._hex_distances is None:
            self._hex_distances = get_pairwise_distance_matrix(self.graph)
        return self._hex_distances

    def critical_choice_points(self, start_port=None):
        """
        Get the critical choice point(s) for this maze (cached per maze).

        Starting from a port, the critical choice point is where the shortest paths
        to the other two ports split, so it's the hex where (theoretically) the rat 
        commits to one port over the other.

        Parameters:
            start_port (int or str, optional): Which port the rat set out from
                (1/2/3 or A/B/C). None gives the choice points from every port

        Returns:
            set[int]: The hexes that are critical choice points
        """
        if start_port not in self._choice_points:
            self._choice_points[start_port] = get_critical_choice_points(self.graph, start_port)
        return self._choice_points[start_port]

    def all_states(self, graph=None):
        """
        Get every state this learner has a value for.

        For a non-directional learner (one value per hex), this is each open hex.
        For a directional learner (states are directed edges), this is each way
        of arriving at a hex, plus the starting state for each hex, (None, hex).

        Args:
            graph (nx.Graph, optional): The maze to get states for (defaults to the
                learner's current maze)

        Returns:
            list: Every state in this learner's representation
        """
        graph = self.graph if graph is None else graph
        if not self.directional_states:
            return list(graph.nodes())

        # The starting state of a trip (before the rat has moved)
        states = [(None, hex) for hex in graph.nodes()]

        # Every way of arriving at each hex from one of its neighbors
        states += [
            (prev, cur) for cur in graph.nodes() for prev in graph.neighbors(cur)
        ]
        return states

    def reset(self):
        """Clear all value tables and start every state at its prior value."""
        self.V = {context: {} for context in self.contexts}
        self.build_prior_table(self.priors)

        # No trials yet, so nothing has been replayed
        self.replayed_hexes_this_trial = []

        # Initialize every state to its prior (0 if no priors were given)
        for context in self.contexts:
            for state in self.all_states():
                self.V[context][state] = self.prior_for_state(context, state)
        # Only the session's very first trial may lack a real start port.
        self._is_first_trial = True

        for rule in self.rules + self.choice_rules:
            rule.on_reset(self)

    def build_prior_table(self, priors):
        """Get the starting value of every hex, as {context: {hex: prior value}} (or None if every hex starts at 0)."""
        # Every hex starts at 0, so the agent has learned nothing about the maze
        if priors is None:
            self.prior_table = None

        # Ports hexes start at 50% probability of reward, decaying with (empty maze)
        # distance from the ports
        # IMO, this is closest to the "true" priors the rats have: they know where the
        # ports are and to expect reward at ports, but they don't yet know which ports 
        # are better or worse (all start at 50%) and which paths to take (value decays
        # using empty maze distances, because rats haven't seen where the paths and
        # dead ends are yet)
        elif priors == "uniform":
            self.prior_table = self.distance_priors([0.5, 0.5, 0.5])

        # Every hex starts at the same value, with no sense of where ports are
        # This matches Tim's paper (all states initialized to 0.2)
        # Every hex in the empty maze gets a prior, so if a barrier change opens
        # up a new hex later, that hex has a prior too
        elif isinstance(priors, tuple) and len(priors) == 2 and priors[0] == "flat":
            value = priors[1]
            self.prior_table = {
                context: {state: value for state in self.all_states(create_empty_hex_maze())}
                for context in self.contexts
            }

        # Port hexes start at given probabilities of reward, decaying with (empty maze)
        # distance from the ports. We don't really use this one (the rats should not have
        # prior knowledge of what ports are more rewarding) but it is sometimes useful for
        # simulate mode (starting with well-learned values and seeing how long it takes to
        # update them after a probability shift)
        elif isinstance(priors, (list, tuple)) and len(priors) == 3:
            self.prior_table = self.distance_priors(list(priors))
        else:
            raise ValueError(
                f"priors must be None, 'uniform', ('flat', value), or [p1, p2, p3], got {priors!r}"
            )

    def distance_priors(self, port_values):
        """
        Get priors for each context that decay with distance from the ports.

        For each context, value(state) = max over that context's goal ports of
        port_value[goal] * gamma^(distance from the state's hex to goal), using the empty
        maze for distances. A context's goals are all ports except its key (the start
        port); a non-goal-conditioned (None) context uses all three ports as goals.

        For a directional state (prev_hex, cur_hex), only the goals this move gets closer
        to count (so heading away from a port doesn't get that port's value). A starting
        state (None, hex) counts every goal.
        """
        # Use distances in the empty maze (no barriers), so these priors reflect
        # what the rat knows about the task in general (e.g. reward ports are at
        # the 3 corners) before it learns which paths are open in this maze
        empty_maze = create_empty_hex_maze()
        port_value = {i + 1: port_values[i] for i in range(3)}
        distance = {
            hex: {port: get_safe_hex_distance(empty_maze, start_hex=hex, target_hex=port) for port in REWARD_PORTS}
            for hex in empty_maze.nodes()
        }

        table = {}
        for context in self.contexts:
            # Context is the start port for the trial, because the rat cannot get
            # reward at the port it just visited, so the other two ports are the
            # only valid goals.
            # A learner keeping a single shared table (context=None) counts all
            # three ports as potential goals.
            goals = [port for port in REWARD_PORTS if port != context]
            table[context] = {}

            # Every state in the empty maze gets a prior, so if a barrier change
            # opens up a new hex later, its states have a prior too
            for state in self.all_states(empty_maze):
                prev, hex = state if self.directional_states else (None, state)
                # The prior for a port hex is the expected p(reward) at that port
                if hex in goals:
                    table[context][state] = port_value[hex]
                    continue
                # Only count the goals this move gets closer to (every goal for a starting state)
                state_goals = [goal for goal in goals if prev is None or distance[hex][goal] < distance[prev][goal]]
                # Every other state gets the value of the best port it's heading to,
                # discounted by how many hexes away that port is:
                #     prior(state) = max over goals of  p(goal) * gamma ^ distance(hex, goal)
                table[context][state] = max(
                    port_value[goal] * self.gamma ** distance[hex][goal] for goal in state_goals
                )
        return table

    def prior_for_state(self, context, state):
        """Get the prior value of a state in a context (0 if there are no priors)."""
        if self.prior_table is None:
            return 0.0
        return self.prior_table[context][state]

    def set_graph(self, new_maze):
        """
        Swap in a new maze (e.g. after a barrier change). The maze can be in any valid
        format (barrier set, string, networkx graph, etc.), and gets converted with
        maze_to_graph. States the new maze no longer has are dropped from V,
        states it opens up are added at their prior value, and each rule drops
        what it has learned about the removed states too (see
        UpdateRule.on_maze_changed).
        
        TODO: How do we want to deal with the values of newly open states
        (on barrier change)? Currently they are set to whatever the prior would
        have been. 
        """
        self.graph = maze_to_graph(new_maze)

        # Clear the cached distances and choice points (they were for the old maze)
        self._hex_distances = None
        self._choice_points = {}
        self._entry_directions = {}
        self._directions_from_rat = {}

        # Get the states that exist in the new maze. Drop values for hexes that
        # are now barriers (so if that hex opens up again later, the agent has to
        # learn it from scratch), and start newly opened hexes at their prior
        # (same as they would be at the start of a session).
        valid = set(self.all_states())
        for context in self.contexts:
            for state in list(self.V[context]):
                if state not in valid:
                    del self.V[context][state]
            for state in valid:
                if state not in self.V[context]:
                    self.V[context][state] = self.prior_for_state(context, state)

        # Let each rule drop whatever it learned about those hexes too
        for rule in self.rules:
            rule.on_maze_changed(self)

    #  State helpers

    def context_for_port(self, start_port):
        """Get which value table a trial starting at start_port uses."""
        return start_port if self.goal_conditioned_states else None

    def state_key(self, prev_hex, cur_hex):
        """Get the state for arriving at `cur_hex` from `prev_hex` (None at the start of a trial)."""
        return (prev_hex, cur_hex) if self.directional_states else cur_hex

    def hex_of_state(self, state):
        """Get the hex a state is in."""
        return state[1] if self.directional_states else state

    def format_state(self, state):
        """Get a readable label for a state, e.g. '48→43', 'start→43' or '43'."""
        if self.directional_states:
            prev, cur = state
            return f"{prev if prev is not None else 'start'}→{cur}"
        return str(state)

    #  Rule-driven learning

    def maze_schedule(self, trajectories, mazes=None, trials_per_block=None):
        """
        Get which maze each trial is run on, as a list with one entry per trial.

        Only the trial where a barrier change happens has a maze. Every other
        trial is None (meaning keep using the current maze).

        Parameters:
            trajectories (list of list of int): The session's trials
            mazes (list): The maze for each block of trials, in order
            trials_per_block (list of int): How many trials are run on each maze

        Returns:
            list: One entry per trial, with a maze on the first trial of each block 
                and None elsewhere
        """
        schedule = [None] * len(trajectories)
        if mazes is None:
            return schedule

        trial = 0
        for maze, block_length in zip(mazes, trials_per_block):
            schedule[trial] = maze
            trial += block_length
        return schedule

    #  One trial, step by step
    #
    # Each trial is learned in order: start_trial before the first move,
    # learn_step after each hex-to-hex move, and end_trial once the rat reaches the
    # port. Anything that makes or scores a choice reads values between these calls,
    # so every choice uses the values as they were at that moment in the trial.

    def start_trial(self, context, replayed_hexes=None):
        """
        Set up every rule for a new trial.

        Parameters:
            context (int or None): The value table this trial updates (the port
                the trial started from, or None for a single shared table)
            replayed_hexes (list[int]): The hexes replayed during this trial's
                sharp-wave ripples (used by SWRRule)
        """
        # Store what was replayed this trial (SWRRule reads this when the rat
        # reaches the port)
        self.replayed_hexes_this_trial = replayed_hexes or []

        # Let each rule clear whatever it accumulates within a trial
        for rule in self.rules:
            rule.on_trial_start(self, context)

    def is_possible_step(self, prev_hex, cur_hex, next_hex):
        """
        Check if a hex-to-hex move from the data is possible in this maze.

        A move through a barrier, or between two hexes that aren't neighbors,
        is a position tracking error. We warn about it and skip it for both
        learning and scoring.

        Parameters:
            prev_hex (int or None): The hex the rat arrived at cur_hex from, or None
                on a trial's first step
            cur_hex (int): The hex the rat is leaving
            next_hex (int): The hex the rat is entering

        Returns:
            bool: True if the move is possible
        """
        # A hex that is a barrier in this maze cannot have been run through,
        # so it is a position tracking error (or a trial run against the wrong maze!)
        if cur_hex not in self.graph or next_hex not in self.graph:
            missing = [hex for hex in (cur_hex, next_hex) if hex not in self.graph]
            warnings.warn(
                f"hex {missing} is a barrier in this maze! "
                f"This is likely a position tracking error. Skipping this step."
            )
            return False

        # A move between two hexes that aren't neighbors can't have happened,
        # so it is a position tracking error
        if not self.graph.has_edge(cur_hex, next_hex):
            warnings.warn(
                f"at hex {cur_hex}, next_hex={next_hex} is not a "
                f"graph neighbor ({sorted(self.graph.neighbors(cur_hex))})! "
                f"This is likely a position tracking error. Skipping this step."
            )
            return False

        # A directional state also includes the hex the rat came from, so if
        # the move into cur_hex was a tracking error, there's no valid state to update
        if self.directional_states and prev_hex is not None and not self.graph.has_edge(prev_hex, cur_hex):
            warnings.warn(
                f"arrived at hex {cur_hex} from hex {prev_hex}, which is not "
                f"a graph neighbor. This is likely a position tracking error. "
                f"Skipping this step."
            )
            return False
        return True

    def learn_step(self, prev_hex, cur_hex, next_hex, context, reward=None):
        """
        Update values for one hex-to-hex move, with every active rule.

        Parameters:
            prev_hex (int or None): The hex the rat arrived at cur_hex from, or None
                on a trial's first step
            cur_hex (int): The hex the rat is leaving
            next_hex (int): The hex the rat is entering
            context (int or None): The value table to update
            reward (float or None): The reward delivered, given only on the move
                that arrives at the reward port. None on every other move

        Returns:
            list[UpdateEvent]: The updates this move caused, across every rule
        """
        # Get the states being left and entered (hexes for a non-directional
        # learner, directed edges for a directional one)
        state = self.state_key(prev_hex, cur_hex)
        next_state = self.state_key(cur_hex, next_hex)

        # Reward is only given on the move into the reward port
        is_terminal = reward is not None

        # Every rule sees every transition, so multiple rules can learn
        # from the same step
        events = []
        for rule in self.rules:
            events += rule.on_step(
                self, context, state, next_state, reward if is_terminal else 0.0, is_terminal
            )
        # Let the choice rules see the move too (e.g. to remember the turn the rat made here)
        for rule in self.choice_rules:
            rule.on_step(self, context, state, next_state)
        return events

    def end_trial(self, path, reward, context):
        """
        Let every rule learn from the whole trial, once the rat reaches the port.

        Parameters:
            path (list[int]): The hexes the rat ran this trial, ending at the port
            reward (float): The reward delivered at that port
            context (int or None): The value table to update

        Returns:
            list[UpdateEvent]: The updates made at the port, across every rule
        """
        # Rules that learn from the whole trial (e.g. SWR replay or the
        # model-based update) update once the rat has reached the port
        events = []
        for rule in self.rules:
            events += rule.on_trial_end(self, path, reward, context)
        return events

    def record_events(self, history, path, step_index, events):
        """
        Add one snapshot per update to `history`, with its UpdateEvent stored
        under "event". This way, if there are multiple updates on the same step
        (e.g. two rules, or TD(lambda)'s step update followed by its reward update),
        each one gets its own animation frame and description. All snapshots from
        the same step show the maze after all of that step's updates.

        Parameters:
            history (list): The snapshots so far, added to in place
            path (list[int]): The trial's path, at least up to the rat's hex
            step_index (int): Where along the path the rat is (see snapshot)
            events (list[UpdateEvent]): The updates to record
        """
        # The snapshot before a trial's first move has no event (None)
        for event in events:
            snap = self.snapshot(path, step_index)
            snap["event"] = event
            history.append(snap)

    def learn_path(self, path, reward, context, replayed_hexes=None, record=False,
                   before_step=None):
        """
        Learn from one trial's path, updating values after each move (in the order
        the rat ran them). Reward is delivered at the end of the path (path[-1]).

        Parameters:
            path (list[int]): The hexes the rat ran this trial, in order, ending
                at the reward port
            reward (float): The reward delivered at that port
            context (int or None): The value table to update (the port the trial
                started from, or None for a single shared table)
            replayed_hexes (list[int]): The hexes replayed during this trial's
                sharp-wave ripples (used by SWRRule)
            record (bool): If True, save a snapshot of the maze's values after every
                update, for animating learning (see record_events). The first
                snapshot is the maze before the trial, with "event" None
            before_step (callable, optional): Called as before_step(step) right
                before learning from the move from path[step] to path[step + 1]
                (for every valid move). This is where we score a choice, using
                the values from when the rat made it

        Returns:
            list or None: One snapshot per update when record=True
        """
        self.start_trial(context, replayed_hexes)

        history = []
        if record:
            # Snapshot of the maze before this trial changed anything
            self.record_events(history, path, 0, [None])

        # Step through the trial one hex-to-hex transition at a time, in the order
        # the rat ran them, so values change exactly as they would have in the session
        for step in range(len(path) - 1):
            # The previous hex (needed for directional states).
            # There is no previous hex on the first step.
            prev_hex = path[step - 1] if step > 0 else None
            cur_hex, next_hex = path[step], path[step + 1]

            # Warn about and skip tracking errors
            if not self.is_possible_step(prev_hex, cur_hex, next_hex):
                continue

            # Values haven't been updated for this move yet, so they are the
            # values the rat had when it made this move
            if before_step is not None:
                before_step(step)

            # Reward is delivered on the move into the reward port
            is_terminal = step == len(path) - 2
            events = self.learn_step(
                prev_hex, cur_hex, next_hex, context, reward if is_terminal else None
            )
            if record:
                self.record_events(history, path, step + 1, events)

        events = self.end_trial(path, reward, context)
        if record:
            self.record_events(history, path, len(path) - 1, events)

        return history if record else None

    #  Learn from supplied trajectories

    def resolve_context(self, path):
        """
        Get which value table a trial uses, from where it starts (path[0]).

        With goal_conditioned_states=False there is a single shared table, so
        path[0] never needs to be a real port. With goal_conditioned_states=True,
        the context is path[0] if it's a reward port. If not, a placeholder
        is only allowed on the session's very first trial (which starts
        wherever the rat happened to be, before ever reaching a port): one
        of the other two ports, excluding the trip's end port (path[-1]).
        Any later trial without a real start port raises, since every trial
        after the first should start where the previous one ended.
        """
        is_first_trial = self._is_first_trial
        self._is_first_trial = False

        if not self.goal_conditioned_states:
            return None
        if path[0] in REWARD_PORTS:
            return path[0]
        if not is_first_trial:
            raise ValueError(
                f"path[0]={path[0]} is not a reward port, and this isn't the "
                f"session's first trial (a placeholder start port is only "
                f"allowed once). Check that trajectories are passed in "
                f"session order and that each trial's path starts where the "
                f"previous one ended."
            )
        placeholder = next(port for port in REWARD_PORTS if port != path[-1])
        warnings.warn(
            f"path[0]={path[0]} is not a reward port on the session's first "
            f"trial; using placeholder start port {placeholder}."
        )
        return placeholder

    def learn(self, trajectories, rewards, replayed_hexes=None, mazes=None,
              trials_per_block=None, record=None):
        """
        Learn from a list of recorded trajectories (e.g. the rat's hex paths).

        Parameters:
            trajectories (list of list of int): Hex path for each trial [s0, s1, ...,
                s_terminal]. The first and last hex of each trial should be a reward port
                (except for the very first trial, which is allowed to not start at a port)
            rewards (list of float): Reward for each trajectory.
            replayed_hexes (list[list[int]], optional): The hexes replayed on each
                trial, one list per trial, in the same order as `trajectories`. Used
                by SWRRule
            mazes (list, optional): The maze for each block of trials, for a session
                with barrier changes. Learned values carry over across a change: hexes
                that become barriers are dropped, and newly opened hexes start at
                their prior
            trials_per_block (list of int, optional): How many trials are run on each
                maze in `mazes`
            record ({None, "trial", "step"}, optional): Snapshot granularity to return.
                Each snapshot is the same shape as snapshot(); collapse one with
                snapshot_values()
                - None (default): no return value, just runs the updates
                - "trial": one snapshot per trial, taken after that trial's last event
                - "step": every event's snapshot, across every trial

        Returns:
            None, or a list of snapshots, depending on `record`.
        """
        if record not in (None, "trial", "step"):
            raise ValueError(f"record must be None, 'trial', or 'step', got {record!r}")

        # If no replay is given, no hexes are replayed on any trial
        if replayed_hexes is None:
            replayed_hexes = [[] for _ in trajectories]

        maze_schedule = self.maze_schedule(trajectories, mazes, trials_per_block)

        history = []
        for path, reward, trial_replay, trial_maze in zip(
            trajectories, rewards, replayed_hexes, maze_schedule
        ):
            # If there's a barrier change, swap in the new maze before learning this trial
            if trial_maze is not None:
                self.set_graph(trial_maze)

            if len(path) < 2:
                continue
            trial_history = self.learn_path(
                path, reward, self.resolve_context(path), trial_replay, record=bool(record)
            )
            if record == "step":
                history.extend(trial_history)
            elif record == "trial":
                history.append(trial_history[-1])

        return history if record else None

    #  Reading values along a timeseries

    def value_timeseries(self, trajectories, rewards, sampled_hexes, represented_hexes=None,
                         replayed_hexes=None, mazes=None, trials_per_block=None):
        """
        Get the value of the rat's current hex, and of the hex it is representing,
        at every sample of a timeseries.

        This steps through the session exactly like `learn` does, and gets values for
        every sample of a finer-grained timeseries: `sampled_hexes[trial][i]` is the
        hex the rat was in at sample i of that trial, and `represented_hexes[trial][i]`
        is the hex it was representing at that sample. Both are read from the values
        while the rat was in that hex of its path, including any updates from earlier in
        this trial (the same values a choice made there would use), so they can be
        compared directly. Note a hex's value then jumps when the rat leaves it (bc of
        that step's own update), which doesn't tell us anything about where the rat went.

        For a directional learner, each hex is read from the rat's point of view where it
        is at that sample, the way it was last seen ahead of the rat (see
        directions_from_rat). This is the same way a choice reads the hexes the rat
        represented (see sweeps_along_move), so V(represented) here is the same value a
        choice would use for that hex.

        Parameters:
            trajectories (list of list of int): Hex path for each trial (see learn)
            rewards (list of float): Reward for each trial
            sampled_hexes (list[list[int]]): The hex the rat was in at each sample of
                each trial, one list per trial, in the same order as `trajectories`
            represented_hexes (list[list[int]], optional): The hex the rat was
                representing at each sample, one list per trial, each the same length
                as that trial's `sampled_hexes`. A sample with nothing decoded is None
            replayed_hexes (list[list[int]], optional): The hexes replayed on each
                trial (see learn)
            mazes (list, optional): The maze for each block of trials, for a session
                with barrier changes (see learn)
            trials_per_block (list of int, optional): How many trials are run on each maze

        Returns:
            pd.DataFrame: One row per sample, with columns for the trial, the sample's
                index within that trial, the step along the path, the hex the rat was
                in and its value, and the hex it was representing and its value.
                Barrier hexes have no value, so their value is nan
        """
        # If no replay is given, no hexes are replayed on any trial. If no
        # represented hexes are given, the rat represents nothing on any sample
        if replayed_hexes is None:
            replayed_hexes = [[] for _ in trajectories]
        if represented_hexes is None:
            represented_hexes = [None for _ in trajectories]

        maze_schedule = self.maze_schedule(trajectories, mazes, trials_per_block)

        rows = []
        for trial, (path, reward, samples, represented, trial_replay, trial_maze) in enumerate(zip(
            trajectories, rewards, sampled_hexes, represented_hexes, replayed_hexes, maze_schedule
        )):
            # If there's a barrier change, swap in the new maze before this trial
            if trial_maze is not None:
                self.set_graph(trial_maze)

            if len(path) < 2:
                continue

            context = self.resolve_context(path)

            # Get how far along the path the rat was at each sample. The trajectory
            # is just the samples with consecutive repeats removed, so the rat takes
            # a step whenever a sample moves on to the next hex in the path. A sample
            # that doesn't match the current hex or the next one is a tracking error,
            # so it stays on the current step.
            steps, step = [], 0
            for hex in samples:
                if step + 1 < len(path) and hex == path[step + 1]:
                    step += 1
                steps.append(step)

            if represented is None:
                represented = [None] * len(samples)

            # Get the values while the rat was on each hex of the path (the last
            # snapshot from when it arrived there). If no rule changed anything
            # on a step, use the values from the step before
            history = self.learn_path(path, reward, context, trial_replay, record=True)
            table_at_step = {snap["step"]: snap["values"][context] for snap in history}
            table_for_step, table = [], history[0]["values"][context]
            for step in range(len(path)):
                table = table_at_step.get(step, table)
                table_for_step.append(table)

            for sample, (hex, represented_hex, step) in enumerate(zip(samples, represented, steps)):
                table = table_for_step[step]
                rows.append({
                    "trial": trial,
                    "sample": sample,
                    "step": step,
                    "hex": hex,
                    "value": table.get(hex, float("nan")),
                    "represented_hex": represented_hex,
                    "represented_value": table.get(represented_hex, float("nan")),
                })

        # Make the hex columns nullable ints (samples with nothing decoded have
        # represented_hex None, which would otherwise make the column floats)
        return pd.DataFrame(rows).astype({"hex": "Int64", "represented_hex": "Int64"})

    #  Fitting to observed choices

    def junction_candidates(self, cur_hex, entry_hex):
        """
        The two non-backward neighbors at cur_hex if it's a 3-way junction 
        (aka a hex with 3 neighbors: back, left, and right).
        If the hex is a hex on a straight path, this returns None. 
        
        entry_hex (the hex arrived from, or None at a trial's first hex) is 
        excluded as a candidate because we assume the rat is making a left/right
        choice between the 2 forward options. See choice_nll for details.
        """
        all_neighbors = list(self.graph.neighbors(cur_hex))
        if len(all_neighbors) != 3:
            return None
        # A trial that starts on a junction (only possible for the session's first
        # trial) has no way back, so all three neighbors are candidates
        return [n for n in all_neighbors if n != entry_hex]

    def junction_choice_info(self, path, next_hex, context, sweeps=None):
        """
        Get the left/right choice the rat made at a junction on this step (scored the
        same way as choice_nll with score_at="junctions"), when it has run `path` so far
        this trial (so it's at path[-1], having come from path[-2]) and next moved to
        next_hex.

        Returns None if path[-1] isn't a real 3-way junction, or next_hex is
        path[-2], meaning the rat backtracked. (This is valid, just not a binary
        left/right choice, so we follow Tim's paper in not scoring it).
        Also returns None if next_hex isn't one of the junction candidates at all,
        which is a position tracking error.
        Otherwise returns:
        {"candidates": [hexA, hexB],
        "values": {hex: the value the retrieval rule gave that move},
        "credited": {hex: the swept hex its value came from},
        "probabilities": {hex: p},
        "choice": next_hex,
        "probability": p_choice}.
        """
        cur_hex, entry_hex = path[-1], (path[-2] if len(path) > 1 else None)
        candidates = self.junction_candidates(cur_hex, entry_hex)
        if candidates is None or next_hex == entry_hex or next_hex not in candidates:
            return None
        probabilities = self.softmax_probabilities(path, candidates, context, sweeps)
        probability_by_neighbor = dict(zip(candidates, probabilities.tolist()))

        # The values the agent compared to get the probabilities (if the rat swept
        # down one of these ways, this is the value from the sweep)
        values = dict(zip(
            candidates, self.retrieval.action_values(self, path, candidates, context, sweeps)
        ))

        # The swept hex each value came from (only for moves where the retrieval
        # rule used a sweep, see RetrievalRule.credited_hexes)
        credited = self.retrieval.credited_hexes(self, path, candidates, context, sweeps)
        return {
            "candidates": candidates,
            "values": values,
            "credited": credited,
            "probabilities": probability_by_neighbor,
            "choice": next_hex,
            "probability": probability_by_neighbor[next_hex],
        }

    def choice_nll(self, trajectories, rewards, replayed_hexes=None, swept_hexes=None,
                   mazes=None, trials_per_block=None, record=False, score_at="steps"):
        """
        Get the negative log-likelihood of the rat's hex-to-hex choices, using this
        learner's current parameters.

        Steps through each trajectory move by move. Each move is scored by the
        softmax probability of the hex the rat actually stepped to (using the
        current values), and then learned from, so every later choice (including
        later in the same trial) is scored using the updated values.

        Parameters:
            trajectories (list of list of int): Hex path for each trial [s0, s1, ...,
                s_terminal]. The first and last hex of each trial should be a reward port
                (except for the very first trial, which is allowed to not start at a port)
            rewards (list of float): Reward for each trajectory.
            replayed_hexes (list[list[int]], optional): The hexes replayed on each
                trial, one list per trial, in the same order as `trajectories`. Used
                by SWRRule
            swept_hexes (list[list[list[list[int]]]], optional): The sweeps the rat made
                at each point along each trial: one entry per hex of that trial's path,
                with the sweeps made while the rat was at that hex, each a list of hexes
                in the order they were represented (or a single list of represented
                hexes, see RetrievalRule). Used by retrieval rules that use sweeps
            mazes (list, optional): The maze for each block of trials, for a session with
                barrier changes (see learn)
            trials_per_block (list of int, optional): How many trials are run on each maze
            record (bool, optional): If True, also return a list of per-choice records, one
                per scored hex-to-hex move, in trajectory order: {"trial": index into
                trajectories/rewards, "entry": prev_hex (None at a trial's first step),
                "hex": cur_hex, "choice": next_hex, "probability": p_choice,
                "probabilities": {neighbor: prob, ...}}.
            score_at ({"steps", "junctions", "choice_points"}): Which of the rat's moves
                are scored (from every move, to only the moves that decide the trial)
                - "steps" (default): every step, against ALL of cur_hex's graph
                  neighbors, backward included
                - "junctions": only real binary choices, meaning steps where the rat is at
                  a 3-way junction (cur_hex has exactly 3 graph neighbors) and leaves
                  through one of the two forward neighbors (left/right). Junctions where
                  the rat backtracked, and all non-junction steps, are skipped
                - "choice_points": only the binary choices at the critical choice point for
                  the port the rat started from (see critical_choice_points), which is the
                  hex where the paths to the other two ports split. Junctions where the
                  paths reconnect are skipped

        Returns:
            float, or (float, list of dict) if record=True: Total negative log-likelihood of
                the scored hex choices, and (if record=True) the per-choice records.
        """
        # If no replay is given, no hexes are replayed on any trial
        if replayed_hexes is None:
            replayed_hexes = [[] for _ in trajectories]

        # If no sweeps are given, the rat doesn't represent anything beyond its current location
        if swept_hexes is None:
            swept_hexes = [None] * len(trajectories)
        # Add what the rat represented on the way to each hex (see sweep_window)
        elif self.sweep_window is not None:
            swept_hexes = pool_sweeps(swept_hexes, self.sweep_window)

        maze_schedule = self.maze_schedule(trajectories, mazes, trials_per_block)

        # -log p(choice) for every scored choice, summed at the end
        neg_log_likelihoods = []
        choices = [] if record else None
        for trial_index, (path, reward, trial_replay, trial_sweeps, trial_maze) in enumerate(
            zip(trajectories, rewards, replayed_hexes, swept_hexes, maze_schedule)
        ):
            # If there's a barrier change, swap in the new maze before scoring this trial
            if trial_maze is not None:
                self.set_graph(trial_maze)

            if len(path) < 2:
                continue
            context = self.resolve_context(path)

            # For score_at="choice_points", get the critical choice point(s) for the port
            # this trial started from. If the trial doesn't start at a port (only possible
            # for the session's first trial), use the choice points from every port
            choice_points = self.critical_choice_points(
                path[0] if path[0] in REWARD_PORTS else None
            ) if score_at == "choice_points" else set()

            def score_choice(step):
                """Score the move from path[step] to path[step + 1], using the values
                from when the rat made it. Tracking errors are already skipped before
                this is called (see learn_path)."""
                cur_hex, next_hex = path[step], path[step + 1]
                entry_hex = path[step - 1] if step > 0 else None

                if score_at in ("junctions", "choice_points"):
                    if score_at == "choice_points" and cur_hex not in choice_points:
                        return  # a junction that is not a critical choice point (outside this analysis)

                    candidates = self.junction_candidates(cur_hex, entry_hex)
                    if candidates is None:
                        return  # not a junction (outside this analysis)
                    if next_hex == entry_hex:
                        return  # backtracked at the junction (valid, just not a binary L/R choice)
                elif score_at == "steps":
                    candidates = list(self.graph.neighbors(cur_hex))
                else:
                    raise ValueError(
                        f'score_at must be "steps", "junctions" or "choice_points", got {score_at!r}'
                    )

                # What the rat was representing while at this hex
                step_sweeps = trial_sweeps[step] if trial_sweeps is not None else None
                probabilities = self.softmax_probabilities(
                    path[: step + 1], candidates, context, step_sweeps
                )
                probability_by_neighbor = dict(zip(candidates, probabilities.tolist()))
                p_choice = probability_by_neighbor[next_hex]

                # Floor the probability at 1e-10 so a probability of 0 doesn't
                # make the NLL infinite
                neg_log_likelihoods.append(-np.log(max(p_choice, 1e-10)))
                if record:
                    choices.append({
                        "trial": trial_index,
                        "entry": entry_hex,
                        "hex": cur_hex,
                        "choice": next_hex,
                        "probability": p_choice,
                        "probabilities": probability_by_neighbor,
                    })

            # Score each choice right before that move updates the values, so it's
            # scored using what the rat had learned up to that point
            self.learn_path(path, reward, context, trial_replay, before_step=score_choice)

        total = float(np.sum(neg_log_likelihoods))
        return (total, choices) if record else total

    def dopamine_values(self, trajectories, rewards, replayed_hexes=None, mazes=None, trials_per_block=None):
        """
        Get the value of the state the rat is in at each hex of each trial, from when it
        was there (learning from each move as we go, like choice_nll).

        Each value is read right before the rat leaves that hex, so before the move out of
        it updates anything. The trial's last hex (the port it ran to) has no move out of
        it, so it gets NaN, and so does any hex skipped as a tracking error.

        Parameters:
            trajectories, rewards, replayed_hexes, mazes, trials_per_block: The session (see
                choice_nll)

        Returns:
            list[list[float]]: For each trial, one value per hex of its path
        """
        # If no replay is given, no hexes are replayed on any trial
        if replayed_hexes is None:
            replayed_hexes = [[] for _ in trajectories]
        maze_schedule = self.maze_schedule(trajectories, mazes, trials_per_block)

        values = []
        for path, reward, trial_replay, trial_maze in zip(trajectories, rewards, replayed_hexes, maze_schedule):
            # If there's a barrier change, swap in the new maze before this trial
            if trial_maze is not None:
                self.set_graph(trial_maze)

            trial_values = [np.nan] * len(path)
            values.append(trial_values)
            if len(path) < 2:
                continue
            context = self.resolve_context(path)

            def read_value(step):
                """Get the value of the state the rat is in at path[step], before it leaves."""
                prev_hex = path[step - 1] if step > 0 else None
                trial_values[step] = self.V[context][self.state_key(prev_hex, path[step])]

            self.learn_path(path, reward, context, trial_replay, before_step=read_value)
        return values

    def dopamine_nll(self, trajectories, rewards, dopamine, replayed_hexes=None, mazes=None,
                     trials_per_block=None, record=False):
        """
        Get the negative log-likelihood of the rat's dopamine, using this learner's current
        parameters (like Krausz et al. 2023's dopamine regression).

        The dopamine at each hex is modeled as a linear function of the value of the state
        the rat is in there (see dopamine_values), plus normally distributed noise:

            DA = da_intercept + da_slope * V(state) + noise,   noise ~ Normal(0, da_sd^2)

        Only hexes with both a dopamine value and a model value are scored, so set the
        dopamine to NaN at any hex to leave out (e.g. the ports). To fit one group
        distribution of da_intercept and da_slope across sessions, the dopamine should be
        in the same units in every session (e.g. z-scored within each session).

        Parameters:
            trajectories, rewards, replayed_hexes, mazes, trials_per_block: The session (see
                choice_nll)
            dopamine (list of list of float): The dopamine at each hex of each trial, one
                list per trial with one value per hex of its path (NaN to leave a hex out)
            record (bool): If True, also return a list of per-hex records, one per scored
                hex, in trajectory order: {"trial": index into trajectories, "step": index
                into the trial's path, "hex", "value": V(state), "dopamine", "predicted":
                da_intercept + da_slope * value}

        Returns:
            float, or (float, list of dict) if record=True: Total negative log-likelihood of
                the scored hexes' dopamine, and (if record=True) the per-hex records
        """
        values = self.dopamine_values(trajectories, rewards, replayed_hexes, mazes, trials_per_block)
        value = np.concatenate([np.asarray(trial_values, dtype=float) for trial_values in values])
        measured = np.concatenate([np.asarray(trial_dopamine, dtype=float) for trial_dopamine in dopamine])

        # Score the hexes with both a dopamine value and a model value
        scored = np.isfinite(value) & np.isfinite(measured)
        predicted = self.da_intercept + self.da_slope * value[scored]
        residuals = measured[scored] - predicted
        # -log of the normal density of each residual, summed
        total = float(
            scored.sum() / 2 * np.log(2 * np.pi * self.da_sd**2) + np.sum(residuals**2) / (2 * self.da_sd**2)
        )
        if not record:
            return total

        # Which trial and step of its path each hex is, in the same order as value
        positions = [(trial, step) for trial, path in enumerate(trajectories) for step in range(len(path))]
        hexes = [
            {"trial": trial, "step": step, "hex": trajectories[trial][step], "value": value[index],
             "dopamine": measured[index], "predicted": self.da_intercept + self.da_slope * value[index]}
            for index, (trial, step) in enumerate(positions) if scored[index]
        ]
        return total, hexes

    @classmethod
    def fit_choices(cls, maze, trajectories, rewards, reward_probs=None, replayed_hexes=None,
                    swept_hexes=None, mazes=None, trials_per_block=None, rules=None,
                    score_at="steps", n_starts=8, seed=0, max_workers=None, **kwargs):
        """
        Fit the parameters that make the rat's hex-to-hex choices most likely.

        We fit from n_starts starting points in parallel and keep the best fit, with each
        parameter fit as an unbounded number (see fit_from_starts). Warnings from the data
        are hidden while fitting, and shown once when we score the best fit.

        Every learner fits gamma and beta (inverse temperature), plus the parameters its
        update rules read (each rule lists them in its FIT_PARAMS, e.g. alpha and lam for
        a TDLambdaRule). To fix a parameter instead of fitting it, pass its value (e.g.
        lam=0.0 for TD(0)).

        Parameters:
            maze (see __init__.):
            trajectories (list of list of int):
            rewards (list of float):
            reward_probs (see __init__.):
            replayed_hexes (list[list[int]], optional): The hexes replayed on each
                trial, passed to choice_nll. Used by SWRRule
            swept_hexes (list[list[list[list[int]]]], optional): The sweeps the rat made
                at each point along each trial (see choice_nll), passed to choice_nll
            mazes (list, optional): The maze for each block of trials, for a session with
                barrier changes (see learn)
            trials_per_block (list of int, optional): How many trials are run on each maze
            rules (list of UpdateRule or None): The rules to fit with. None (default) uses
                the class's own rules (BaseHexLearner needs them passed). Each set of
                parameters we try gets a fresh copy, so nothing a rule learns (e.g.
                ModelBasedRule's T map) carries over between them.
            score_at ({"steps", "junctions", "choice_points"}): Which of the rat's moves
                are scored, passed to choice_nll.
            n_starts (int): How many starting points to fit from
            seed (int): Seed for the random starting points, so fits are reproducible
            max_workers (int or None): How many starting points to fit at once. None
                (default) uses one per core, and 1 fits them one at a time
            **kwargs: Values for parameters to fix instead of fit (e.g. lam=0.0, and None
                means fit it), and any other constructor arguments (e.g. directional_states,
                priors, retrieval).

        Returns:
            BaseHexLearner subclass instance: A new, untrained learner with the best-fit
                (and any fixed) parameters, with:
                - choice_nll_ : choice NLL at the best fit
                - choice_bic_ : BIC, counting only the fitted parameters and scored choices
                - choices_scored_ : how many of the rat's choices were scored
                - choice_result_ : the scipy OptimizeResult for the best starting point
                  (None if every parameter was fixed)
                - choice_results_ : the OptimizeResult for every starting point (to check
                  whether different starting points found different fits)
                - score_at_ : the score_at used to fit
        """
        fit_params, fixed, free_names, constructor_kwargs = cls._split_fit_kwargs(maze, rules, kwargs)
        fit = _ChoiceFit(
            cls, maze, reward_probs, rules, fixed, free_names, constructor_kwargs,
            data=dict(
                trajectories=trajectories, rewards=rewards, replayed_hexes=replayed_hexes,
                swept_hexes=swept_hexes, mazes=mazes, trials_per_block=trials_per_block,
            ),
            score_at=score_at,
        )

        if free_names:
            final_values, result, results = fit_from_starts(
                fit.nll,
                start_values=[fit_params[name][0] for name in free_names],
                kinds=[fit_params[name][1] for name in free_names],
                n_starts=n_starts, seed=seed, max_workers=max_workers,
            )
        else:
            # Nothing to fit (every parameter was fixed)
            results = []
            result = None
            final_values = []

        # Run choice_nll once more with record=True to get both the NLL and the number
        # of choices actually scored, which we need for BIC (scoring only junctions or
        # choice points scores way fewer choices than there are hex-to-hex steps).
        # Then throw that learner away and return a fresh, untrained learner with the
        # same parameters.
        nll, choices = fit.build(final_values).choice_nll(**fit.data, record=True, score_at=score_at)
        fitted = fit.build(final_values)
        fitted.choice_nll_ = nll
        n_choices = len(choices)
        fitted.choice_bic_ = bic(nll, len(free_names), n_choices)
        fitted.choices_scored_ = n_choices
        fitted.choice_result_ = result
        fitted.choice_results_ = results
        fitted.score_at_ = score_at
        return fitted

    @classmethod
    def _split_fit_kwargs(cls, maze, rules, kwargs, fit_to="choices"):
        """
        Sort the keyword arguments to a fit into parameters to fix, parameters to fit, and
        constructor arguments (see fit_choices). Fitting to "dopamine" instead of "choices"
        swaps beta (which only affects choices) for the dopamine regression's parameters.

        Returns:
            tuple: ({name: (first starting value, kind)} for every parameter this learner
                can fit, {name: value} for the parameters to fix, [names of the parameters
                to fit], {name: value} for the constructor arguments)
        """
        # Learner classes like KrauszDualLearner (and PersistenceLearner) set their own rules,
        # so build one to get them (BaseHexLearner needs the rules passed in)
        given = {name: value for name, value in kwargs.items() if value is not None}
        if rules is None:
            learner = cls(maze, **given)
            learner_rules, choice_rules = learner.rules, learner.choice_rules
        else:
            learner_rules, choice_rules = rules, list(kwargs.get("choice_rules") or [])

        # Get the parameters this learner can fit: every learner's, plus each update rule's
        # own, plus (fitting to choices) each choice rule's own
        fit_params = dict(cls.FIT_PARAMS)
        for rule in learner_rules:
            fit_params.update(rule.FIT_PARAMS)
        if fit_to == "choices":
            for rule in choice_rules:
                fit_params.update(rule.FIT_PARAMS)
        else:
            # beta and the choice rules only affect choices, not dopamine, so fit the
            # dopamine regression instead (PersistenceLearner has no beta to drop)
            fit_params.pop("beta", None)
            fit_params.update(cls.DOPAMINE_PARAMS)

        # A parameter passed with a value is fixed, and the rest are fit. Anything else
        # in kwargs is a constructor argument
        fixed = {name: value for name, value in given.items() if name in fit_params}
        free_names = [name for name in fit_params if name not in fixed]
        constructor_kwargs = {name: value for name, value in kwargs.items() if name not in fit_params}
        return fit_params, fixed, free_names, constructor_kwargs

    @classmethod
    def fit_choices_hierarchical(cls, sessions, rules=None, score_at="steps", covariates=None, groups=None,
                                 full_covariance=False, cross_validate=False, n_starts=8, seed=0, max_iterations=100,
                                 tolerance=1e-3, cross_validation_max_iterations=None,
                                 max_workers=None, checkpoint=None, verbose=False, **kwargs):
        """
        Fit the parameters that make the rat's hex-to-hex choices most likely, for many
        sessions at once, hierarchically (like the Daw lab's em package, see
        fitting/hierarchical.py).

        Each session gets its own parameters, but they're all drawn from one group
        distribution, which we fit too. So a parameter a session can't pin down on its
        own gets pulled toward what's typical across sessions, instead of running off
        to an extreme. Every session uses the same model: the same learner class, rules,
        fixed parameters, and constructor arguments.

        To let the group mean depend on things we know about each session (e.g. which rat
        it is, or whether it's a barrier change session), pass them as covariates.

        Parameters:
            sessions (dict): {session key: session}, where each session is a dict of what
                fit_choices takes for one session: maze, trajectories, and rewards, and
                optionally reward_probs, replayed_hexes, swept_hexes, mazes, and
                trials_per_block. The key can be anything (e.g. (rat, date))
            rules (list of UpdateRule or None): The rules to fit with (see fit_choices)
            score_at ({"steps", "junctions", "choice_points"}): Which of the rat's moves
                are scored (see choice_nll)
            covariates (pd.DataFrame, optional): Things we know about each session that
                the group mean can depend on, with one row per session (indexed by session
                key) and one column per covariate, e.g. a "rat" column to give each rat its
                own group mean (see fit_hierarchical). None (default) uses one group mean
                for every session
            groups (dict or pd.Series, optional): {session key: its group}, e.g. its rat, to
                give each group its own group distribution (its own group mean and spread,
                like Krausz et al. 2023 do for each rat, see fit_hierarchical). None (default)
                fits one group distribution for every session
            full_covariance (bool): If True, fit how the parameters covary across sessions
                too (this needs a lot of sessions). If False (default), each parameter has
                its own spread across sessions
            cross_validate (bool): If True, also get how well each session's choices are
                predicted by the group distribution fit without it, in held_out_nll
                (leave-one-session-out cross validation, like em's loocv, see
                fit_hierarchical). This refits once per session, so it takes longer
            n_starts (int): How many starting points to fit each session from on the first
                EM iteration (see fit_hierarchical)
            seed (int): Seed for the random starting points
            max_iterations (int): The most EM iterations to run
            tolerance (float): Stop once the group parameters change by less than this
                fraction between iterations (see fit_hierarchical)
            cross_validation_max_iterations (int or None): The most EM iterations to run for
                each cross validation refit (see fit_hierarchical). None (default) uses
                max_iterations
            max_workers (int or None): How many sessions to fit at once, one process each.
                None (default) uses one per core
            checkpoint (str, optional): A file to save the fit to after every EM iteration,
                so if it stops partway, running it again picks up where it left off (see
                fit_hierarchical)
            verbose (bool): If True, print the progress of each EM iteration
            **kwargs: Values for parameters to fix instead of fit (e.g. lam=0.0), and any
                other constructor arguments (e.g. directional_states), shared by every
                session (see fit_choices)

        Returns:
            HierarchicalFit: The group distribution (group_params()), each session's
                parameters (session_params()), the log marginal likelihood and iBIC (for
                comparing models, lower iBIC is better), and in learners, a new, untrained
                learner for each session with that session's parameters, with:
                - choice_nll_ : the session's choice NLL at its parameters
                - choices_scored_ : how many of the rat's choices were scored
                - score_at_ : the score_at used to fit
                With groups, {group: HierarchicalFit} instead, one for each group
        """
        # Every session fits the same parameters, so sort them out from the first session
        first_maze = next(iter(sessions.values()))["maze"]
        fit_params, fixed, free_names, constructor_kwargs = cls._split_fit_kwargs(first_maze, rules, kwargs)

        # Set up scoring each session
        fits = {}
        for key, session in sessions.items():
            fits[key] = _ChoiceFit(
                cls, session["maze"], session.get("reward_probs"), rules, fixed, free_names,
                constructor_kwargs,
                data={name: session.get(name) for name in [
                    "trajectories", "rewards", "replayed_hexes", "swept_hexes", "mazes", "trials_per_block",
                ]},
                score_at=score_at,
            )

        # Get how many choices each session scores. This doesn't depend on the parameters,
        # so score each session once at the starting values
        start_values = [fit_params[name][0] for name in free_names]
        n_choices = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for key, fit in fits.items():
                _, choices = fit.build(start_values).choice_nll(**fit.data, record=True, score_at=score_at)
                n_choices[key] = len(choices)

        result = fit_hierarchical(
            {key: fit.nll for key, fit in fits.items()},
            start_values=start_values,
            kinds=[fit_params[name][1] for name in free_names],
            param_names=free_names,
            covariates=covariates,
            groups=groups,
            full_covariance=full_covariance,
            cross_validate=cross_validate,
            n_starts=n_starts, seed=seed, max_iterations=max_iterations, tolerance=tolerance,
            cross_validation_max_iterations=cross_validation_max_iterations,
            max_workers=max_workers, checkpoint=checkpoint, verbose=verbose,
        )

        # Make a new, untrained learner for each session with that session's parameters
        # (in its group's fit, with groups)
        for group_result in ([result] if groups is None else result.values()):
            for key, values in group_result.session_values.items():
                learner = fits[key].build(values)
                learner.choice_nll_ = group_result.session_nll[key]
                learner.choices_scored_ = n_choices[key]
                learner.score_at_ = score_at
                group_result.learners[key] = learner
        return result

    @classmethod
    def fit_dopamine_hierarchical(cls, sessions, rules=None, covariates=None, groups=None, full_covariance=False,
                                  cross_validate=False, n_starts=8, seed=0, max_iterations=100, tolerance=1e-3,
                                  cross_validation_max_iterations=None,
                                  max_workers=None, checkpoint=None, verbose=False, **kwargs):
        """
        Fit the parameters that make the rat's dopamine most likely, for many sessions at
        once, hierarchically (like fit_choices_hierarchical, but fit to the dopamine at each
        hex instead of the choices, like Krausz et al. 2023's dopamine regression).

        Each session fits the learner's parameters (except beta, which only affects choices)
        plus the dopamine regression, DA = da_intercept + da_slope * V(state) + noise with sd
        da_sd (see dopamine_nll). These all get group distributions, the same as the
        learning parameters.

        Parameters:
            sessions (dict): {session key: session}, where each session is a dict with maze,
                trajectories, rewards, and dopamine (see dopamine_nll), and optionally
                reward_probs, replayed_hexes, mazes, and trials_per_block
            (the rest are the same as fit_choices_hierarchical, and **kwargs can also fix
            da_intercept, da_slope, or da_sd)

        Returns:
            HierarchicalFit: The same as fit_choices_hierarchical, with in learners a new,
                untrained learner for each session with that session's parameters, with:
                - dopamine_nll_ : the session's dopamine NLL at its parameters
                - hexes_scored_ : how many hexes' dopamine was scored
                With groups, {group: HierarchicalFit} instead, one for each group
        """
        # Every session fits the same parameters, so sort them out from the first session
        first_maze = next(iter(sessions.values()))["maze"]
        fit_params, fixed, free_names, constructor_kwargs = cls._split_fit_kwargs(
            first_maze, rules, kwargs, fit_to="dopamine",
        )

        # Set up scoring each session
        fits = {}
        for key, session in sessions.items():
            fits[key] = _DopamineFit(
                cls, session["maze"], session.get("reward_probs"), rules, fixed, free_names,
                constructor_kwargs,
                data={name: session.get(name) for name in [
                    "trajectories", "rewards", "dopamine", "replayed_hexes", "mazes", "trials_per_block",
                ]},
                score_at=None,
            )

        start_values = [fit_params[name][0] for name in free_names]
        result = fit_hierarchical(
            {key: fit.nll for key, fit in fits.items()},
            start_values=start_values,
            kinds=[fit_params[name][1] for name in free_names],
            param_names=free_names,
            covariates=covariates,
            groups=groups,
            full_covariance=full_covariance,
            cross_validate=cross_validate,
            n_starts=n_starts, seed=seed, max_iterations=max_iterations, tolerance=tolerance,
            cross_validation_max_iterations=cross_validation_max_iterations,
            max_workers=max_workers, checkpoint=checkpoint, verbose=verbose,
        )

        # Make a new, untrained learner for each session with that session's parameters
        # (in its group's fit, with groups). Which hexes are scored doesn't depend on the
        # parameters, so count them at each session's own
        for group_result in ([result] if groups is None else result.values()):
            for key, values in group_result.session_values.items():
                _, hexes = fits[key].build(values).dopamine_nll(**fits[key].data, record=True)
                learner = fits[key].build(values)
                learner.dopamine_nll_ = group_result.session_nll[key]
                learner.hexes_scored_ = len(hexes)
                group_result.learners[key] = learner
        return result

    #  Self-generated simulation

    def simulate(self, start_state, n_trials=65, record_history=False):
        """
        Let the agent run the maze itself for n_trials, learning as it goes. Each
        trial runs until the agent reaches one of its goal ports, and the next
        trial starts from that port. Returns a list of {"path", "reward",
        "start_port"} dicts.

        When record_history=True, each dict also has a "history": a value snapshot
        after every update on that trial (see snapshot()), e.g. for animating
        learning step by step (snapshot_values() turns a snapshot into {hex: value}).
        """
        results = []
        current_hex = start_state
        for _ in range(n_trials):
            if current_hex in REWARD_PORTS:
                start_port = current_hex
                goal_hexes = [port for port in REWARD_PORTS if port != current_hex]
            else:
                start_port = REWARD_PORTS[0]
                goal_hexes = list(REWARD_PORTS)

            path, reward, history = self.run_trial(
                current_hex, start_port, goal_hexes, record=record_history
            )
            result = {"path": path, "reward": reward, "start_port": start_port}
            if record_history:
                result["history"] = history
            results.append(result)
            current_hex = path[-1]
        return results

    def run_trial(self, start_hex, start_port, goal_hexes, record=False):
        """
        Simulate one trial, until the agent reaches a goal port. The agent learns from each move as it makes it, so every
        choice uses the most up-to-date values.

        Returns (path, reward, history), where history is a value snapshot after
        every update if record=True, and None otherwise.
        """
        context = self.context_for_port(start_port)
        path = [start_hex]
        reward = None

        self.start_trial(context)
        history = []
        if record:
            # Snapshot of the maze before this trial changed anything
            self.record_events(history, path, 0, [None])

        # Keep stepping until the agent reaches one of the trial's goal ports
        while path[-1] not in goal_hexes:
            prev_hex = path[-2] if len(path) > 1 else None
            cur_hex = path[-1]
            next_hex = self.choose_action(path, context)
            path.append(next_hex)

            # When the agent reaches a goal port, sample whether it gets rewarded
            # using that port's reward probability (always 0 if no reward_probs given)
            if next_hex in goal_hexes:
                reward = 1.0 if random.random() < self.reward_probs.get(next_hex, 0.0) else 0.0

            events = self.learn_step(prev_hex, cur_hex, next_hex, context, reward)
            if record:
                self.record_events(history, path, len(path) - 1, events)

        events = self.end_trial(path, reward, context)
        if record:
            self.record_events(history, path, len(path) - 1, events)
        return path, reward, history if record else None

    #  Action selection

    def choose_action(self, path, context):
        """
        Pick the simulated agent's next hex by softmax over the value of each move.

        If no_backtrack is True, the agent can only choose hexes it hasn't visited
        yet this trial (unless it's at a dead end or has visited every neighbor,
        in which case it can choose any neighbor).

        Parameters:
            path (list[int]): The agent's path so far this trial, ending at the hex it's
                choosing from (path[-1])
            context (int or None): The value table to read

        Returns:
            int: The hex the agent moves to
        """
        neighbors = list(self.graph.neighbors(path[-1]))
        if self.no_backtrack:
            unvisited = [neighbor for neighbor in neighbors if neighbor not in path]
            neighbors = unvisited or neighbors
        probabilities = self.softmax_probabilities(path, neighbors, context)
        return int(np.random.choice(neighbors, p=probabilities))

    def softmax_probabilities(self, path, neighbors, context, sweeps=None):
        """
        Get the softmax probability of choosing each neighbor:

            P(move) ∝ exp( beta * value(move) + the bonus from each choice rule )

        The value of each move comes from this learner's retrieval rule, and the
        bonuses from its choice rules (e.g. PersistenceRule's bias toward repeating
        the last move from this state). Every choice the model makes or scores goes
        through here: the simulated agent, the choice likelihood, and the junction
        choices shown in animations.

        The inverse temperature beta sets how strongly the agent prefers the better
        option: for large beta it almost always picks the highest-valued neighbor, and
        near 0 its choices are closer to random (apart from any choice rule bonuses).

        Parameters:
            path (list[int]): The agent's path so far this trial, ending at the hex it's
                choosing from (path[-1]). The last two hexes are the state it's choosing
                from (path[-2] is the hex it came from, the way it's facing), which the
                choice rules need (e.g. PersistenceRule looks up the last move the rat made
                from this state), and the retrieval rule uses the whole path to tell which
                hexes are ahead of the rat (see ahead_of_rat)
            neighbors (list[int]): The hexes it could move to
            context (int or None): The value table to read from
            sweeps (list[list[int]] or list[int], optional): The sweeps the rat made
                from this hex, or a single list of represented hexes (see RetrievalRule).
                None if the rat didn't represent anything beyond its current location

        Returns:
            np.ndarray: One probability per neighbor, summing to 1
        """
        values = self.retrieval.action_values(self, path, neighbors, context, sweeps)
        scaled = self.beta * values

        # Add each choice rule's bonus. These bias the choice directly, so they aren't
        # scaled by beta (e.g. PersistenceRule adds `persistence` to the move the rat made
        # the last time it was in this state, and 0 to the others). For a directional
        # learner, the state is this hex as entered from the hex before it, so at a
        # junction it includes which way the agent came in
        state = self.state_key(path[-2] if len(path) > 1 else None, path[-1])
        for rule in self.choice_rules:
            bonus = rule.bonus(self, context, state, neighbors)
            if bonus is not None:
                scaled = scaled + bonus

        # Subtract the max value to keep exp() from overflowing when beta (inverse
        # temperature) is big (this doesn't change the probabilities)
        scaled -= scaled.max()

        exponentiated = np.exp(scaled)
        return exponentiated / exponentiated.sum()

    #  Inspection

    def get_state_values(self, start_port):
        """
        Get the value of each hex, {hex: value}, walking straight out from start_port.
        For a directional learner, each hex is read in the direction you'd enter it
        walking out from that port (see bfs_entry_directions).
        """
        port = resolve_port(start_port)
        context = self.context_for_port(port)
        entry_directions = (
            {hex: [entered_from] for hex, entered_from in self.bfs_entry_directions(port).items()}
            if self.directional_states else None
        )
        return self.forward_hex_values(context, entry_directions)

    def bfs_entry_directions(self, origin):
        """
        Get the direction you'd enter each hex from if you kept walking straight out
        from `origin` (a BFS outward from `origin`). `origin` itself is entered from None.

        This is computed the first time it's needed for each origin, and cached until
        the maze changes (so don't change the dict it returns).

        Returns:
            dict: {hex: the hex you'd enter it from}
        """
        if origin in self._entry_directions:
            return self._entry_directions[origin]
        entry_from = {origin: None}
        frontier = [origin]
        while frontier:
            next_frontier = []
            for hex in frontier:
                for neighbor in self.graph.neighbors(hex):
                    if neighbor not in entry_from:
                        entry_from[neighbor] = hex
                        next_frontier.append(neighbor)
            frontier = next_frontier
        self._entry_directions[origin] = entry_from
        return entry_from

    def ahead_of_rat(self, path):
        """
        Get every hex ahead of the rat, which move it's down, and the direction to read
        it in, when the rat has run `path` so far (so it's at path[-1], having come from
        path[-2]).

        Ahead of the rat is every hex it can walk to from here, facing the way it's
        facing (so not back into the hex it came from), without crossing its trail: the
        hexes it came through to get here since the last time it turned around (went
        back into the hex it had just come from). So a hex behind the rat stays behind
        it, even if we could get to it going forward around a loop. And when the rat
        turns around, its trail starts over, so the hexes it came through are ahead of
        it again.

        We walk out from the rat one ring of hexes at a time (a BFS), so each hex is down
        the move that gets to it in the fewest steps, and is read the way you'd walk into
        it coming down that move. If more than one move gets to it in the same number of
        steps, it's down each of them, read the way you'd walk into it down each one.

        A choice and V(represented) both read hexes this way (see sweeps_along_move and
        directions_from_rat).

        This is computed the first time it's needed for each place the rat is (its hex,
        the hex it came from, and its trail), and cached until the maze changes (so don't
        change what it returns).

        Returns:
            dict: {hex: {move: the hex you'd enter it from coming down that move}}, where
                a move is the neighbor of the rat it steps into. Hexes are in order of how
                far out they are, and the rat's own hex isn't included
        """
        cur_hex = path[-1]
        prev_hex = path[-2] if len(path) > 1 else None
        last_turn = max((i for i in range(1, len(path) - 1) if path[i - 1] == path[i + 1]), default=0)
        blocked = frozenset({prev_hex, cur_hex, *path[last_turn:-1]})
        key = (cur_hex, blocked)
        if key in self._entry_directions:
            return self._entry_directions[key]

        # Ring 1 is the moves themselves
        ahead = {
            neighbor: {neighbor: cur_hex}
            for neighbor in self.graph.neighbors(cur_hex) if neighbor not in blocked
        }
        frontier = list(ahead)
        while frontier:
            # The next ring: every hex next to this ring that we haven't reached yet,
            # down every move that gets to it from this ring
            next_ring = {}
            for hex in frontier:
                for neighbor in self.graph.neighbors(hex):
                    if neighbor in blocked or neighbor in ahead:
                        continue
                    moves = next_ring.setdefault(neighbor, {})
                    for move in ahead[hex]:
                        moves.setdefault(move, hex)
            ahead.update(next_ring)
            frontier = list(next_ring)

        self._entry_directions[key] = ahead
        return ahead

    def directions_from_rat(self, path):
        """
        Get the direction(s) to read each hex's value in, {hex: [prev_hex, ...]}, when the
        rat has run `path` so far: each hex is read the way it was last seen ahead of the
        rat (see ahead_of_rat). So:
            - Everything ahead of the rat is read walking out from it (a hex the same
              number of steps down two moves is read both ways, and takes the max)
            - A hex the rat went through is read the way the rat entered it (it was
              the rat's own hex then), until the rat turns back around to face it
            - A hex behind the rat that it never went through is read the way it
              looked from the rat the last time it was ahead of it
        At the start of a trial, every hex is ahead of the rat (read walking out from
        where the trial starts), so every hex has a direction.

        This is computed the first time it's needed for each path, building on the path
        one step shorter, and cached until the maze changes (so don't change what it
        returns).
        """
        key = tuple(path)
        if key in self._directions_from_rat:
            return self._directions_from_rat[key]

        # Start from the directions one step earlier, and update what's ahead of the rat now
        directions = dict(self.directions_from_rat(path[:-1])) if len(path) > 1 else {}
        for hex, moves in self.ahead_of_rat(path).items():
            directions[hex] = list(dict.fromkeys(moves.values()))
        # The rat's own hex is read the way it came in. If it "came in" from a hex that
        # isn't a neighbor (a tracking error), that isn't a direction we have a value for,
        # so it keeps the direction it had
        prev_hex = path[-2] if len(path) > 1 else None
        if prev_hex is None or self.graph.has_edge(prev_hex, path[-1]):
            directions[path[-1]] = [prev_hex]

        self._directions_from_rat[key] = directions
        return directions

    def plot_entry_directions(self, path, step_index, ax=None, **plot_kwargs):
        """
        Plot which direction each hex's value is read in when the rat is step_index
        steps into path (see directions_from_rat). Each hex gets a gray
        arrow from the hex it's read as entered from. The rat is drawn where it is
        (path[step_index]), and its path so far is drawn in black on top, so every hex
        behind the rat that it already went through should have a black arrow right on
        top of its gray one. A hex the rat went through but is now heading back toward
        (it turned around) is ahead of it, so its gray arrow points the way the rat is
        heading now.

        This only matters for directional_states=True (with directional_states=False,
        each hex only has one state).
        """
        entry_directions = self.directions_from_rat(path[: step_index + 1])
        arrows = {}
        for hex, entered_from in entry_directions.items():
            for prev_hex in entered_from:
                if prev_hex is not None:
                    arrows.setdefault(prev_hex, []).append(hex)

        return plot_hex_maze(
            self.graph,
            arrows=arrows,
            hex_path=path[: step_index + 1],
            rat=path[step_index],
            rat_from=path[step_index - 1] if step_index > 0 else None,
            ax=ax,
            **plot_kwargs,
        )

    def forward_hex_values(self, context, entry_directions):
        """
        Get the value of each hex, {hex: value}, in a context, reading each hex in the
        direction(s) given by entry_directions ({hex: [prev_hex, ...]}, see
        directions_from_rat), and taking the max if there's more than one. With
        directional_states=False there's only one state per hex, so the directions don't
        matter and we just read V[context].
        """
        if not self.directional_states:
            return {hex: self.V[context][hex] for hex in self.graph.nodes()}
        # A hex with no entry direction couldn't be reached by the BFS, so just
        # show its prior
        return {
            hex: (
                max(self.V[context][(prev_hex, hex)] for prev_hex in entry_directions[hex])
                if hex in entry_directions
                else self.prior_for_state(context, self.state_key(None, hex))
            )
            for hex in self.graph.nodes()
        }

    def snapshot(self, path, step_index):
        """
        Get a snapshot of the values when the rat is step_index steps into path: the
        rat's hex (path[step_index]), how far along the path that is, the direction each
        hex is read in, and the {hex: value} map for each context (see
        directions_from_rat).
        """
        entry_directions = self.directions_from_rat(path[: step_index + 1])
        return {
            "state": path[step_index],
            "step": step_index,
            "entry_directions": entry_directions,
            "values": {context: self.forward_hex_values(context, entry_directions) for context in self.contexts},
        }

    def snapshot_values(self, snapshot, start_port=None):
        """
        Turn a recorded snapshot into one {hex: value} map for plotting.

        With start_port, this is that context's values. Without it, each hex gets
        its max value across all contexts.
        """
        per_context = snapshot["values"]
        if start_port is not None:
            return dict(per_context[self.context_for_port(resolve_port(start_port))])
        return {
            hex: max(table.get(hex, 0.0) for table in per_context.values())
            for hex in self.graph.nodes()
        }

    #  Animation text

    def format_header_text(self, cur_hex, path_so_far=None):
        """Get the first line(s) of animate_learning's text box: the path
        so far (optional) and which hex the rat is in."""
        header = f"rat at hex {cur_hex}"
        if path_so_far:
            header = f"path: {path_so_far}\n{header}"
        return header

    def format_junction_text(self, junction_hex, info):
        """
        Get the text for one left/right junction choice (see junction_choice_info):
        the two possible hexes with their values and choice probabilities, which one
        the rat actually chose, and (if the retrieval rule used a sweep) the swept hex
        each value came from.
        """
        choosing_between = " and ".join(str(hex) for hex in info["candidates"])
        lines = [f"junction at hex {junction_hex}  (choosing between {choosing_between}):"]
        for hex in info["candidates"]:
            marker = "  ← chosen" if hex == info["choice"] else ""
            # If the value came from a sweep, show which swept hex it came from
            credited = info["credited"].get(hex)
            source = f"  from swept hex {credited}" if credited is not None else ""
            lines.append(
                f"  hex {hex}  V={info['values'][hex]:.4f}{source}  p={info['probabilities'][hex]:.3f}{marker}"
            )
        return "\n".join(lines)

    #  Animation

    def animate_learning(
        self,
        trajectories,
        rewards,
        replayed_hexes=None,
        swept_hexes=None,
        mazes=None,
        trials_per_block=None,
        start_port=None,
        panels=False,
        show_updates=True,
        show_choices=True,
        choice_color="yellow",
        show_sweeps=True,
        sweep_color="white",
        credit_color="orange",
        show_trial_info=True,
        show_path=True,
        show_equation=True,
        colormap="viridis",
        vmin=0,
        vmax=1,
        interval=150,
        save_to=None,
        fps=3,
        show_hex_labels=False,
        show_barriers=False,
        ax=None,
        **plot_kwargs,
    ):
        """
        Animate learning, one frame per rule event (see learn_path).

        Runs learn_path over each (path, reward) trial in order (exactly like
        learn() does), and saves a value snapshot after every update from any
        active rule. Each frame colors the maze by hex value (see
        snapshot_values), shows the rat at its current hex facing away from the
        hex it came from, and (on a trial's last frame, if it ends at a real
        reward port) shows a reward droplet or no-reward X there.

        Note this actually updates the learner's values as it builds frames, so
        call reset() first if you want to animate learning from scratch.

        Also note: this bumps the ``animation.embed_limit`` rcParam (used by
        ``to_jshtml()``) up to at least 512 MB. The matplotlib default is
        20 MB, which most real sessions go way over. When it's hit, frames
        are silently dropped (only a warning is logged), so an embedded
        animation can end after just the first few trials!

        Parameters:
            trajectories, rewards (see learn().):
            replayed_hexes (list[list[int]], optional): The hexes replayed on each
                trial, passed to learn_path. Used by SWRRule
            swept_hexes (list[list[list[list[int]]]], optional): The sweeps the rat made
                at each point along each trial (see choice_nll), used for the junction
                choice shown on each frame
            mazes (list, optional): The maze for each block of trials, for a session with
                barrier changes (see learn)
            trials_per_block (list of int, optional): How many trials are run on each maze
            start_port (None, a port (1/2/3 or "A"/"B"/"C"), or "trial"): Which context's
                value table to color by (see snapshot_values). None (default): max value
                across all contexts (note this can hide a real decrease in one context if
                another context's value is higher). A port: always that one fixed context's table.
                "trial": whichever context the currently-animated trial actually belongs to.
                Ignored when panels=True.
            panels (bool): If True, draw a subplot per context (self.contexts) side by side,
                each always showing that context's own values, with the rat and reward
                marker only on the panel for the trial's own context. A directional learner
                only has a single context, so instead the two panels show the values and
                the entry directions used to read them (see
                directions_from_rat). `start_port` and `ax` are ignored
                in this mode.
            show_updates (bool): If True (default), outline whichever hex(es) actually had
                their value change on this event (see UpdateEvent.changed), in the event's
                own color (see UpdateEvent.color).
            show_choices (bool): If True (default), whenever the *previous* step was a real
                3-way junction choice (see junction_choice_info, "back" always excluded
                regardless of no_backtrack), outline the two candidate hexes and print their
                retrieved values and choice probabilities, with the one actually taken
                marked.
            choice_color (str): Outline color for the two junction-candidate hexes. Defaults
                to 'yellow'.
            show_sweeps (bool): If True (default), outline the hexes the rat swept to while
                at its current hex, so we can see what it was representing alongside the
                values it was choosing between.
            sweep_color (str): Outline color for swept hexes. Defaults to 'white'.
            credit_color (str): Outline color for the swept hex that the retrieval rule
                used for each move out of a junction (see credited_hexes). This hex is
                also listed in the choice text. Defaults to 'orange'.
            show_trial_info (bool): If True (default), title each frame with the trial
                number, start port, step within the trial, and (once known) the reward
                outcome.
            show_path (bool): If True (default), add a line above the trial info showing the
                hex-by-hex path walked so far this trial.
            show_equation (bool): If True (default), draw a text box each frame with which
                hex the rat is in and the firing event's own description (see
                UpdateEvent.describe).
            colormap (str): Matplotlib colormap used to color hexes by value.
            vmin, vmax (float or None): Range of hex values for the colormap.
                Defaults to 0 and 1. If None, that end of the scale is set to the min/max
                value across all frames of this animation (so the scale stays the same
                for the whole animation).
            interval (int): Milliseconds between frames while playing in a notebook.
            save_to (str or pathlib.Path): Where to save the animation (useful for long
                animations so we can build it once and watch it later). The file
                extension sets the format: ".mp4" for a video or ".gif" for an animated
                image. Any folders in the path are created. If None (default), the
                animation is returned without being saved
            fps (int): Frames per second in the saved file.
            show_hex_labels, show_barriers, ax, **plot_kwargs :
                Forwarded to plot_hex_maze.

        Returns:
            matplotlib.animation.FuncAnimation
        """
        fixed_port = None if start_port in (None, "trial") else start_port
        port_labels = {1: "A", 2: "B", 3: "C", None: "shared"}

        # Wrap the path line by hand to the figure's width (we know this before
        # the figure is built, see the figsize math below), since matplotlib's
        # own wrapping doesn't handle pre-formatted multi-line monospace text.
        if not panels:
            panel_count = 1
        elif self.directional_states:
            # One panel for the values, one for the entry directions
            panel_count = 2
        else:
            panel_count = len(self.contexts)
        fig_width_inches = 6 * panel_count
        path_wrap_width = max(20, int(fig_width_inches * 9))

        # If no replay is given, no hexes are replayed on any trial
        if replayed_hexes is None:
            replayed_hexes = [[] for _ in trajectories]

        # If no sweeps are given, the rat doesn't represent anything beyond its current location
        if swept_hexes is None:
            swept_hexes = [None] * len(trajectories)
        # Add what the rat represented on the way to each hex (see sweep_window)
        elif self.sweep_window is not None:
            swept_hexes = pool_sweeps(swept_hexes, self.sweep_window)

        maze_schedule = self.maze_schedule(trajectories, mazes, trials_per_block)

        # Trials with fewer than two hexes have no steps to animate, so leave them
        # out of the trial count shown in each title
        n_animated_trials = sum(len(path) >= 2 for path in trajectories)

        def values_for(snap):
            if panels:
                return {c: dict(snap["values"][c]) for c in self.contexts}
            elif start_port == "trial":
                return dict(snap["values"][context])
            else:
                return self.snapshot_values(snap, start_port=fixed_port)

        def path_line(up_to_index):
            if not show_path:
                return None
            raw_path = " → ".join(str(h) for h in path[: up_to_index + 1])
            return "\n".join(textwrap.wrap(raw_path, width=path_wrap_width, break_long_words=False))

        def trial_title(step_label, suffix=""):
            if not show_trial_info:
                return None
            # Show the port the trial actually started from (the session's first
            # trial may start somewhere else, so show the hex instead)
            start = port_labels[path[0]] if path[0] in REWARD_PORTS else f"hex {path[0]}"
            return (
                f"Trial {trial_index + 1}/{n_animated_trials}  "
                f"start {start}  "
                f"step {step_label}/{n_steps}{suffix}"
            )

        frames = []
        trial_index = -1
        for path, reward, trial_replay, trial_sweeps, trial_maze in zip(
            trajectories, rewards, replayed_hexes, swept_hexes, maze_schedule
        ):
            # If there's a barrier change, swap in the new maze before animating this
            # trial (even if this trial is too short to animate)
            if trial_maze is not None:
                self.set_graph(trial_maze)

            if len(path) < 2:
                continue
            trial_index += 1

            context = self.resolve_context(path)

            # Junction choice info for each move, computed right before learning from
            # that move, so it shows the values the rat was choosing from
            junction_infos = {}

            def note_junction_choice(step):
                sweeps = trial_sweeps[step] if trial_sweeps is not None else None
                junction_infos[step] = self.junction_choice_info(
                    path[: step + 1], path[step + 1], context, sweeps
                )

            history = self.learn_path(
                path, reward, context, trial_replay, record=True,
                before_step=note_junction_choice if show_choices else None,
            )
            last_snapshot = len(history) - 1
            show_reward = path[-1] in REWARD_PORTS
            n_steps = len(path) - 1  # hex-to-hex transitions in this trial
            previous_step = None
            for snapshot_index, snap in enumerate(history):
                cur_hex = snap["state"]

                # How far along the path the rat is. Multiple updates can happen on the
                # same step (e.g. TD's reward update, or a rule's update at the port),
                # and the rat stays in the same place for those frames
                step_label = snap["step"]
                moved = step_label != previous_step
                previous_step = step_label

                # Decision frame: inserted before a move out of a
                # 3-way junction, so the choice_color highlight
                # appears while the rat is still at the junction hex deciding.
                # Uses the pre-move snapshot's values (history[snapshot_index-1]),
                # matching the state the choice was actually made from.
                if show_choices and moved and step_label >= 1:
                    junction_hex = path[step_label - 1]
                    junction_entry = path[step_label - 2] if step_label >= 2 else None
                    junction_sweeps = (
                        trial_sweeps[step_label - 1] if trial_sweeps is not None else None
                    )
                    junction_info = junction_infos.get(step_label - 1)
                    if junction_info is not None:
                        junction_text = self.format_junction_text(junction_hex, junction_info)
                        decision_text = self.format_header_text(
                            junction_hex, path_so_far=path_line(step_label - 1)
                        ) + "\n" + junction_text
                        # Explain what the credit_color outlines mean (the hexes the
                        # values above came from)
                        if junction_info["credited"]:
                            decision_text += (
                                f"\n  ({credit_color} outline: the "
                                f"{self.retrieval.credit_label} credited to each way)"
                            )
                        frames.append({
                            "graph": self.graph,
                            "hex": junction_hex,
                            "rat_from": junction_entry,
                            "context": context,
                            "values": values_for(history[snapshot_index - 1]),
                            "changed_hexes": {},
                            "junction_candidates": set(junction_info["candidates"]),
                            "swept_hexes": represented_hexes(junction_sweeps),
                            "credited_hexes": set(junction_info["credited"].values()),
                            "entry_directions": history[snapshot_index - 1]["entry_directions"],
                            "path_so_far": path[:step_label],
                            "title": trial_title(step_label - 1, "  (deciding)"),
                            "equation_text": decision_text,
                            "reward": None,
                        })

                # Arrival frame: the rat is at cur_hex, facing away from the hex it
                # came in from
                rat_from = path[step_label - 1] if step_label > 0 else None

                # Outline each changed state in its event's color, shaded by its
                # update weight (see UpdateEvent.changed)
                event = snap["event"]
                changed_hexes = {}
                if show_updates and event is not None:
                    changed_hexes = {
                        state: (event.color, weight)
                        for state, (_, _, weight) in event.changed.items()
                    }

                is_reward_step = snapshot_index == last_snapshot and show_reward
                title = trial_title(step_label, "  →  " + ("rewarded" if reward else "omission") if is_reward_step else "")

                # Text box: which hex the rat is in, then the update's equation and
                # the states it changed (from the rule's describe())
                equation_text = None
                if show_equation:
                    equation_text = self.format_header_text(cur_hex, path_so_far=path_line(step_label)) + "\n" + (
                        "(no update yet this trial)" if event is None else event.describe()
                    )

                frames.append({
                    "graph": self.graph,
                    "hex": cur_hex,
                    "rat_from": rat_from,
                    "context": context,
                    "values": values_for(snap),
                    "changed_hexes": changed_hexes,
                    "junction_candidates": set(),
                    "swept_hexes": represented_hexes(
                        trial_sweeps[step_label] if trial_sweeps is not None else None
                    ),
                    "credited_hexes": set(),
                    "entry_directions": snap["entry_directions"],
                    "path_so_far": path[:step_label + 1],
                    "title": title,
                    "equation_text": equation_text,
                    "reward": (path[-1], bool(reward)) if is_reward_step else None,
                })

        if not frames:
            raise ValueError("No frames to animate -- check trajectories/rewards.")

        # If vmin or vmax is None, set it from the values across every frame, so
        # the color scale is the same for all frames (a hex only changes color
        # when its value changes)
        if vmin is None or vmax is None:
            animated_values = []
            for frame in frames:
                if panels:
                    for context_values in frame["values"].values():
                        animated_values.extend(context_values.values())
                else:
                    animated_values.extend(frame["values"].values())
            if vmin is None:
                vmin = min(animated_values)
            if vmax is None:
                vmax = max(animated_values)

        if plt.rcParams["animation.embed_limit"] < 512:
            plt.rcParams["animation.embed_limit"] = 512

        owns_fig = panels or ax is None
        # Reserve dedicated space below the maze for the equation box when we
        # own the figure, so it doesn't overlap the plotted hexes. If the
        # caller passed their own `ax`, we can't safely resize their
        # figure/layout, so the text falls back to drawing inside the axes.
        extra_height = 2.6 if ((show_equation or show_choices) and owns_fig) else 0
        if panels:
            fig, axes = plt.subplots(1, panel_count, figsize=(6 * panel_count, 6 + extra_height))
            axes = list(np.atleast_1d(axes))
        else:
            fig = plt.figure(figsize=(6, 6 + extra_height)) if owns_fig else ax.figure
            axes = [ax if ax is not None else fig.add_subplot(111)]
        if extra_height:
            fig.subplots_adjust(bottom=0.30)

        # Fix the axes to a single extent up front: plot_hex_maze widens
        # xlim/ylim to make room whenever `reward` is set, so if left alone
        # the maze visibly shrinks and grows between reward and non-reward
        # frames. Probing with a reward marker captures the wider extent,
        # which every panel/frame is then pinned to (same physical maze).
        plot_hex_maze(
            self.graph, reward=(REWARD_PORTS[0], True),
            show_hex_labels=show_hex_labels, show_barriers=show_barriers,
            ax=axes[0], **plot_kwargs,
        )
        fixed_xlim, fixed_ylim = axes[0].get_xlim(), axes[0].get_ylim()

        equation_bbox = dict(facecolor="white", alpha=0.85, edgecolor="none", boxstyle="round,pad=0.4")

        # fig.text() adds a new text box every time it's called, and nothing clears
        # it between frames, so make the text box below the maze once here and just
        # replace its text each frame. If the caller passed their own `ax`, there's
        # no room below the maze (this only happens in single-axis mode, since panels
        # always makes its own figure), so set_equation_text() draws inside the axes
        # instead (ax.clear() wipes it at the start of every frame).
        equation_artist = None
        if show_equation and owns_fig:
            equation_artist = fig.text(
                0.5, 0.02, "", ha="center", va="bottom", fontsize=8, family="monospace",
                bbox=equation_bbox,
            )

        def build_outlines(frame):
            """Get the (outline_hexes, outline_colors) lists for a frame. Each changed
            hex gets its own outline, shaded by its weight (TD's eligibility, or the
            model-based T) relative to the biggest weight of that color in this frame,
            so we can see the eligibility/memory trace fade from bright to dim along
            the path. The two junction hexes (`choice_color`) are always one flat
            color, since there's no decay to show there."""
            by_color = {}
            for state, (color, weight) in frame["changed_hexes"].items():
                by_color.setdefault(color, []).append((self.hex_of_state(state), weight))

            groups, colors = [], []
            for color_name, entries in by_color.items():
                cmap = _COLOR_TO_CMAP[color_name]
                max_weight = max(weight for _, weight in entries) or 1.0
                for hex, weight in entries:
                    shade = 0.35 + 0.65 * min(weight / max_weight, 1.0)
                    groups.append({hex})
                    colors.append(cmap(shade))

            # The hexes the rat was representing (one flat color, since a hex
            # was either swept to or it wasn't)
            if show_sweeps and frame["swept_hexes"]:
                groups.append(frame["swept_hexes"])
                colors.append(sweep_color)

            if frame["junction_candidates"]:
                groups.append(frame["junction_candidates"])
                colors.append(choice_color)

            # The hex the retrieval rule used for each move. Draw these last so they
            # stay visible where groups overlap
            if show_sweeps and frame["credited_hexes"]:
                groups.append(frame["credited_hexes"])
                colors.append(credit_color)
            return (groups, colors) if groups else (None, None)

        def draw_panel(panel_ax, frame, values, is_active):
            """Draw the maze for one frame on one axes. is_active is whether to
            draw the rat, reward marker, and outlines (with panels, only the trial's
            own context shows them, and with one axes it's always True)."""
            panel_ax.clear()
            outline, outline_colors = build_outlines(frame) if is_active else (None, None)
            # Draw each frame on the maze at that point in the session (in case of barrier changes)
            plot_hex_maze(
                frame["graph"],
                color_by=values,
                colormap=colormap,
                vmin=vmin,
                vmax=vmax,
                rat=frame["hex"] if is_active else None,
                rat_from=frame["rat_from"] if is_active else None,
                reward=frame["reward"] if is_active else None,
                outline_hexes=outline,
                outline_colors=outline_colors,
                show_hex_labels=show_hex_labels,
                show_barriers=show_barriers,
                ax=panel_ax,
                **plot_kwargs,
            )
            panel_ax.set_xlim(fixed_xlim)
            panel_ax.set_ylim(fixed_ylim)

        def draw_entry_directions(panel_ax, frame):
            """Draw which direction each hex's value is read in: a gray arrow from the
            hex it would be entered from (see directions_from_rat), with the rat's path
            so far this trial drawn on top in black. Hexes ahead of the rat point the way
            you'd walk out from it, and hexes behind it point the way they were last seen
            ahead of it (for hexes it went through, the way it entered them)."""
            panel_ax.clear()
            arrows = {}
            for hex, entered_from in frame["entry_directions"].items():
                for prev_hex in entered_from:
                    if prev_hex is not None:
                        arrows.setdefault(prev_hex, []).append(hex)
            plot_hex_maze(
                frame["graph"],
                arrows=arrows,
                hex_path=frame["path_so_far"],
                rat=frame["hex"],
                rat_from=frame["rat_from"],
                show_hex_labels=show_hex_labels,
                show_barriers=show_barriers,
                ax=panel_ax,
                **plot_kwargs,
            )
            panel_ax.set_xlim(fixed_xlim)
            panel_ax.set_ylim(fixed_ylim)
            panel_ax.set_title("Entry directions")

        def set_equation_text(fallback_ax, text):
            if equation_artist is not None:
                equation_artist.set_text(text or "")
            elif text:
                # Caller-supplied ax: no reserved margin available, so draw
                # inside the axes bounds (may overlap the maze).
                fallback_ax.text(0.02, 0.02, text, transform=fallback_ax.transAxes,
                                  ha="left", va="bottom", fontsize=8, family="monospace",
                                  bbox=equation_bbox)

        def draw(frame_index):
            frame = frames[frame_index]
            if panels and self.directional_states:
                draw_panel(axes[0], frame, frame["values"][self.contexts[0]], True)
                axes[0].set_title("Hex values", fontweight="bold")
                draw_entry_directions(axes[1], frame)
                if frame["title"]:
                    fig.suptitle(frame["title"], wrap=True, fontsize=10)
                set_equation_text(None, frame["equation_text"])
            elif panels:
                for context, panel_ax in zip(self.contexts, axes):
                    is_active = context == frame["context"]
                    draw_panel(panel_ax, frame, frame["values"][context], is_active)
                    label = f"Start port {port_labels.get(context, context)}"
                    panel_ax.set_title(label + ("  (active)" if is_active else ""),
                                        fontweight="bold" if is_active else "normal")
                if frame["title"]:
                    fig.suptitle(frame["title"], wrap=True, fontsize=10)
                set_equation_text(None, frame["equation_text"])
            else:
                draw_panel(axes[0], frame, frame["values"], True)
                if frame["title"]:
                    axes[0].set_title(frame["title"], wrap=True, fontsize=10)
                set_equation_text(axes[0], frame["equation_text"])

        anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=interval)

        # Save before closing the figure, since saving renders every frame
        if save_to is not None:
            save_path = Path(save_to)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            anim.save(save_path, fps=fps)

        if owns_fig:
            plt.close(fig)
        return anim
