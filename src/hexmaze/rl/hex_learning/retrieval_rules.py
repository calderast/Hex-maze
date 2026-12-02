"""
retrieval_rules.py

Retrieval rules decide how a hex maze agent values each possible move.

Each rule is one theory of what information the rat uses to make a choice.
A learner holds one retrieval rule, which is used everywhere values get turned
into choices: the policy, the simulated agent, and the likelihood of the rat's
observed choices.

The rules can use the sweeps the rat made while at a hex (see
BaseHexLearner.choice_nll for how to pass in sweeps for each trial). Each sweep
is a list of the hexes it represented, in the order they were represented, so a
sweep is basically a route the rat "ran" in its head. The first hex in a sweep
tells us which move the sweep was evaluating (if the rat sweeps down both
arms of a junction, that's two separate sweeps).

For a directional learner, each swept hex is read in the direction the sweep
arrived at it from (the hex before it in that same sweep). If we only have the hexes
the rat represented (not split into sweeps), each one is read from the rat's point of
view, the same way value_timeseries reads V(represented) (see
BaseHexLearner.ahead_of_rat), so a choice and V(represented) can't disagree.

By default, a choice only uses what the rat represented while at the hex it's choosing
from. To also use what it represented on the way there (e.g. the last 3 hexes, or the
whole trial so far), set the learner's sweep_window (which pools the sweeps with
pool_sweeps).

RetrievalRule (the base class) comes first, followed by LocalRetrieval
(the default), which values a move by the hex it steps into.
"""

import numpy as np


__all__ = [
    "RetrievalRule", "LocalRetrieval",
    "BestSweptRetrieval", "BestSweptOrCachedRetrieval", "FurthestSweptRetrieval",
    "pool_sweeps",
]


def pool_sweeps(swept_hexes, window):
    """
    Get what the rat represented at each hex and on the way there, so a choice can use
    the sweeps the rat made leading up to it (not just at the hex it's choosing from).

    Each hex gets one list of every hex represented at it and at the hexes before it in
    the window, in the order they were represented. Repeats are kept (a hex represented
    over and over shows up over and over). The retrieval rules decide which move each
    represented hex belongs to from where the rat is when it chooses (see
    sweeps_along_move), and hexes behind the rat don't count for any move.

    A learner with sweep_window set does this for us (in choice_nll and animate_learning),
    so we always pass in the sweeps as recorded.

    Parameters:
        swept_hexes (list[list[list[list[int]]]]): For each trial, one entry per hex of the
            path, with the sweeps made at that hex (in either sweep format, see
            RetrievalRule). A trial can be None (nothing represented)
        window (int or "trial"): Which hexes to pool from: a number of hexes (e.g. 3 is
            the hex the rat is at and the 2 hexes before it on its path), or "trial" for
            every hex of the trial so far. 1 is just the hex the rat is at (the same as
            not pooling, except sweeps split into separate sweeps become one list)

    Returns:
        list[list[list[int]]]: For each trial, one list of represented hexes per hex of the path
    """
    pooled = []
    for trial_sweeps in swept_hexes:
        if trial_sweeps is None:
            pooled.append(None)
            continue

        # Get everything represented at each hex as one list (sweeps can also be split
        # into separate sweeps, see RetrievalRule)
        represented = []
        for sweeps in trial_sweeps:
            if sweeps and isinstance(sweeps[0], (list, tuple)):
                represented.append([hex for sweep in sweeps for hex in sweep])
            else:
                represented.append(list(sweeps or []))

        trial_pooled = []
        for step in range(len(represented)):
            # The first hex of the path in the window
            if window == "trial":
                first = 0
            elif isinstance(window, int):
                first = max(0, step - window + 1)
            else:
                raise ValueError(f'window must be a number of hexes or "trial", got {window!r}')
            trial_pooled.append([hex for hexes in represented[first:step + 1] for hex in hexes])
        pooled.append(trial_pooled)
    return pooled


class RetrievalRule:
    """
    Base interface for how the agent values each possible move.

    A RetrievalRule decides which values the agent looks at when it makes a
    choice. This is where sweeps come into the model: a rat representing hexes
    beyond its current location can evaluate a move based on what's down that way.

    A learner holds exactly one retrieval rule, since the softmax needs a single
    value for each possible move.

    Sweeps can be given in one of two formats, and every method here accepts both:
    a list of sweeps (each a list of hexes in the order they were represented),
    or a single list of every hex represented while the rat was at that hex.
    Sweeps are None when the rat didn't represent anything beyond its current location.
    """

    # Describes which hex credited_hexes picks out, so a plot can label it.
    # A rule that doesn't credit any hex leaves this as None.
    credit_label = None

    def action_values(self, learner, path, neighbors, context, sweeps):
        """
        Get the value of each possible move.

        Parameters:
            learner (BaseHexLearner): The learner making the choice
            path (list[int]): The rat's path so far this trial, ending at the hex it's
                choosing from (path[-1])
            neighbors (list[int]): The hexes it could move to
            context (int or None): The value table to read from
            sweeps (list[list[int]] or list[int] or None): The sweeps the rat made
                from this hex, or a single list of represented hexes. None if the rat
                didn't represent anything beyond its current location

        Returns:
            np.ndarray: One value per neighbor, in the order given
        """
        raise NotImplementedError

    def credited_hexes(self, learner, path, neighbors, context, sweeps):
        """
        Get the represented hex that each move's value came from.

        Only includes moves whose value came from a sweep (a move valued by the
        hex it steps into has no entry). Used to show on the maze what the
        agent's choice was based on.

        Parameters:
            learner (BaseHexLearner): The learner making the choice
            path (list[int]): The rat's path so far this trial, ending at the hex it's
                choosing from (path[-1])
            neighbors (list[int]): The hexes it could move to
            context (int or None): The value table to read from
            sweeps (list[list[int]] or list[int] or None): The sweeps the rat made
                from this hex, or a single list of represented hexes. None if the rat
                didn't represent anything beyond its current location

        Returns:
            dict: {move: the represented hex its value came from}
        """
        return {}


class LocalRetrieval(RetrievalRule):
    """
    The agent values a move by the hex it would step into.

    This ignores sweeps entirely, so this agent chooses based only on cached
    values next to its current location.
    """

    def action_values(self, learner, path, neighbors, context, sweeps):
        hex = path[-1]
        return np.array(
            [learner.V[context][learner.state_key(hex, neighbor)] for neighbor in neighbors]
        )


def sweeps_along_move(learner, sweeps, path, neighbor):
    """
    Get the hexes the rat swept to down one move, as (hex, the hex it was reached from).

    If sweeps are given as a list of sweeps, a sweep belongs to the move it starts
    with. If a sweep skips hexes, we fill in the direction it arrived from by
    walking out from the last hex it did hit.

    If sweeps are given as a single list of every represented hex, we decide which move
    each hex belongs to, and which way to read it, from the rat's point of view (see
    BaseHexLearner.ahead_of_rat, which value_timeseries uses for V(represented) too):
    walking out from the rat, the way it's facing and without crossing its trail, a hex
    belongs to the move that gets to it in the fewest steps (or to each move, if more
    than one gets there in the same number), read the way you'd walk into it coming down
    this move. This leaves out the rat's own hex and the hexes behind it, and the
    remaining hexes are sorted by how far out they are.

    Parameters:
        learner (BaseHexLearner): The learner making the choice
        sweeps (list[list[int]] or list[int] or None): The sweeps the rat made from
            path[-1], each a list of hexes in the order they were represented, or
            a single list of hexes in the order they were represented
        path (list[int]): The rat's path so far this trial, ending at the hex it's
            choosing from (path[-1])
        neighbor (int): The hex this move would step into

    Returns:
        list[list[tuple]]: One list per sweep down this move, with each of its
            hexes paired with the hex it was reached from
    """
    if not sweeps:
        return []

    # A single list of represented hexes (not split into sweeps)
    if not isinstance(sweeps[0], (list, tuple, set)):
        # The represented hexes down this move, nearest first (ahead_of_rat goes out
        # one ring at a time), each read the way you'd walk into it down this move
        represented = set(sweeps)
        reached = [
            (hex, moves[neighbor])
            for hex, moves in learner.ahead_of_rat(path).items()
            if hex in represented and neighbor in moves
        ]
        return [reached] if reached else []

    along = []
    for sweep in sweeps:
        if not sweep or sweep[0] != neighbor:
            continue

        reached = []
        previous = path[-1]
        for swept in sweep:
            # Skip barrier hexes (no value to read) and repeats of the same hex
            if swept not in learner.graph or swept == previous:
                continue
            if learner.graph.has_edge(previous, swept):
                reached.append((swept, previous))
            else:
                # The sweep skips from `previous` to `swept` without the hexes
                # in between, so we don't know the direction it arrived from.
                # Walk out from `previous` to find the neighbor of `swept` on the
                # way there, which is the direction it would have come from if
                # we had caught every hex.
                on_the_way = learner.bfs_entry_directions(previous)
                reached.append((swept, on_the_way[swept]))
            previous = swept

        # This is never empty, since a sweep down this move starts with the hex it steps into
        along.append(reached)
    return along


class BestSweptRetrieval(RetrievalRule):
    """
    A move's value is the best hex the rat swept to down that way.

        value(move) = max value among the hexes of the sweeps down that way

    The value comes entirely from the sweep, so if the rat only sweeps to
    low-value hexes down one way, that move gets a low value (regardless of
    what the rat had learned about the hex it would step into). A move with no
    sweeps down it gets the value of the hex it steps into (so if the rat
    doesn't sweep at all, this is the same as LocalRetrieval).
    """

    credit_label = "best swept-to hex"

    def action_values(self, learner, path, neighbors, context, sweeps):
        hex = path[-1]
        values = []
        for neighbor in neighbors:
            along = sweeps_along_move(learner, sweeps, path, neighbor)
            if along:
                values.append(max(
                    learner.V[context][learner.state_key(reached_from, swept)]
                    for sweep in along for swept, reached_from in sweep
                ))
            else:
                values.append(learner.V[context][learner.state_key(hex, neighbor)])
        return np.array(values)

    def credited_hexes(self, learner, path, neighbors, context, sweeps):
        credited = {}
        for neighbor in neighbors:
            along = sweeps_along_move(learner, sweeps, path, neighbor)
            reached = [pair for sweep in along for pair in sweep]
            if reached:
                swept, reached_from = max(
                    reached,
                    key=lambda pair: learner.V[context][learner.state_key(pair[1], pair[0])],
                )
                credited[neighbor] = swept
        return credited


class BestSweptOrCachedRetrieval(RetrievalRule):
    """
    A move's value is the better of the cached value and the best swept-to hex.

        value(move) = max(value of the hex the move steps into,
                          max value among the hexes of the sweeps down that way)

    Sweeping can only raise a move's value (by finding something good down that
    way), never lower it. So what the rat learned about a path over many trials
    isn't wiped out by a single sweep into a dead end.
    """

    credit_label = "swept-to hex that beat the value the rat already had"

    def action_values(self, learner, path, neighbors, context, sweeps):
        hex = path[-1]
        values = []
        for neighbor in neighbors:
            along = sweeps_along_move(learner, sweeps, path, neighbor)
            cached = learner.V[context][learner.state_key(hex, neighbor)]
            values.append(max(
                [cached] + [
                    learner.V[context][learner.state_key(reached_from, swept)]
                    for sweep in along for swept, reached_from in sweep
                ]
            ))
        return np.array(values)

    def credited_hexes(self, learner, path, neighbors, context, sweeps):
        hex = path[-1]
        credited = {}
        for neighbor in neighbors:
            along = sweeps_along_move(learner, sweeps, path, neighbor)
            reached = [pair for sweep in along for pair in sweep]
            if not reached:
                continue
            cached = learner.V[context][learner.state_key(hex, neighbor)]
            swept, reached_from = max(
                reached,
                key=lambda pair: learner.V[context][learner.state_key(pair[1], pair[0])],
            )
            # Only credit the swept hex if it beat the cached value
            if learner.V[context][learner.state_key(reached_from, swept)] > cached:
                credited[neighbor] = swept
        return credited


class FurthestSweptRetrieval(RetrievalRule):
    """
    A move's value is the value of where the rat's sweep down that way ended.

        value(move) = value of the last hex of the sweeps down that way

    This treats a sweep like a rollout: the rat runs the route in its head, and
    whatever it finds at the end is the value of that way. If the rat made
    several sweeps down the same way, we take the best ending. A move with no
    sweeps down it gets the value of the hex it steps into.
    """

    credit_label = "furthest swept-to hex"

    def action_values(self, learner, path, neighbors, context, sweeps):
        hex = path[-1]
        values = []
        for neighbor in neighbors:
            along = sweeps_along_move(learner, sweeps, path, neighbor)
            if along:
                # The last hex of each sweep down this way, paired with the hex it
                # was reached from
                endings = [sweep[-1] for sweep in along]
                values.append(max(
                    learner.V[context][learner.state_key(reached_from, swept)]
                    for swept, reached_from in endings
                ))
            else:
                values.append(learner.V[context][learner.state_key(hex, neighbor)])
        return np.array(values)

    def credited_hexes(self, learner, path, neighbors, context, sweeps):
        credited = {}
        for neighbor in neighbors:
            along = sweeps_along_move(learner, sweeps, path, neighbor)
            endings = [sweep[-1] for sweep in along]
            if endings:
                swept, reached_from = max(
                    endings,
                    key=lambda pair: learner.V[context][learner.state_key(pair[1], pair[0])],
                )
                credited[neighbor] = swept
        return credited
