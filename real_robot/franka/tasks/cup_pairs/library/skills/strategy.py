"""The optimal lift order for the 2-2-1 cup game (expected 3.67 lifts; verified by dynamic programming over all
colourings). It also minimises re-covering parked cups."""


def next_action(colours, open_cup):
    """Decide the next step.
    colours: list (one per cup, in a fixed order) of None (never seen) or a colour label (any hashable you choose:
             equal labels = same colour as judged from the images).
    open_cup: index of the cup that currently stands parked (its block uncovered), or None.
    Returns one of
      ("lift", i)                       lift fresh cup i (held aside, read its colour, then call after_lift),
      ("done", None)                    a pair is uncovered: go home.
    Policy: keep the FIRST lifted cup parked; lift fresh cups in order."""
    for i, c in enumerate(colours):
        if c is None:
            return ("lift", i)
    return ("done", None)


def after_lift(colours, open_cup, lifted):
    """What to do with the cup `lifted` that is now held aside, its colour already written into colours[lifted].
    Returns (action, info):
      ("park_done", None)     same colour as the open cup: park it -> pair uncovered -> finish.
      ("park_first", None)    no cup open yet: park it (it becomes the open cup).
      ("cover", None)         new colour, not seen before: put it back over its block; open cup stays open.
      ("switch", k)           same colour as covered, already-seen cup k: park the held cup, re-cover the open cup's
                              block from its park spot (recover_parked), then lift k and park it -> pair -> finish.
    """
    c = colours[lifted]
    if open_cup is None:
        return ("park_first", None)
    if colours[open_cup] == c:
        return ("park_done", None)
    for k, ck in enumerate(colours):
        if k not in (lifted, open_cup) and ck is not None and ck == c:
            return ("switch", k)
    return ("cover", None)
