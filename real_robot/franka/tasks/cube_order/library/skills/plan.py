"""Minimum-move plan for reordering cubes on a row of cells with empty cells as buffers."""


def plan_moves(occupancy, target_order):
    """Breadth-first search for the fewest moves.

    occupancy: list per cell (left to right in the side view) of a colour or None (empty).
    target_order: colours as they must read left to right (empty cells anywhere).
    One move = one cube to an empty cell. Returns {"ok", "moves": [(colour, src_cell, dst_cell), ...], "final": [...]}.
    ok False if the colours on the cells are not exactly target_order's colours.
    """
    start = tuple(occupancy)
    if sorted(c for c in start if c is not None) != sorted(target_order):
        return {"ok": False, "moves": [], "final": list(start), "why": "colours on the cells != target colours"}

    def done(t):
        return [c for c in t if c is not None] == list(target_order)

    prev = {start: None}
    q = [start]
    qi = 0
    end = None
    while qi < len(q):
        t = q[qi]
        qi += 1
        if done(t):
            end = t
            break
        for e in [i for i, c in enumerate(t) if c is None]:
            for i, c in enumerate(t):
                if c is None:
                    continue
                u = list(t)
                u[e], u[i] = c, None
                u = tuple(u)
                if u not in prev:
                    prev[u] = (t, (c, i, e))
                    q.append(u)
    moves = []
    x = end
    while prev[x] is not None:
        moves.append(prev[x][1])
        x = prev[x][0]
    moves.reverse()
    return {"ok": True, "moves": moves, "final": list(end)}
