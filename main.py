import os
import sys

# Futoshiki solver: bitmask domains, bound propagation through inequality
# chains (including empty cells), row/column forward checking with hidden
# singles, and MRV branching.  Stdlib only, deterministic.

_PEERS = {}
_UNITS = {}


def _layout(n):
    """Peers (same row/column) and units (rows then columns) for size n."""
    peers = _PEERS.get(n)
    if peers is None:
        peers = []
        for r in range(n):
            for c in range(n):
                cell_peers = [r * n + cc for cc in range(n) if cc != c]
                cell_peers += [rr * n + c for rr in range(n) if rr != r]
                peers.append(cell_peers)
        units = [[r * n + c for c in range(n)] for r in range(n)]
        units += [[r * n + c for r in range(n)] for c in range(n)]
        _PEERS[n] = peers
        _UNITS[n] = units
    return peers, _UNITS[n]


def _propagate(dom, stack, n, peers, units, succ, pred):
    """Prune domains in place until fixpoint.  Return False on contradiction.

    ``stack`` holds cells whose domain just shrank.  A changed cell prunes:
      * its row/column peers, if it became a singleton;
      * each successor j (cell < j): values <= min(cell) leave j;
      * each predecessor p (p < cell): values >= max(cell) leave p.
    Because a pruned neighbour is pushed back on the stack, bounds travel
    along whole inequality chains through still-empty cells, not only
    between filled ones.  When the stack drains, hidden singles in every
    row/column are assigned and propagation resumes.
    """
    while True:
        while stack:
            i = stack.pop()
            d = dom[i]
            if d == 0:
                return False
            if d & (d - 1) == 0:
                keep = ~d
                for p in peers[i]:
                    old = dom[p]
                    if old & d:
                        new = old & keep
                        if new == 0:
                            return False
                        dom[p] = new
                        stack.append(p)
            low = (d & -d).bit_length()   # smallest value still possible
            high = d.bit_length()         # largest value still possible
            # Successors must exceed low: clear value bits 1..low.
            clear_low = (1 << low) - 1
            for j in succ[i]:
                old = dom[j]
                new = old & ~clear_low
                if new != old:
                    if new == 0:
                        return False
                    dom[j] = new
                    stack.append(j)
            # Predecessors must stay below high: keep only bits 1..high-1.
            keep_below = (1 << (high - 1)) - 1
            for p in pred[i]:
                old = dom[p]
                new = old & keep_below
                if new != old:
                    if new == 0:
                        return False
                    dom[p] = new
                    stack.append(p)
        # Hidden singles: a value that fits in only one cell of a row or
        # column is forced there; a value that fits nowhere is a dead end.
        # Bitmask form: ``once`` collects values seen, ``twice`` values
        # seen in at least two cells, so once & ~twice are the singles.
        forced = False
        full = (1 << n) - 1
        for unit in units:
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            if once != full:
                return False
            singles = once & ~twice
            while singles:
                bit = singles & -singles
                singles ^= bit
                for i in unit:
                    if dom[i] & bit:
                        if dom[i] != bit:
                            dom[i] = bit
                            stack.append(i)
                            forced = True
                        break
        if not forced:
            return True


def _search(dom, n, peers, units, succ, pred, degree):
    """MRV branch and bound over propagated domains; returns solved dom."""
    best = -1
    best_size = n + 1
    best_degree = -1
    for i, d in enumerate(dom):
        size = d.bit_count()
        if 1 < size < best_size or (
            size == best_size and degree[i] > best_degree
        ):
            best = i
            best_size = size
            best_degree = degree[i]
            if size == 2 and degree[i] >= 4:
                break
    if best < 0:
        return dom
    # Value order: cells that must stay below many others try low values
    # first, cells that must exceed many others try high values first.
    bits = []
    d = dom[best]
    while d:
        bit = d & -d
        bits.append(bit)
        d ^= bit
    if len(pred[best]) > len(succ[best]):
        bits.reverse()
    for bit in bits:
        child = dom[:]
        child[best] = bit
        if _propagate(child, [best], n, peers, units, succ, pred):
            solved = _search(child, n, peers, units, succ, pred, degree)
            if solved is not None:
                return solved
    return None


def _solve_one(n, givens, ineqs):
    peers, units = _layout(n)
    m = n * n
    succ = [[] for _ in range(m)]
    pred = [[] for _ in range(m)]
    for a, b in ineqs:
        if b not in succ[a]:
            succ[a].append(b)
            pred[b].append(a)
    degree = [len(succ[i]) + len(pred[i]) for i in range(m)]

    # Static chain bounds: the longest run of "<" ending at a cell raises
    # its minimum, the longest run starting there lowers its maximum.
    # Kahn topological order; cells on a (impossible in a valid puzzle)
    # cycle simply keep the trivial bounds instead of looping forever.
    indegree = [len(pred[i]) for i in range(m)]
    queue = [i for i in range(m) if indegree[i] == 0]
    order = []
    head = 0
    while head < len(queue):
        i = queue[head]
        head += 1
        order.append(i)
        for j in succ[i]:
            indegree[j] -= 1
            if indegree[j] == 0:
                queue.append(j)
    lo = [1] * m
    for i in order:
        nxt = lo[i] + 1
        for j in succ[i]:
            if lo[j] < nxt:
                lo[j] = nxt
    hi = [n] * m
    for i in reversed(order):
        prv = hi[i] - 1
        for p in pred[i]:
            if hi[p] > prv:
                hi[p] = prv

    full = (1 << n) - 1
    dom = []
    for i in range(m):
        g = givens[i]
        if g:
            dom.append(1 << (g - 1))
        else:
            mask = full & ~((1 << (lo[i] - 1)) - 1)
            mask &= (1 << hi[i]) - 1
            dom.append(mask)
    if not _propagate(dom, list(range(m)), n, peers, units, succ, pred):
        return None
    return _search(dom, n, peers, units, succ, pred, degree)


def solve_text(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out_lines = []
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        m = n * n
        givens = nums[pos:pos + m]
        pos += m
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        dom = _solve_one(n, givens, ineqs)
        for r in range(n):
            row = dom[r * n:(r + 1) * n]
            out_lines.append(" ".join(str(d.bit_length()) for d in row))
    return "\n".join(out_lines) + "\n"


def main():
    in_name = None
    try:
        for name in os.listdir("/input"):
            if name.endswith(".in"):
                in_name = name
                break
    except OSError:
        in_name = None
    if in_name is not None:
        with open("/input/" + in_name, "rb") as fh:
            data = fh.read()
        result = solve_text(data)
        out_path = "/output/" + in_name[:-3] + ".out"
        with open(out_path, "w") as fh:
            fh.write(result)
    else:
        data = sys.stdin.buffer.read()
        if data.strip():
            sys.stdout.write(solve_text(data))


if __name__ == "__main__":
    main()
