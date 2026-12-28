"""Shape statistics of 2D chunks under three chunk rules on a square grid.

Usage: python3 -I check_2d_chunk_shapes.py [SIDE] [TRIALS] [SEED]

Defaults: SIDE = 32 (the grid of Cartesia Fig 15 and of a DC-DiT latent at
256 px), TRIALS = 200, SEED = 0. Pure stdlib, no input files.

Rules:

1. `voronoi`: DC-DiT plug-back. Keep each cell with probability 1/N, force
   the first and the last cell in raster order (`dc.py:80-81`), and give each
   cell the index of its nearest kept cell (squared Euclidean distance, ties to
   the lowest raster index, as `torch.argmin` does).
2. `raster_runs`: a 1-D H-Net in raster order. Chunk lengths are i.i.d.
   geometric with mean N. A chunk is a run of the raster order.
3. `hilbert_runs`: the same runs in Hilbert order.

For each rule it prints the chunk count, the share of multi-cell chunks with
more than one 4-connected part, and the mean bounding-box fill (cells / box
area) and mean box aspect (long side / short side) of multi-cell chunks.
"""

import random
import sys


def hilbert_d2xy(n, d):
    """Cell (x, y) of index d on the Hilbert curve of an n x n grid (n = 2^k)."""
    x = y = 0
    s = 1
    t = d
    while s < n:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y


def parts4(cells):
    """Number of 4-connected parts of a set of (row, col) cells."""
    left = set(cells)
    count = 0
    while left:
        count += 1
        stack = [left.pop()]
        while stack:
            r, c = stack.pop()
            for nb in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if nb in left:
                    left.remove(nb)
                    stack.append(nb)
    return count


def stats(chunks):
    multi = [c for c in chunks if len(c) > 1]
    split = sum(1 for c in multi if parts4(c) > 1)
    fill = aspect = 0.0
    for c in multi:
        rows = [r for r, _ in c]
        cols = [q for _, q in c]
        h = max(rows) - min(rows) + 1
        w = max(cols) - min(cols) + 1
        fill += len(c) / (h * w)
        aspect += max(h, w) / min(h, w)
    m = max(len(multi), 1)
    return len(chunks), len(multi), split, fill / m, aspect / m


def voronoi(side, n, rng):
    total = side * side
    kept = [i for i in range(total) if rng.random() < 1.0 / n]
    kept = sorted(set(kept) | {0, total - 1})
    groups = {k: [] for k in kept}
    for i in range(total):
        r, c = divmod(i, side)
        best = None
        for k in kept:
            kr, kc = divmod(k, side)
            dist = (r - kr) ** 2 + (c - kc) ** 2
            if best is None or dist < best[0]:
                best = (dist, k)
        groups[best[1]].append((r, c))
    return list(groups.values())


def runs(order, n, rng):
    chunks = []
    cur = []
    for cell in order:
        cur.append(cell)
        if rng.random() < 1.0 / n:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def main():
    side = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    assert side & (side - 1) == 0, "SIDE must be a power of two for the Hilbert order"
    raster = [divmod(i, side) for i in range(side * side)]
    hilbert = []
    for d in range(side * side):
        x, y = hilbert_d2xy(side, d)
        hilbert.append((y, x))
    for n in (4.0, 7.29):
        rng = random.Random(seed)
        for name, make in (
            ("voronoi", lambda: voronoi(side, n, rng)),
            ("raster_runs", lambda: runs(raster, n, rng)),
            ("hilbert_runs", lambda: runs(hilbert, n, rng)),
        ):
            tot = [0, 0, 0, 0.0, 0.0]
            for _ in range(trials):
                k, m, s, f, a = stats(make())
                tot[0] += k
                tot[1] += m
                tot[2] += s
                tot[3] += f
                tot[4] += a
            print(
                f"N={n:5.2f} {name:13s} chunks/img={tot[0] / trials:7.1f} "
                f"multi={tot[1]:7d} split4={tot[2]:6d} ({100.0 * tot[2] / max(tot[1], 1):5.2f} %) "
                f"fill={tot[3] / trials:5.3f} aspect={tot[4] / trials:5.2f}"
            )


if __name__ == "__main__":
    main()
