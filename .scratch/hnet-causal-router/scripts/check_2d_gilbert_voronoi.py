"""Two checks for research-2d: a Hilbert-like order on any rectangle, and
nearest-kept plug-back on structured kept masks.

Usage: python3 -I check_2d_gilbert_voronoi.py [TRIALS] [SEED]

Defaults: TRIALS = 200, SEED = 0. Pure stdlib, no input files.

1. `gilbert`: the generalized Hilbert curve of Jakub Cervený (gilbert2d,
   https://github.com/jakubcerveny/gilbert), reimplemented here. For each grid
   it checks that the curve visits every cell once and that every step moves to
   a 4-neighbour. Sides of the same parity give no other step; sides of mixed
   parity can need one diagonal step (28 x 29 shows it). Then it cuts the curve into runs with i.i.d. geometric lengths
   of mean N, as `check_2d_chunk_shapes.py` does, and prints the same chunk
   statistics. 28 x 28 is MNIST without padding; 32 x 32 Hilbert is the padded
   grid of research-2d Design A.
2. `voronoi`: DC-DiT nearest-kept plug-back (squared Euclidean distance, ties
   to the lowest raster index) on 32 x 32 with kept masks that have structure:
   strokes, clusters and a lattice. It prints the share of multi-cell chunks
   with more than one 4-connected part.
"""

import math
import random
import sys


def sgn(x):
    return (x > 0) - (x < 0)


def gilbert2d(width, height):
    """Cells (x, y) of the generalized Hilbert curve on a width x height grid."""

    def gen(x, y, ax, ay, bx, by):
        w, h = abs(ax + ay), abs(bx + by)
        dax, day, dbx, dby = sgn(ax), sgn(ay), sgn(bx), sgn(by)
        if h == 1:
            for _ in range(w):
                yield (x, y)
                x, y = x + dax, y + day
            return
        if w == 1:
            for _ in range(h):
                yield (x, y)
                x, y = x + dbx, y + dby
            return
        ax2, ay2, bx2, by2 = ax // 2, ay // 2, bx // 2, by // 2
        w2, h2 = abs(ax2 + ay2), abs(bx2 + by2)
        if 2 * w > 3 * h:
            if (w2 % 2) and (w > 2):
                ax2, ay2 = ax2 + dax, ay2 + day
            yield from gen(x, y, ax2, ay2, bx, by)
            yield from gen(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
        else:
            if (h2 % 2) and (h > 2):
                bx2, by2 = bx2 + dbx, by2 + dby
            yield from gen(x, y, bx2, by2, ax2, ay2)
            yield from gen(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)
            yield from gen(x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby),
                           -bx2, -by2, -(ax - ax2), -(ay - ay2))

    if width >= height:
        yield from gen(0, 0, width, 0, 0, height)
    else:
        yield from gen(0, 0, 0, height, width, 0)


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


def runs(order, n, rng):
    chunks, cur = [], []
    for cell in order:
        cur.append(cell)
        if rng.random() < 1.0 / n:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def nearest_kept(side, kept):
    kept = sorted(kept)
    groups = {k: [] for k in kept}
    for i in range(side * side):
        r, c = divmod(i, side)
        best = None
        for k in kept:
            kr, kc = divmod(k, side)
            dist = (r - kr) ** 2 + (c - kc) ** 2
            if best is None or dist < best[0]:
                best = (dist, k)
        groups[best[1]].append((r, c))
    return list(groups.values())


def mask_strokes(side, rng):
    kept = {i for i in range(side * side) if rng.random() < 0.03}
    for _ in range(4):
        c0, c1, c2, c3 = (rng.uniform(4, side - 4) for _ in range(4))
        for s in range(200):
            t = s / 199
            r = int(c0 + 10 * math.sin(2 * math.pi * t + c1))
            q = int(c2 + 10 * math.cos(3 * math.pi * t + c3))
            if 0 <= r < side and 0 <= q < side and rng.random() < 0.35:
                kept.add(r * side + q)
    return kept


def mask_clusters(side, rng):
    kept = {0}
    for _ in range(6):
        cr, cc = rng.randrange(side), rng.randrange(side)
        for i in range(side * side):
            r, q = divmod(i, side)
            if (r - cr) ** 2 + (q - cc) ** 2 < 16 and rng.random() < 0.4:
                kept.add(i)
    return kept


def mask_lattice(side, rng):
    off = rng.randrange(3)
    return {r * side + q for r in range(off, side, 3) for q in range(off, side, 3)}


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    bad = 0
    for w, h in ((28, 28), (14, 14), (28, 20), (32, 32), (28, 29)):
        path = list(gilbert2d(w, h))
        cover = len(path) == w * h and len(set(path)) == w * h
        jumps = sum(1 for a, b in zip(path, path[1:]) if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1)
        print(f"gilbert {w:2d}x{h:2d}: visits every cell once: {cover}; steps that are not 4-neighbours: {jumps}")
        if (w - h) % 2 == 0:
            bad += (not cover) or jumps > 0
    orders = {
        "gilbert 28x28": [(y, x) for x, y in gilbert2d(28, 28)],
        "hilbert 32x32": [(y, x) for x, y in (hilbert_d2xy(32, d) for d in range(1024))],
        "raster 28x28": [divmod(i, 28) for i in range(784)],
    }
    for n in (4.0, 7.29):
        for name, order in orders.items():
            rng = random.Random(seed)
            tot = [0, 0, 0, 0.0, 0.0]
            for _ in range(trials):
                k, m, s, f, a = stats(runs(order, n, rng))
                tot = [tot[0] + k, tot[1] + m, tot[2] + s, tot[3] + f, tot[4] + a]
            print(f"N={n:5.2f} {name:14s} chunks/img={tot[0] / trials:6.1f} multi={tot[1]:7d} "
                  f"split4={tot[2]:5d} ({100.0 * tot[2] / max(tot[1], 1):5.2f} %) "
                  f"fill={tot[3] / trials:5.3f} aspect={tot[4] / trials:5.2f}")
    rng = random.Random(seed)
    for name, make in (("strokes", mask_strokes), ("clusters", mask_clusters), ("lattice", mask_lattice)):
        multi = split = kept_n = 0
        reps = max(trials // 20, 1)
        for _ in range(reps):
            kept = make(32, rng)
            kept_n += len(kept)
            k, m, s, _, _ = stats(nearest_kept(32, kept))
            multi += m
            split += s
        print(f"nearest-kept, {name:8s} masks ({reps} masks, {kept_n / reps:5.1f} kept each): "
              f"split {split} / {multi} multi-cell chunks ({100.0 * split / max(multi, 1):4.2f} %)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
