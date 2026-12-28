"""Influence of one source unit on later units under three 2D decay rules.

Usage: python3 -I check_2d_decay_kernels.py [A] [SIDE]

Defaults: A = 0.9 (the same decay on every edge), SIDE = 48. The source sits
at (8, 8), so every target in the printed range is an interior unit with two
parents. Pure stdlib, no input files.

Rules (constant decay `a`, input weight 1 at the source):

1. `mamba2d`: h(i,j) = 1/2 (a h(i-1,j) + a h(i,j-1)) at interior units
   (Mamba2D code `wf_cuda.cu:58-69`).
2. `chimera`: h(i,j) = 1/sqrt(2) (a h(i-1,j) + a h(i,j-1)) at interior units
   (Chimera Prop. 4.3, one DAG of the four).
3. `ppma`: the product of decays along the two L-shaped paths, summed:
   2 a^(m+n) for m, n > 0, and a^(m+n) on the axes (PPMA Eq. 3-4, one
   quadrant only).

It prints the weight at offsets (m, n) from the source, and the ratio of the
diagonal weight (k, k) to the axis weight (2k, 0) at the same Manhattan
distance 2k.
"""

import math
import sys


def path_sum(side, a, factor):
    s = 8
    w = [[0.0] * side for _ in range(side)]
    w[s][s] = 1.0
    for i in range(s, side):
        for j in range(s, side):
            if i == s and j == s:
                continue
            up = w[i - 1][j] if i - 1 >= s else 0.0
            left = w[i][j - 1] if j - 1 >= s else 0.0
            w[i][j] = factor * a * (up + left)
    return lambda m, n: w[s + m][s + n]


def main():
    a = float(sys.argv[1]) if len(sys.argv) > 1 else 0.9
    side = int(sys.argv[2]) if len(sys.argv) > 2 else 48
    rules = {
        "mamba2d": path_sum(side, a, 0.5),
        "chimera": path_sum(side, a, 1.0 / math.sqrt(2.0)),
        "ppma": lambda m, n: (2.0 if m > 0 and n > 0 else 1.0) * a ** (m + n),
    }
    offsets = [(1, 0), (1, 1), (4, 0), (2, 2), (8, 0), (4, 4), (16, 0), (8, 8)]
    print(f"a = {a}")
    print("offset   " + "  ".join(f"{name:>10s}" for name in rules))
    for m, n in offsets:
        print(f"({m:2d},{n:2d})  " + "  ".join(f"{f(m, n):10.4g}" for f in rules.values()))
    for k in (2, 4, 8, 16):
        print(f"diag/axis at Manhattan {2 * k:2d}: " + "  ".join(
            f"{name}={f(k, k) / f(2 * k, 0):8.3g}" for name, f in rules.items()))


if __name__ == "__main__":
    main()
