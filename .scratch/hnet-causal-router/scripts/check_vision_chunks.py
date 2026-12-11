"""Check the extracted data of Cartesia Fig 15 (vision-chunks-figure).

Reads the JS bundle as text (never executes it) and runs the five-step test
from section 2 ("Images in the posts") of research.md on all nine images.

Usage:
    python3 -I check_vision_chunks.py <path/to/vision-chunks-figure.Ceec966k.js>
"""

import base64
import collections
import re
import struct
import sys

GRID = 32
CELLS = GRID * GRID


def parse_bundle(path: str):
    text = open(path, encoding="utf-8").read()

    # Check image dimensions from asset objects `{src:`/_astro/...`,width:256,height:256,...}`
    assets = re.findall(
        r"src:`(/_astro/[^`]+)`,width:(\d+),height:(\d+),format:`([^`]+)`", text
    )

    # Check declared grid constant `S=32`
    m_grid = re.search(r"\bS=(\d+)\b", text)
    grid_s = int(m_grid.group(1)) if m_grid else None

    # Extract image names in order from `x=[[`redshank`,...],...]`
    m_x = re.search(r"x=\[(.*?)\],S=", text)
    names = re.findall(r"\[`([^`]+)`", m_x.group(1)) if m_x else []

    # Extract y=[{l:`...`,c:`...`,n:177},...]
    m_y = re.search(r"y=\[(.*?)\],b=", text)
    if not m_y:
        raise ValueError("Could not locate y=[...] array in bundle")

    entries = []
    for m in re.finditer(r"\{l:`([^`]+)`,c:`([^`]+)`,n:(\d+)\}", m_y.group(1)):
        raw = base64.b64decode(m.group(1))
        assert len(raw) == 2 * CELLS, f"Expected {2 * CELLS} bytes, got {len(raw)}"
        labels = list(struct.unpack(f"<{CELLS}H", raw))
        colors = m.group(2)
        n = int(m.group(3))
        entries.append({"labels": labels, "colors": colors, "n": n})

    # Verify exact fields present on y entries
    field_keys = set(re.findall(r"\{([^}]+)\}", m_y.group(1))[0].split(","))
    key_names = sorted({k.split(":")[0] for k in field_keys})

    assert len(names) == len(entries), f"names ({len(names)}) != entries ({len(entries)})"
    for name, entry in zip(names, entries):
        entry["name"] = name

    return {
        "assets": assets,
        "grid_s": grid_s,
        "entry_keys": key_names,
        "entries": entries,
    }


def aligned_block_constant(labels, k):
    """Return True if labels are constant on every aligned k x k block of the 32x32 grid."""
    if GRID % k != 0:
        return False
    for br in range(0, GRID, k):
        for bc in range(0, GRID, k):
            v = labels[br * GRID + bc]
            for dr in range(k):
                for dc in range(k):
                    if labels[(br + dr) * GRID + (bc + dc)] != v:
                        return False
    return True


def hilbert_d2xy(n, d):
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


def zorder_index(r, c, row_major=True):
    """Interleave 5-bit r and c into a 10-bit Morton code."""
    z = 0
    for bit in range(5):
        if row_major:
            z |= ((c >> bit) & 1) << (2 * bit)
            z |= ((r >> bit) & 1) << (2 * bit + 1)
        else:
            z |= ((r >> bit) & 1) << (2 * bit)
            z |= ((c >> bit) & 1) << (2 * bit + 1)
    return z


def build_orders():
    orders = {}
    orders["raster_row"] = [r * GRID + c for r in range(GRID) for c in range(GRID)]
    orders["raster_col"] = [r * GRID + c for c in range(GRID) for r in range(GRID)]
    orders["snake_row"] = [
        r * GRID + (c if r % 2 == 0 else GRID - 1 - c)
        for r in range(GRID)
        for c in range(GRID)
    ]
    orders["snake_col"] = [
        (r if c % 2 == 0 else GRID - 1 - r) * GRID + c
        for c in range(GRID)
        for r in range(GRID)
    ]
    orders["hilbert_xy"] = [
        y * GRID + x for d in range(CELLS) for (x, y) in [hilbert_d2xy(GRID, d)]
    ]
    orders["hilbert_yx"] = [
        x * GRID + y for d in range(CELLS) for (x, y) in [hilbert_d2xy(GRID, d)]
    ]
    orders["zorder_row"] = sorted(
        range(CELLS), key=lambda idx: zorder_index(idx // GRID, idx % GRID, True)
    )
    orders["zorder_col"] = sorted(
        range(CELLS), key=lambda idx: zorder_index(idx // GRID, idx % GRID, False)
    )
    for name, seq in orders.items():
        assert len(seq) == CELLS and len(set(seq)) == CELLS, f"Invalid order {name}"
    return orders


def count_runs_per_chunk(labels, order):
    """Count contiguous intervals (runs) of each chunk label along `order`."""
    runs = collections.Counter()
    prev = None
    for idx in order:
        lab = labels[idx]
        if lab != prev:
            runs[lab] += 1
            prev = lab
    return runs


def count_connected_components(labels, connectivity=4):
    """Count 4- or 8-connected components for every chunk label on the 32x32 grid."""
    if connectivity == 4:
        deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    elif connectivity == 8:
        deltas = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]
    else:
        raise ValueError(connectivity)

    visited = [False] * CELLS
    comps = collections.Counter()
    for start in range(CELLS):
        if visited[start]:
            continue
        lab = labels[start]
        comps[lab] += 1
        stack = [start]
        visited[start] = True
        while stack:
            cur = stack.pop()
            r, c = divmod(cur, GRID)
            for dr, dc in deltas:
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID and 0 <= nc < GRID:
                    ni = nr * GRID + nc
                    if not visited[ni] and labels[ni] == lab:
                        visited[ni] = True
                        stack.append(ni)
    return comps


def first_appearance_order(labels):
    seen = {}
    for pos, lab in enumerate(labels):
        if lab not in seen:
            seen[lab] = pos
    return seen


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <path/to/vision-chunks-figure.Ceec966k.js>", file=sys.stderr)
        sys.exit(2)

    data = parse_bundle(sys.argv[1])
    orders = build_orders()

    print("=== Bundle metadata ===")
    print(f"grid_s: {data['grid_s']} ({CELLS} cells)")
    print(f"assets: {len(data['assets'])} images, sizes: {sorted({(w, h, fmt) for _, w, h, fmt in data['assets']})}")
    print(f"entry keys in y: {data['entry_keys']} (no probabilities or denoising steps)")
    print()

    # Step 1: check sub-block constancy and label indexing
    print("=== Step 1 & Step 4: Grid, chunk counts, compression ratios ===")
    total_chunks = 0
    total_multi = 0
    total_cells = 0
    for e in data["entries"]:
        labs = e["labels"]
        counts = collections.Counter(labs)
        uniq = sorted(counts.keys())
        assert len(uniq) == e["n"], f"{e['name']}: unique={len(uniq)} != n={e['n']}"
        assert uniq == list(range(e["n"])), f"{e['name']}: labels not 0..n-1"
        assert len(e["colors"]) == e["n"], f"{e['name']}: color len != n"

        # Check if chunk IDs follow first appearance in row-major raster order
        fa = first_appearance_order(labs)
        id_by_fa = [lab for lab, _ in sorted(fa.items(), key=lambda kv: kv[1])]
        is_raster_numbered = id_by_fa == list(range(e["n"]))

        b2 = aligned_block_constant(labs, 2)
        b4 = aligned_block_constant(labs, 4)
        sizes = sorted(counts.values())
        n_single = sum(1 for v in sizes if v == 1)
        n_multi = e["n"] - n_single
        ratio = CELLS / e["n"]
        total_chunks += e["n"]
        total_multi += n_multi
        total_cells += CELLS

        print(
            f"{e['name']:14s} | n={e['n']:3d} | ratio={ratio:5.2f}x | "
            f"1-cell={n_single:3d} multi={n_multi:3d} | "
            f"max_chunk={max(sizes):3d} ({100*max(sizes)/CELLS:4.1f}%) | "
            f"const_2x2={b2} const_4x4={b4} | id_raster_order={is_raster_numbered}"
        )

    print(
        f"TOTAL (9 imgs) | chunks={total_chunks} (multi-cell={total_multi}) | "
        f"cells={total_cells} | mean_ratio={total_cells/total_chunks:.2f}x"
    )
    print()

    # Step 2: 1-D order contiguity
    print("=== Step 2: 1-D order contiguity (all chunks vs multi-cell chunks) ===")
    for order_name, order_seq in orders.items():
        one_run_all = 0
        one_run_multi = 0
        total_runs = 0
        max_runs = 0
        for e in data["entries"]:
            labs = e["labels"]
            sizes = collections.Counter(labs)
            runs = count_runs_per_chunk(labs, order_seq)
            for lab, rcount in runs.items():
                total_runs += rcount
                if rcount > max_runs:
                    max_runs = rcount
                if rcount == 1:
                    one_run_all += 1
                    if sizes[lab] >= 2:
                        one_run_multi += 1
        print(
            f"{order_name:12s} | 1-run all: {one_run_all:4d}/{total_chunks} ({100*one_run_all/total_chunks:5.1f}%) | "
            f"1-run multi: {one_run_multi:3d}/{total_multi} ({100*one_run_multi/total_multi:5.1f}%) | "
            f"total_runs={total_runs:4d} (mean={total_runs/total_chunks:.2f}, max={max_runs})"
        )
    print()

    # Step 3: 4-connected and 8-connected components
    print("=== Step 3: 4-connected and 8-connected components ===")
    tot_c4_gt1 = 0
    tot_c8_gt1 = 0
    tot_c4_eq1_multi = 0
    tot_c8_eq1_multi = 0
    tot_parts4 = 0
    tot_parts8 = 0
    for e in data["entries"]:
        labs = e["labels"]
        sizes = collections.Counter(labs)
        c4 = count_connected_components(labs, 4)
        c8 = count_connected_components(labs, 8)
        gt1_4 = [lab for lab, k in c4.items() if k > 1]
        gt1_8 = [lab for lab, k in c8.items() if k > 1]
        eq1_4_m = [lab for lab, k in c4.items() if k == 1 and sizes[lab] >= 2]
        eq1_8_m = [lab for lab, k in c8.items() if k == 1 and sizes[lab] >= 2]
        tot_c4_gt1 += len(gt1_4)
        tot_c8_gt1 += len(gt1_8)
        tot_c4_eq1_multi += len(eq1_4_m)
        tot_c8_eq1_multi += len(eq1_8_m)
        tot_parts4 += sum(c4.values())
        tot_parts8 += sum(c8.values())

        max4_lab = max(c4, key=lambda l: (c4[l], sizes[l]))
        max8_lab = max(c8, key=lambda l: (c8[l], sizes[l]))
        print(
            f"{e['name']:14s} | n={e['n']:3d} multi={sum(1 for v in sizes.values() if v>=2):3d} | "
            f"4-conn >1 part: {len(gt1_4):2d} (max={c4[max4_lab]:2d} parts, chunk {max4_lab}, {sizes[max4_lab]} cells) | "
            f"8-conn >1 part: {len(gt1_8):2d} (max={c8[max8_lab]:2d} parts, chunk {max8_lab}, {sizes[max8_lab]} cells)"
        )

    print(
        f"TOTAL (9 imgs) | 4-conn >1 part: {tot_c4_gt1}/{total_chunks} ({100*tot_c4_gt1/total_chunks:.1f}% of all, "
        f"{100*tot_c4_gt1/total_multi:.1f}% of multi) | total 4-parts={tot_parts4}"
    )
    print(
        f"TOTAL (9 imgs) | 8-conn >1 part: {tot_c8_gt1}/{total_chunks} ({100*tot_c8_gt1/total_chunks:.1f}% of all, "
        f"{100*tot_c8_gt1/total_multi:.1f}% of multi) | total 8-parts={tot_parts8}"
    )

    # Extra check: among 4-connected multi-cell chunks, how many fail ALL 8 candidate 1-D orders?
    conn4_multi_fail_all = 0
    for e in data["entries"]:
        labs = e["labels"]
        sizes = collections.Counter(labs)
        c4 = count_connected_components(labs, 4)
        runs_by_order = {on: count_runs_per_chunk(labs, oseq) for on, oseq in orders.items()}
        for lab, sz in sizes.items():
            if sz >= 2 and c4[lab] == 1:
                if all(runs_by_order[on][lab] > 1 for on in orders):
                    conn4_multi_fail_all += 1
    print(
        f"4-connected multi-cell chunks failing ALL 8 candidate 1-D orders: "
        f"{conn4_multi_fail_all}/{tot_c4_eq1_multi}"
    )


if __name__ == "__main__":
    main()
