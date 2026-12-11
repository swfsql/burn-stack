"""Throwaway checks of the chunk-viewer data of the Cartesia posts.

Run: python3 -I check_router_data.py <dir with *.jsonl>
"""
import collections
import json
import pathlib
import sys

d = pathlib.Path(sys.argv[1])
files = sorted(d.glob("*.jsonl"))

tot = collections.Counter()
mismatch_examples = []
shift_stats = collections.Counter()
len_hist = collections.Counter()
first_p = []
first_marked = 0
last_marked = 0
n_ex = 0
lh_first0 = 0
sub1 = 0
p1_agree = collections.Counter()
space_stats = collections.Counter()


def kind(bs, t):
    b = bs[t]
    if b < 0x80:
        return "ascii"
    if b >= 0xC0:
        return "lead"
    return "cont"


def char_end(bs, t):
    # True if byte t is the last byte of its UTF-8 character.
    if t + 1 >= len(bs):
        return True
    return not (0x80 <= bs[t + 1] < 0xC0)


for f in files:
    for line in f.open():
        ex = json.loads(line)
        n_ex += 1
        bs = ex["text"].encode("utf-8")
        n = ex["n_bytes"]
        assert len(bs) == n, (ex["name"], len(bs), n)
        h = ex["hnet"]
        assert h["marks"] == "end"
        e0 = h["stage0"]
        e1 = h["stage1"]
        s0 = set(e0)
        p0 = h["p0"]
        p1 = h["p1"]
        assert len(p0) == n and len(p1) == len(e0)
        # A: p0 > 0.5 vs marks (p == 0.5 counts as above, see README).
        bad_marked = [t for t in e0 if p0[t] < 0.5]
        bad_unmarked = [t for t in range(n) if t not in s0 and p0[t] >= 0.5]
        two_byte = ex["src"] in ("Greek", "Russian", "Persian")
        tot["unmarked_p_gt_half_" + ("two_byte" if two_byte else "other")] += sum(
            1 for t in bad_unmarked if p0[t] > 0.5)
        tot["unmarked_p_eq_half_" + ("two_byte" if two_byte else "other")] += sum(
            1 for t in bad_unmarked if p0[t] == 0.5)
        tot["examples_" + ("two_byte" if two_byte else "other")] += 1
        tot["marked"] += len(e0)
        tot["marked_p_lt_half"] += len(bad_marked)
        tot["unmarked_p_ge_half"] += len(bad_unmarked)
        if bad_marked or bad_unmarked:
            mismatch_examples.append(
                (f.stem, ex["src"], ex["name"][:40], len(bad_marked), len(bad_unmarked))
            )
            # E: does a shift of one byte explain it?
            for t in bad_unmarked:
                shift_stats[("unmarked_p_high", kind(bs, t),
                             "next_marked" if (t + 1) in s0 else "next_unmarked")] += 1
            for t in bad_marked:
                shift_stats[("marked_p_low", kind(bs, t),
                             "prev_p_high" if t > 0 and p0[t - 1] >= 0.5 else "prev_p_low")] += 1
        # B, C: first and last byte.
        first_p.append(p0[0])
        first_marked += 0 in s0
        last_marked += (n - 1) in s0
        # F: ends inside a character.
        tot["ends_inside_char"] += sum(1 for t in e0 if not char_end(bs, t))
        # G: chunk lengths.
        prev = -1
        for t in e0:
            len_hist[min(t - prev, 20)] += 1
            prev = t
        # D: stage 1 subset and p1 rule.
        sub1 += set(e1) <= s0
        s1 = set(e1)
        for k, t in enumerate(e0):
            p1_agree[(p1[k] >= 0.5, t in s1)] += 1
            if (p1[k] >= 0.5) != (t in s1):
                p1_agree[("mismatch", ex["src"], p1[k] >= 0.5, p1[k] == 0.5,
                          "prev_p1_high" if k > 0 and p1[k - 1] >= 0.9 else "prev_p1_low")] += 1
        # H: LH-Net.
        lh = ex.get("lhnet")
        if lh is None:
            tot["no_lhnet"] += 1
            ls0 = set()
        else:
            assert lh["marks"] == "start"
            lh_first0 += lh["stage0"][0] == 0
            ls0 = set(lh["stage0"])
            tot["lhnet_examples"] += 1
        # Space placement: an ASCII space followed by a non-space byte.
        for t in range(n - 1):
            if lh is not None and bs[t] == 0x20 and bs[t + 1] != 0x20:
                space_stats["space"] += 1
                space_stats["hnet_end_at_space"] += t in s0
                space_stats["hnet_end_before_space"] += (t - 1) in s0
                space_stats["lhnet_start_at_space"] += t in ls0
                space_stats["lhnet_start_after_space"] += (t + 1) in ls0

print("examples", n_ex)
print("totals", dict(tot))
print("examples with a p0/mark mismatch", len(mismatch_examples))
for m in mismatch_examples:
    print("  ", m)
print("shift stats")
for k, v in sorted(shift_stats.items()):
    print("  ", k, v)
print("byte 0 marked as an end:", first_marked, "of", n_ex)
print("p0 at byte 0: min", min(first_p), "max", max(first_p),
      "count p0[0]==1.0:", sum(1 for p in first_p if p >= 0.999))
print("last byte marked as an end:", last_marked, "of", n_ex)
print("stage1 subset of stage0:", sub1, "of", n_ex)
print("p1>=0.5 vs stage1 mark:", dict(p1_agree))
print("chunk length hist (20 = 20+):", dict(sorted(len_hist.items())))
print("lhnet stage0 starts at byte 0:", lh_first0, "of", n_ex)
print("space stats:", dict(space_stats))

# DNA: is the first letter of each window a forced chunk start?
dna = d.parent / "dna-examples.json"
if dna.exists():
    for ex in json.loads(dna.read_text())["examples"]:
        kept, pb = ex["kept"], ex["pb"]
        n_kept = sum(kept)
        agree = sum(1 for k, p in zip(kept, pb) if (p > 0.5) == bool(k))
        print("dna", ex.get("title", ex.get("name", "?"))[:40], "len", len(kept),
              "kept[0]", kept[0], "pb[0]", pb[0], "kept", n_kept,
              "agree", agree, "kept[-1]", kept[-1])
