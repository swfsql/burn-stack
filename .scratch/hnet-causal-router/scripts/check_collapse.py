"""Throwaway check of the stage-1 collapse in Fig 9 (train-dynamics.json).

Run: python3 -I check_collapse.py <path of train-dynamics.json>
"""
import json
import sys

d = json.load(open(sys.argv[1]))
steps = d["steps"]
c0 = d["chunks"]["stage0"]
c1 = d["chunks"]["stage1"]
bb = d["train_bytes_billions"]
print("positions:", d["positions"])
print("n_bytes", d["n_bytes"], "n_chars", d["n_chars"], "recorded steps", len(steps))

one = [i for i, c in enumerate(c1) if c == 1]
print("indices with one stage-1 chunk:", len(one))
print("first collapsed step", steps[one[0]], "last collapsed step", steps[one[-1]])
print("contiguous:", one == list(range(one[0], one[-1] + 1)))
lo, hi = one[0], one[-1]
for i in range(max(0, lo - 3), min(len(steps), hi + 4)):
    tag = "COLLAPSED" if c1[i] == 1 else ""
    if lo + 2 < i < hi - 2:
        continue
    print("  step", steps[i], "bytes(B)", bb[i], "stage0", c0[i], "stage1", c1[i], tag)
print("stage-0 chunks in the collapsed range: min", min(c0[lo:hi + 1]),
      "max", max(c0[lo:hi + 1]))
print("stage-0 path in the collapsed range:",
      [(steps[i], c0[i]) for i in range(lo, hi + 1)])
i_min = min(range(len(c0)), key=lambda i: c0[i])
print("global stage-0 minimum:", steps[i_min], c0[i_min])
print("stage-1 counts before the collapse:", [(steps[i], c1[i]) for i in range(0, lo)])
after = [(steps[i], c1[i]) for i in range(hi + 1, min(len(steps), hi + 12))]
print("stage-1 counts after the collapse:", after)

# The recorded step nearest to a byte count (warm-up of "5B token-equivalents").
for target in (5.0, 22.5, 38.0):
    i = min(range(len(bb)), key=lambda k: abs(bb[k] - target))
    print("nearest recorded step to", target, "B bytes:", steps[i], bb[i], "stage1", c1[i])

# Where the spaces fall in the start encoding of the last step.
text = d["text"]
for stage in ("stage0", "stage1"):
    starts = d["final_starts"][stage]
    after_space = sum(1 for s in starts if s > 0 and text[s - 1] == " ")
    at_space = sum(1 for s in starts if text[s] == " ")
    print(stage, "final starts", len(starts), "start after a space", after_space,
          "start at a space", at_space, "starts include 0:", 0 in starts)
n_space = sum(1 for i, ch in enumerate(text[:-1]) if ch == " " and text[i + 1] != " ")
print("spaces followed by a non-space:", n_space)
