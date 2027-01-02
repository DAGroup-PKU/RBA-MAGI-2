"""CPU reference for the two-rank MAGI-2 measurements in this directory."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path


def ep_groups(heads):
    """Return half-open rank-local spans for input gathers and output scatters."""
    if heads <= 0 or heads % 4:
        raise ValueError("expected a positive multiple of four global heads")
    local = heads // 2
    half = local // 2
    gather = ((0, half), (half, local))
    if half % 2:
        return gather, gather
    middle = half + half // 2
    return gather, ((0, half), (half, middle), (middle, local))


def moe_chunk(rows, planned, scratch_bytes, budget, *, dual, fits, uncond_rows):
    """scratch_bytes(n) measures the entire workspace with a candidate of n rows."""
    candidate = min(rows, 16384)
    if dual and fits and not uncond_rows and planned < candidate and scratch_bytes(candidate) <= budget:
        return candidate
    return planned


@dataclass
class HostCache:
    """One controller per rank. Sample once per step. Memory counters are bytes."""

    target: int = 20
    stable: int = 0
    previous: tuple = ()

    def adjust(self, retained, available, reserve, pair_bytes, swap, *, limited, candidates, last):
        # swap = (current process swap, cumulative system swap-out), or () if unavailable.
        room = max(0, available - reserve) // pair_bytes
        pressure = self.previous and swap and (
            swap[0] > self.previous[0] or swap[1] - self.previous[1] >= 256 * 2**20
        )
        if limited or pressure or available < reserve:
            loss = (max(0, reserve - available) + pair_bytes - 1) // pair_bytes
            self.target = max(0, retained - max(4, loss))
            self.stable = 0
        elif self.previous and swap and not swap[0] and room >= 2 and retained == self.target:
            self.stable += 1
            if self.stable == 2:
                self.target += 1
                self.stable = 0
        else:
            self.stable = 0
        self.previous = swap
        self.target = min(28, self.target, retained + room)
        limit = min(candidates, self.target)
        return min(retained, limit) if last else limit


def check_exchange(rows, heads, gather, scatter):
    """Use distinct (row, global head) markers in place of BF16 head vectors."""
    owners = (range(rows // 2), range(rows // 2, rows))
    local = heads // 2
    restored = [[None] * heads for _ in range(rows)]
    for rank in range(2):
        start = rank * local
        routed = [None] * local
        for lo, hi in gather:
            for h in range(lo, hi):
                assert routed[h] is None
                routed[h] = [(r, start + h) for block in owners for r in block]
        for lo, hi in scatter:
            for block in owners:
                for r in block:
                    for h in range(lo, hi):
                        assert restored[r][start + h] is None
                        restored[r][start + h] = routed[h][r]
    assert all(value == (r, h) for r, row in enumerate(restored) for h, value in enumerate(row))


def check_schedule():
    for heads, widths in ((4, [1, 1]), (12, [3, 3]), (16, [4, 2, 2])):
        gather, scatter = ep_groups(heads)
        assert [hi - lo for lo, hi in gather] == [heads // 4] * 2
        assert [hi - lo for lo, hi in scatter] == widths
        for rows in (2, 3, 127, 1024, 1025):
            check_exchange(rows, heads, gather, scatter)

    def pick(budget, dual=True, fits=True, uncond=0):
        # Synthetic workspace cost for checking the boundary only.
        return moe_chunk(62042, 8192, lambda n: n * 2, budget,
                         dual=dual, fits=fits, uncond_rows=uncond)

    assert pick(32768) == 16384 and pick(32767) == 8192
    assert pick(32768, dual=False) == pick(32768, fits=False) == pick(32768, uncond=1) == 8192
    cache = HostCache()
    opts = dict(limited=False, candidates=28, last=False)
    assert [cache.adjust(20, 104, 100, 2, (0, 0), **opts) for _ in range(3)] == [20, 20, 21]
    assert cache.adjust(21, 104, 100, 2, (0, 256 * 2**20), **opts) == 17
    assert cache.adjust(17, 89, 100, 2, (), **opts) == 11
    assert cache.adjust(3, 0, 100, 2, (), **opts) == 0
    assert HostCache().adjust(6, 180, 100, 2, (), limited=False, candidates=28, last=True) == 6


def report():
    groups = {}
    with Path(__file__).with_name("sample.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            runs = groups.setdefault(row["study"], {}).setdefault(row["variant"], {})
            key = row["scene"], int(row["steps"])
            ms = float(row["sample_ms"])
            if key in runs or key[1] <= 0 or not math.isfinite(ms) or ms <= 0:
                raise ValueError(row)
            runs[key] = ms
    for study, variants in groups.items():
        base = variants.pop("base")
        for name, runs in variants.items():
            if runs.keys() != base.keys():
                raise ValueError(f"unpaired runs in {study}/{name}")
            before, after = sum(base.values()) / 1000, sum(runs.values()) / 1000
            print(f"{study:9} {name:16} {before:8.3f} -> {after:8.3f} s   {1 - after / before:+.3%}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the reference checks.")
    check_schedule()
    report()
