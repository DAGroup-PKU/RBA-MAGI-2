"""Interval-keyed block-stack cache engine for MAGI-2 step caching (variable Fn/Bn, active blocks, whole-step skip).

Each denoising step follows one ``StepPlan``:

* ``full``    : run every block. Save the residual of every planned skip interval ``[lo, hi)``
                (``h[hi] - h[lo]``, where ``h[k]`` is the input to block k) and the whole-stack residual.
* ``partial`` : run the blocks outside the skip gaps. Each gap ``[lo, hi)`` reuses only the residual stored
                for exactly that interval. ``active`` block indices are converted to gaps first.
* ``skip``    : run no blocks. Output = input + whole-stack residual (``h[L] - h[0]``), kept separately.

Invariants:
  1. Collect every gap ``[lo, hi)`` from all plans up front.
  2. Every full step writes the residual of each collected gap at its boundaries.
  3. A partial step reads only the residual whose interval matches its own gap exactly.
  4. A partial step never writes the residual of a gap it did not compute. (It may refresh a collected gap
     that lies entirely inside a contiguous run of blocks it did compute.)
  5. Whole-step skips use a separate whole-stack residual, refreshed after every full and partial step.

Residual prediction: zero-order hold, or first-order extrapolation in a caller-supplied step coordinate
(e.g. lambda / sigma). The first-order term needs two stored residuals for the same key; the extrapolation
ratio is capped. The engine is tensor-agnostic: anything that supports ``+``, ``-`` and scalar ``*``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

WHOLE = ("whole",)


@dataclass(frozen=True)
class StepPlan:
    kind: str  # "full" | "partial" | "skip"
    fn: int = 0
    bn: int = 0
    active: Optional[tuple] = None  # explicit executed block indices (partial only)

    def gaps(self, depth: int) -> list[tuple[int, int]]:
        if self.kind == "full":
            return []
        if self.kind == "skip":
            return [(0, depth)]
        if self.kind != "partial":
            raise ValueError(f"unknown step kind {self.kind!r}")
        if self.active is not None:
            act = sorted(set(int(i) for i in self.active))
            if any(i < 0 or i >= depth for i in act):
                raise ValueError("active block index out of range")
            out, lo = [], None
            for k in range(depth):
                if k not in act and lo is None:
                    lo = k
                if k in act and lo is not None:
                    out.append((lo, k))
                    lo = None
            if lo is not None:
                out.append((lo, depth))
            if not out:
                raise ValueError("partial step with every block active; use kind='full'")
            return out
        if self.fn < 0 or self.bn < 0 or self.fn + self.bn >= depth:
            raise ValueError("need 0 <= fn, bn and fn + bn < depth")
        return [(self.fn, depth - self.bn)]

    def n_blocks(self, depth: int) -> int:
        return depth - sum(hi - lo for lo, hi in self.gaps(depth))


def full(): return StepPlan("full")
def partial(fn: int, bn: int): return StepPlan("partial", fn, bn)
def active(*idx: int): return StepPlan("partial", active=tuple(idx))
def skip(): return StepPlan("skip")


@dataclass
class _Hist:
    items: list = field(default_factory=list)  # [(coord, residual)], at most 2, oldest first

    def push(self, coord: float, r: Any) -> None:
        self.items.append((coord, r))
        if len(self.items) > 2:
            self.items.pop(0)


class IntervalCacheEngine:
    def __init__(
        self,
        depth: int,
        plans: Sequence[StepPlan],
        *,
        coords: Optional[Sequence[float]] = None,
        order: int = 0,
        coef: float = 0.7,
        max_ratio: float = 1.5,
        store: Callable[[Any], Any] = lambda t: t,
        load: Callable[[Any, Any], Any] = lambda t, like: t,
        strict: bool = True,
    ) -> None:
        if order not in (0, 1):
            raise ValueError("order must be 0 or 1")
        self.depth = depth
        self.plans = list(plans)
        if not self.plans or self.plans[0].kind != "full":
            raise ValueError("the first step must be a full step")
        self.coords = list(coords) if coords is not None else list(range(len(self.plans)))
        self.order, self.coef, self.max_ratio = order, coef, max_ratio
        self.store, self.load, self.strict = store, load, strict
        # Rule 1: every gap any plan will ask for.
        self.intervals: set = set()
        for p in self.plans:
            for g in p.gaps(depth):
                if g != (0, depth) or p.kind == "partial":
                    self.intervals.add(g)
        self.hist: dict = {}
        self.step = 0
        self.block_calls: list[int] = []  # executed blocks per step
        self.reads: list[list] = []

    # ------------------------------------------------------------------ prediction
    def _predict(self, key, like) -> Any:
        h = self.hist.get(key)
        if h is None or not h.items:
            raise KeyError(key)
        t_now = self.coords[self.step]
        c1, r1 = h.items[-1]
        r1 = self.load(r1, like)
        if self.order == 0 or len(h.items) < 2 or self.coef == 0.0:
            return r1
        c0, r0 = h.items[0]
        r0 = self.load(r0, like)
        if c1 == c0:
            return r1
        ratio = (t_now - c1) / (c1 - c0)
        ratio = max(-self.max_ratio, min(self.max_ratio, ratio))
        return r1 + (r1 - r0) * (self.coef * ratio)

    def _save(self, key, r) -> None:
        self.hist.setdefault(key, _Hist()).push(self.coords[self.step], self.store(r))

    # ------------------------------------------------------------------ main entry
    def run(self, x: Any, blocks: Sequence[Callable[[Any], Any]]) -> Any:
        if len(blocks) != self.depth:
            raise ValueError("block count mismatch")
        if self.step >= len(self.plans):
            raise RuntimeError("more steps than plans")
        plan = self.plans[self.step]
        L = self.depth
        x_in = x
        calls = 0
        reads: list = []
        if plan.kind == "skip":
            y = x + self._predict(WHOLE, x)
            reads.append(WHOLE)
        else:
            gaps = plan.gaps(L)
            gap_at = {lo: hi for lo, hi in gaps}
            # Rule 2/4: boundaries we can observe are block inputs of contiguous computed runs.
            h_obs: dict[int, Any] = {}
            k = 0
            while k < L:
                if k in gap_at:
                    hi = gap_at[k]
                    key = (k, hi)
                    try:
                        x = x + self._predict(key, x)  # rule 3: exact interval only
                        reads.append(key)
                    except KeyError:
                        if self.strict:
                            raise RuntimeError(f"step {self.step}: no stored residual for interval {key}")
                        x0 = x
                        for j in range(k, hi):
                            x = blocks[j](x)
                            calls += 1
                        self._save(key, x - x0)
                    h_obs = {}  # a gap breaks exact observation
                    k = hi
                    continue
                h_obs[k] = x
                x = blocks[k](x)
                calls += 1
                k += 1
                h_obs[k] = x
                # refresh any collected interval that ends here and was fully computed in this run
                for lo, hi in self.intervals:
                    if hi == k and lo in h_obs:
                        if plan.kind == "full" or (lo, hi) not in gap_at.items():
                            self._save((lo, hi), h_obs[k] - h_obs[lo])
            y = x
            self._save(WHOLE, y - x_in)  # rule 5
        self.block_calls.append(calls)
        self.reads.append(reads)
        self.step += 1
        return y

    def done(self) -> bool:
        return self.step == len(self.plans)


def plan_blocks(plans: Sequence[StepPlan], depth: int) -> int:
    return sum(depth if p.kind == "full" else (0 if p.kind == "skip" else p.n_blocks(depth)) for p in plans)
