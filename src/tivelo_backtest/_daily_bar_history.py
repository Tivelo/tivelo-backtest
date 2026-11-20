"""Incremental revision selection for a verified portable daily snapshot."""

from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np
import polars as pl
from pydantic import ValidationError
from tivelo_contracts.data import Bar
from tivelo_contracts.errors import ErrorCode, TiveloError

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class DailyBarHistory:
    def __init__(self, facts: pl.DataFrame, check_files: Callable[[], None]):
        self._check_files = check_files
        self._facts = facts.sort("bar_start", "instrument_id")
        positions = self._facts.select(
            pl.struct("bar_start", "instrument_id").rle_id().alias("identity"),
            pl.max_horizontal("available_at", "bar_start").cast(pl.Int64).alias("visible_at"),
        )
        self._keys = positions["identity"].to_numpy()
        visible_at = positions["visible_at"].to_numpy()
        self._events = np.argsort(visible_at, kind="stable")
        self._visible_at = visible_at[self._events]
        self._available_at = self._facts["available_at"].cast(pl.Int64).to_numpy()
        self._ends = self._facts["bar_end"].cast(pl.Int64).to_numpy()
        self._final = self._facts["is_final"].to_numpy()
        count = int(self._keys[-1]) + 1 if len(self._keys) else 0
        self._latest = np.full(count, -1, dtype=np.intp)
        self._ambiguous: set[int] = set()
        self._models: dict[int, Bar] = {}
        self._position = 0
        self._cutoff = None

    def at(self, as_of: datetime) -> tuple[Bar, ...]:
        self._check_files()
        elapsed = as_of - _EPOCH
        cutoff = (elapsed.days * 86_400 + elapsed.seconds) * 1_000_000 + elapsed.microseconds
        if self._cutoff is not None and cutoff < self._cutoff:
            raise ValueError("Daily history decisions must advance in time")
        self._cutoff = cutoff
        stop = int(np.searchsorted(self._visible_at, cutoff, side="right"))
        for position in self._events[self._position:stop]:
            row = int(position)
            key = int(self._keys[row])
            old = int(self._latest[key])
            if old == -1 or self._available_at[row] > self._available_at[old]:
                self._latest[key] = row
                self._ambiguous.discard(key)
                self._models.pop(old, None)
            elif self._available_at[row] == self._available_at[old]:
                self._ambiguous.add(key)
        self._position = stop

        # A conflicting revision can hide an unfinished bar, so reject before
        # filtering for complete decision-time observations.
        if self._ambiguous:
            raise TiveloError(ErrorCode.DATA_CONFLICT, "Snapshot contains conflicting visible revisions")
        selected = self._latest[self._latest >= 0]
        rows = selected[self._final[selected] & (self._ends[selected] <= cutoff)].tolist()
        missing = [row for row in rows if row not in self._models]
        if missing:
            try:
                for row, fact in zip(missing, self._facts[missing].iter_rows(named=True), strict=True):
                    self._models[row] = Bar.model_validate(fact)
            except ValidationError as exc:
                raise TiveloError(ErrorCode.SNAPSHOT_CORRUPT, "Invalid daily bar in snapshot") from exc
        return tuple(self._models[row] for row in rows)
