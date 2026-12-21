# SPDX-License-Identifier: Apache-2.0
"""以包含当前 token 的语义长度计算窗口，容量对齐只发生在分页层。"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from ...core.validation import require_bool, require_int


@dataclass(frozen=True)
class Window:
    prefix: int = 128
    minimum: int = 512
    ratio: Fraction = Fraction(1, 10)

    def __post_init__(self):
        if not (
            type(self.prefix) is int
            and type(self.minimum) is int
            and 0 <= self.prefix < self.minimum
        ):
            raise ValueError("require integer 0 <= prefix_tokens < min_window_tokens")
        if not 0 <= self.ratio <= 1:
            raise ValueError("window_ratio must be in [0, 1]")

    def budget(self, length: int) -> int:
        if length < 0:
            raise ValueError("negative context length")
        n, d = self.ratio.as_integer_ratio()
        return min(length, max(self.minimum, (length * n + d - 1) // d))

    def start(self, length: int) -> int:
        return min(length, length - self.budget(length) + self.prefix)

    def ranges(self, length: int) -> tuple[tuple[int, int], ...]:
        if length == 0:
            return ()
        start = self.start(length)
        if start <= self.prefix:
            return ((0, length),)
        if not self.prefix:
            return ((start, length),)
        return ((0, self.prefix), (start, length))


@dataclass(frozen=True)
class ProfileOptions:
    enabled: bool = False
    detail: bool = False
    sync: bool = False
    every: int = 1
    sink: str | None = None

    @classmethod
    def parse(cls, options: Mapping[str, Any]) -> ProfileOptions:
        def value(key):
            return os.getenv("KVCOMPRESS_" + key.upper(), "").strip()

        def flag(key):
            override = value(key).lower()
            if not override:
                return require_bool(options, key, False)
            if override not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
                raise ValueError(f"invalid AoH {key} override")
            return override in {"1", "true", "yes", "on"}

        every = int(
            value("profile_log_every") or require_int(options, "profile_log_every", 1)
        )
        if every < 1:
            raise ValueError("profile_log_every must be positive")
        sink = value("profile_sink_dir") or options.get("profile_sink_dir")
        if sink is not None and (not isinstance(sink, str) or not sink.strip()):
            raise ValueError("profile_sink_dir must be a non-empty string")
        return cls(
            flag("profile"), flag("profile_detail"), flag("profile_sync"), every, sink
        )


@dataclass(frozen=True)
class AoHConfig:
    table_dir: Path
    window: Window
    implementation: str = "auto"
    balance_tp: bool = False
    profiling: ProfileOptions = ProfileOptions()

    @classmethod
    def parse(cls, options: Mapping[str, Any]) -> AoHConfig:
        path = options.get("table_dir")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("AoH requires table_dir")
        ratio = options.get("window_ratio", 0.1)
        if type(ratio) not in (int, float):
            raise ValueError("window_ratio must be a number")
        implementation = options.get("implementation", "auto")
        if implementation not in ("auto", "triton", "reference"):
            raise ValueError("AoH implementation must be auto, triton or reference")
        balance = options.get("balance_tp", False)
        if type(balance) is not bool:
            raise ValueError("balance_tp must be boolean")
        return cls(
            Path(path).expanduser(),
            Window(
                options.get("prefix_tokens", 128),
                options.get("min_window_tokens", 512),
                Fraction(str(ratio)),
            ),
            implementation,
            balance,
            ProfileOptions.parse(options),
        )
