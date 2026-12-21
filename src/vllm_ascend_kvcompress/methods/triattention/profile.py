# SPDX-License-Identifier: Apache-2.0
"""压缩热路径的分阶段计时。默认关闭，不改变选择结果。"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from .config import TriAttentionConfig

logger = logging.getLogger("vllm.ascend_kvcompress.profile")


def _env_text(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def _env_bool(name: str) -> bool | None:
    raw = _env_text(name)
    if raw is None:
        return None
    return raw.lower() in {"1", "true", "yes", "on"}


def _env_int(name: str) -> int | None:
    raw = _env_text(name)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


class CompressProfiler:
    """记录一次压缩事务的阶段耗时，并按间隔打一行日志。"""

    def __init__(
        self,
        *,
        enabled: bool,
        sync: bool,
        detail: bool,
        log_every: int,
        sink_dir: str | None,
        device: Any = None,
    ) -> None:
        self.enabled = enabled
        self.sync = sync
        self.detail = detail
        self.log_every = max(1, log_every)
        self.sink_dir = sink_dir
        self.device = device
        self.events = 0
        self._running = False
        self._open: str | None = None
        self._t = 0.0
        self.elapsed: dict[str, float] = {}
        self.fields: dict[str, Any] = {}
        self.layer_ms: list[float] = []

    @classmethod
    def disabled(cls) -> CompressProfiler:
        return cls(enabled=False, sync=False, detail=False, log_every=1, sink_dir=None)

    @classmethod
    def from_config(
        cls, config: TriAttentionConfig, device: Any = None
    ) -> CompressProfiler:
        # 环境变量覆盖配置，方便不改 JSON 就打开或关掉诊断。
        enabled = config.profile
        env_enabled = _env_bool("KVCOMPRESS_PROFILE")
        if env_enabled is not None:
            enabled = env_enabled
        sync = config.profile_sync
        env_sync = _env_bool("KVCOMPRESS_PROFILE_SYNC")
        if env_sync is not None:
            sync = env_sync
        detail = config.profile_detail
        env_detail = _env_bool("KVCOMPRESS_PROFILE_DETAIL")
        if env_detail is not None:
            detail = env_detail
        log_every = config.profile_log_every
        env_every = _env_int("KVCOMPRESS_PROFILE_LOG_EVERY")
        if env_every is not None and env_every > 0:
            log_every = env_every
        sink = config.profile_sink_dir
        env_sink = _env_text("KVCOMPRESS_PROFILE_SINK_DIR")
        if env_sink is not None:
            sink = env_sink
        return cls(
            enabled=enabled,
            sync=sync and enabled,
            detail=detail and enabled,
            log_every=log_every,
            sink_dir=sink,
            device=device,
        )

    def begin(self, request: Any) -> None:
        if not self.enabled:
            return
        self._running = True
        self.elapsed = {}
        self.fields = {
            "request": getattr(request, "request_id", ""),
            "semantic": int(getattr(request, "semantic_num_tokens", 0)),
            "physical": int(getattr(request, "physical_num_tokens", 0)),
        }
        self.layer_ms = []
        self._open = None
        self._sync_device()
        self._t = time.perf_counter()

    def annotate(self, **fields: Any) -> None:
        if self.enabled:
            self.fields.update(fields)

    def lap(self, name: str | None) -> None:
        if not self.enabled or not self._running:
            return
        self._sync_device()
        now = time.perf_counter()
        if self._open is not None:
            self.elapsed[self._open] = self.elapsed.get(self._open, 0.0) + (
                now - self._t
            )
        self._open = name
        self._t = time.perf_counter()

    def finish(self) -> str | None:
        if not self.enabled or not self._running:
            return None
        self.lap(None)
        self._running = False
        self.events += 1
        line = self._format()
        if self.events % self.log_every == 0:
            logger.info("%s", line)
            self._append(line)
        return line

    def _format(self) -> str:
        def ms(name: str) -> float:
            return self.elapsed.get(name, 0.0) * 1000.0

        e2e = sum(self.elapsed.values()) * 1000.0
        parts = [
            "KVCOMPRESS_PROFILE",
            f"request={self.fields.get('request', '')}",
            f"semantic={self.fields.get('semantic', 0)}",
            f"physical={self.fields.get('physical', 0)}",
            f"budget={self.fields.get('budget', 0)}",
            f"scoring_layers={self.fields.get('scoring_layers', 0)}",
            f"moved_layers={self.fields.get('moved_layers', 0)}",
            f"queries_per_kv={self.fields.get('queries_per_kv', 0)}",
            f"platform={self.fields.get('platform', '')}",
            f"operator={self.fields.get('operator', '')}",
            f"score_kernel={self.fields.get('score_kernel', 'unknown')}",
            f"materialize={self.fields.get('materialize', 'unknown')}",
            f"phase_ms={ms('phase'):.3f}",
            f"score_ms={ms('score'):.3f}",
            f"reduce_ms={ms('reduce'):.3f}",
            f"allreduce_ms={ms('allreduce'):.3f}",
            f"select_ms={ms('select'):.3f}",
            f"materialize_ms={ms('materialize'):.3f}",
            f"e2e_ms={e2e:.3f}",
            f"k_read_mib={self.fields.get('k_read_mib', 0.0):.3f}",
            f"legacy_k_read_mib={self.fields.get('legacy_k_read_mib', 0.0):.3f}",
            f"move_mib={self.fields.get('move_mib', 0.0):.3f}",
            f"sync={int(self.sync)}",
        ]
        if self.detail and self.layer_ms:
            rendered = ",".join(f"{value:.3f}" for value in self.layer_ms)
            parts.append(f"score_layers_ms={rendered}")
        return " ".join(parts)

    def _sync_device(self) -> None:
        if not self.sync or self.device is None:
            return
        device_type = getattr(self.device, "type", None)
        if device_type == "npu":
            import torch

            torch.npu.synchronize(self.device)
        elif device_type == "cuda":
            import torch

            torch.cuda.synchronize(self.device)

    def _append(self, line: str) -> None:
        if not self.sink_dir:
            return
        try:
            sink = Path(self.sink_dir)
            sink.mkdir(parents=True, exist_ok=True)
            path = sink / f"kvcompress_profile_{os.getpid()}.log"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            logger.warning("failed to write KV compress profile sink")
