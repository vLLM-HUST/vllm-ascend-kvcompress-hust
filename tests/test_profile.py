# SPDX-License-Identifier: Apache-2.0

import logging
from types import SimpleNamespace

import torch

from vllm_ascend_kvcompress.methods.triattention.cache import materialize_kv_disjoint
from vllm_ascend_kvcompress.methods.triattention.config import TriAttentionConfig
from vllm_ascend_kvcompress.methods.triattention.method import packed_score_view
from vllm_ascend_kvcompress.methods.triattention.profile import CompressProfiler


def test_packed_score_view_is_contiguous_prefix() -> None:
    workspace = torch.arange(24, dtype=torch.float32).view(2, 3, 4)
    packed = packed_score_view(workspace, 2)
    assert packed.shape == (2, 3, 2)
    assert packed.is_contiguous()
    packed.fill_(7)
    assert torch.equal(workspace.reshape(-1)[:12], torch.full((12,), 7))


def test_profile_is_off_unless_requested(tmp_path) -> None:
    config = TriAttentionConfig.from_method_config(
        {
            "stats_path": "/tmp/stats.pt",
            "profile": True,
            "profile_sync": False,
            "profile_detail": True,
            "profile_log_every": 2,
            "profile_sink_dir": str(tmp_path),
        }
    )
    assert config.profile
    assert config.profile_log_every == 2
    disabled = CompressProfiler.disabled()
    disabled.begin(
        SimpleNamespace(request_id="r", semantic_num_tokens=1, physical_num_tokens=1)
    )
    assert disabled.finish() is None

    profiler = CompressProfiler.from_config(config, torch.device("cpu"))
    profiler.log_every = 1
    request = SimpleNamespace(
        request_id="req", semantic_num_tokens=300, physical_num_tokens=256
    )
    profiler.begin(request)
    profiler.lap("phase")
    profiler.lap("score")
    profiler.annotate(
        score_kernel="torch", budget=128, scoring_layers=2, queries_per_kv=4
    )
    line = profiler.finish()
    assert line is not None
    assert "request=req" in line
    assert "score_kernel=torch" in line
    assert "physical=256" in line
    assert "phase_ms=" in line
    assert list(tmp_path.glob("kvcompress_profile_*.log"))


def test_profile_env_overrides_config(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("KVCOMPRESS_PROFILE", "1")
    monkeypatch.setenv("KVCOMPRESS_PROFILE_SYNC", "0")
    monkeypatch.setenv("KVCOMPRESS_PROFILE_DETAIL", "0")
    monkeypatch.setenv("KVCOMPRESS_PROFILE_LOG_EVERY", "1")
    monkeypatch.setenv("KVCOMPRESS_PROFILE_SINK_DIR", str(tmp_path))
    config = TriAttentionConfig.from_method_config(
        {"stats_path": "/tmp/stats.pt", "profile": False, "profile_sync": True}
    )
    profiler = CompressProfiler.from_config(config, torch.device("cpu"))
    assert profiler.enabled
    assert not profiler.sync
    assert profiler.sink_dir == str(tmp_path)


def test_disjoint_copy_falls_back_on_cpu() -> None:
    cache = torch.arange(16, dtype=torch.float32).view(2, 4, 1, 2)
    values = cache + 3
    original = cache.clone()
    assert (
        materialize_kv_disjoint(
            cache,
            values,
            torch.tensor([0, 1]),
            torch.tensor([4, 5]),
        )
        is False
    )
    assert torch.equal(cache, original)


def test_profile_reaches_host_logger_without_root_info(monkeypatch, caplog) -> None:
    # vLLM configures its own logger while the root logger can remain WARNING.
    host_logger = logging.getLogger("vllm")
    monkeypatch.setattr(host_logger, "handlers", [caplog.handler])
    caplog.set_level(logging.WARNING)
    caplog.set_level(logging.INFO, logger="vllm")
    monkeypatch.setattr(host_logger, "propagate", False)
    profiler = CompressProfiler(
        enabled=True, sync=False, detail=False, log_every=1, sink_dir=None
    )
    profiler.begin(
        SimpleNamespace(
            request_id="console", semantic_num_tokens=300, physical_num_tokens=256
        )
    )
    profiler.lap("score")
    profiler.finish()
    assert (
        sum("KVCOMPRESS_PROFILE request=console" in r.message for r in caplog.records)
        == 1
    )
