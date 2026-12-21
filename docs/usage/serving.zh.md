# 启动服务并验证

[English](serving.md) | 简体中文 | [使用指南](README.zh.md)

完成[配置](configuration.zh.md)与[产物准备](calibration.zh.md)后，暴露两张空闲 NPU。以下示例沿用之前的 `MODEL` 和 `CONFIG`，每次只启动一个服务。

## 启动服务

**通过 Manager 启动 TriAttention。** 首次集成检查先关闭前缀缓存与异步调度。

```bash
export VLLM_PLUGINS=ascend,ascend_kvcompress
vllm-hust-ext run -- vllm serve "$MODEL" --served-model-name kv-demo \
  --tensor-parallel-size 2 --dtype bfloat16 --block-size 128 \
  --no-enable-prefix-caching --no-async-scheduling
```

**通过源码启动器启动 AoH。** 选择本地 AoH 配置。快速路径支持 `FULL_AND_PIECEWISE`、`FULL_DECODE_ONLY`、`PIECEWISE` 和 `NONE`。整图重放要求单 token 解码。使用 `reference` 时将图配置替换为 `--enforce-eager`。

```bash
VLLM_ASCEND_KVCOMPRESS_CONFIG="$CONFIG" \
  scripts/set_env.sh run b1 -- vllm serve "$MODEL" --served-model-name kv-demo \
  --tensor-parallel-size 2 --dtype bfloat16 --block-size 128 \
  --max-model-len 32768 --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
```

两种方法都可以直接启用。导出[直接启用设置](configuration.zh.md)后，执行对应命令中从 `vllm serve` 开始的部分，省去外层启动器。

## 检查可用性与执行路径

等待模型加载完毕后，在另一个终端执行。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kv-demo","prompt":"Explain a cache hit.","max_tokens":128}'
```

短响应只能验证 HTTP 服务。随后发送长请求，按实际 tokenizer 计数，并在 `max_model_len` 内留出生成空间。

- **TriAttention。** 使用 Qwen3.5 示例时，可尝试 6,000-token 提示词和 `max_tokens=2048`。核对同一请求 ID 的 `KV compression scheduler commit` 和 `KV compression worker commit acknowledged`，确认提交后仍有输出。仅有绑定日志只能说明初始化完成。参见[触发条件与页对齐](configuration.zh.md)。
- **AoH。** 启动前按下节开启采样。使用含局部头的表，提示词长度超过最小窗口，例如示例配置下的 2,048 token。检查真实前向步骤的 `AOH_PROFILE`，在有窗口头的 rank 上对比 `logical_kv_bytes` 与 `dense_kv_bytes`。全局头对照或短提示词可能使两者相等。AoH 在注意力计算中写入缓存，不会生成压缩提交日志。

记录模型 revision、配置、设备布局及请求长度。异常情况见[故障排查](troubleshooting.zh.md)，性能结论需进行[配对评测](../benchmark/README.zh.md)。

## AoH 性能采集

默认关闭。在启动服务前设置以下变量，采集首个真实调度步，此后每 16 步采集一次。

```bash
export KVCOMPRESS_PROFILE=1
export KVCOMPRESS_PROFILE_DETAIL=1
export KVCOMPRESS_PROFILE_LOG_EVERY=16
export KVCOMPRESS_PROFILE_SINK_DIR="$PWD/dev/aoh-profile"
```

环境变量覆盖 `method_config` 的 `profile`、`profile_detail`、`profile_log_every`、
`profile_sink_dir` 和 `profile_sync`。默认每步采样，不展开逐层信息。每个 worker
写 `AOH_PROFILE` 日志，设置目录后另写 `aoh_rank<rank>_<pid>.jsonl`。默认在后台
等待当前流末尾的计时事件并导出，最多保留 8 个在途样本，超限计入
`totals.dropped`。短时调试可用 `KVCOMPRESS_PROFILE_SYNC=1` 在采样步结束时
等待并写出，会干扰时延。采集不包含请求 ID 或文本。

- `host_ms` 记录主机调用耗时，`npu_ms` 记录两个 NPU 事件之间的流时间。
  `metadata` 仅覆盖插件准备工作。`model_forward` 包含整次模型前向及其内部阶段，
  不能与子项相加。分段图和 eager 可见 `pack`（收集 KV）、
  `fia`（因果）、`fia_window`（窗口）、`prefill`（直接读页）、`append`、
  `decode_with_append` 和 `merge` 中实际执行的项。
  `mixed_decode_rows` 记录混合批次中单独处理的 Decode 行数。参考实现记录 `reference`。
- `mode` 和 `decode_replay_fraction` 分别记录宿主模式和累计单 token 批次的
  整图重放比例。整图跳过 Python 层回调，只有外层和元数据计时。
  如需图内算子或 HCCL 等待时间，结合宿主 `--profiler-config.profiler=torch`
  和 `--profiler-config.torch_profiler_dir` 采集的时间线查看。
- `logical_kv_bytes` 与 `dense_kv_bytes` 按每条查询的可见 KV 和稠密 KV 计算，
  同组 Q 只计一次。`kv_write_bytes` 只计持久化的新 KV。
  `unused_kv_bytes` 是本批全注意力页容量与有效 KV 的差，含页对齐和跨卡预留。
  `idle_split_fraction` 包含填充行及空分段，`partial_io_bytes` 估算归并前后的
  FP32 中间量读写。以上均为逻辑量，实际 HBM 流量需通过硬件计数器确认。
- `tp_kv_pairs` 按卡给出可见 KV 对数。`tp_layer_imbalance` 等于
  1 减去各层平均工作量之和与各层最大工作量之和的比值。即使两卡总量相同，
  单层仍可能失衡。开启 detail 后可在 `layers` 按原始层号查看。

TriAttention 也接受相同的采集开关，按压缩事件采样，`profile_sync` 默认为 `true`，日志标记为 `KVCOMPRESS_PROFILE`。正式计时前清除两种方法的采集覆盖设置。
