# 浦江指定五数据集

[English](pujiang-standard.md) | 简体中文 | [评测](README.zh.md)

依据 [协议](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/website-publication/data/dataset-standard-v1/standard.json) 和 [运行指南](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/website-publication/data/dataset-run-guide-v1.json) 执行。

B0 与 B1 共用 `requirements/ascend-host.json` 里的宿主、同一份 Qwen3.5-35B-A3B BF16 权重、两张 Ascend 910B2 和 TP=2。只有 B1 读取插件配置。[课题四方案 V2](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/docs/topic4-submission-v2-20261119.md) 里的 vLLM 0.18.0 基线是另一份送测身份，和这次关/开对照分开归档。

## 范围

协议目录只含任务身份和校验值。题目、答案和原始对话按来源授权自行恢复。先在该目录执行 [`verify.py`](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/website-publication/data/dataset-standard-v1/verify.py)，再执行：

```bash
scripts/run_benchmark.sh verify --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1
scripts/run_benchmark.sh plan --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --scope full --output /path/to/plan.json
```

`--scope quick` 只写出 MMLU200。`--scope full` 写出五项。全量不是五个上游数据集的原始全集。

| 数据集 | 固定任务 | 每臂请求 | 输出上限 | 并发 | 温度 / seed |
| --- | ---: | ---: | ---: | ---: | --- |
| MMLU-Pro | 200 / 12032 | 200 | 8192 | 200，同时到达 | 0 / 0 |
| HLE-Verified | 200 / 1811 | 200 | solver 16384，judge 8192 | 16 | 0 / 17 |
| FrontierScience | 160 / 160 | 160 | solver 16384，judge 8192 | 16 | 0 / 17 |
| SWE 公开轨迹 | 32 任务 | 64 | 2048 | 8 | 0 / 17 |
| Terminal 公开轨迹 | 32 任务 | 48 | 2048 | 8 | 0 / 17 |

HLE 四层是 Gold 文本 64、Gold 图像 10、Revision 文本 113、Revision 图像 13。Frontier 是 Olympiad 100 加 Research 60。轨迹每题保留首尾合格请求，缺一条不复制。

MMLU 源数据集是 [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be)，修订 `b189ec765aa7ed75c8acfea42df31fdae71f97be`。第一条题号是 `mmlu-pro-02804`。请求 seed 0 不是抽样 seed。脚本不设置 `enable_thinking`，提示词 UTF-8 SHA256 必须等于 `prompt_sha256`。评分提取 `answer is`、`Answer:`，再退到最后一个词边界独立的 A–J。提不出、越界、失败和未返回都算错，分母仍是 200。截断另列，仍走同一提取规则。

## 环境与两臂

宿主安装见[环境指南](../development/environment-installation.zh.md)。把 `examples/qwen3.5-35b-a3b-triattention.json` 的 `stats_path` 改成可写绝对路径。当前示例在完整 prefill 后，物理 KV 长度达到 `kv_budget + recompute_window`（4608+1024）且请求 `max_tokens` 不小于 2048 时才可能压缩；普通 decode 增长越过门槛也可首次触发。五项正式输出上限都满足这道输出门槛。压缩是否发生，看 B1 日志里的 scheduler 提交和 worker 确认。

```bash
scripts/set_env.sh install b1
scripts/set_env.sh check b1
scripts/set_env.sh check b0
scripts/run_benchmark.sh check-pair \
  --config examples/benchmark/pair.json --scope full
```

`examples/benchmark/pair.json` 里的模型路径是占位符。换成真实权重和两张空闲物理卡后再启动。两侧 `server_args` 相同：TP=2、BF16、`--max-num-seqs 200`、`--max-model-len 32768`、`--no-enable-prefix-caching`。32768 盖住轨迹输入上限 16384 加输出 2048。HLE 或 Frontier 的长题加 16384 输出若放不下，请求记失败。长上下文专项要求至少 49408，不在这个配对里。

B0：

```bash
scripts/set_env.sh run b0 -- python scripts/env/benchmark_host.py \
  -m vllm.entrypoints.cli.main serve /path/to/Qwen3.5-35B-A3B \
  --served-model-name qwen35-eval --port 18180 \
  --tensor-parallel-size 2 --dtype bfloat16 --block-size 128 \
  --max-model-len 32768 --max-num-seqs 200 \
  --no-enable-prefix-caching --gpu-memory-utilization 0.85
```

B1 在同一命令前加上配置。`set_env.sh run b1` 打开插件，B0 关闭插件。

```bash
VLLM_ASCEND_KVCOMPRESS_CONFIG=/absolute/path/qwen3.5-35b-a3b-triattention.json \
  scripts/set_env.sh run b1 -- python scripts/env/benchmark_host.py \
  -m vllm.entrypoints.cli.main serve /path/to/Qwen3.5-35B-A3B \
  --served-model-name qwen35-eval --port 18180 \
  --tensor-parallel-size 2 --dtype bfloat16 --block-size 128 \
  --max-model-len 32768 --max-num-seqs 200 \
  --no-enable-prefix-caching --gpu-memory-utilization 0.85
```

一侧跑完再拉起另一侧。

## 输入

每个数据集一份 JSONL，行顺序与计划里的 `case_id` 一致。

MMLU 每行带 `prompt` 和 `answer`。脚本把它作为一条用户消息发送。

HLE 与 Frontier 的 solver 行带 `messages` 和 `task_sha256`。图像放在消息里。`thinking` 关闭，重试 0。Judge 使用另一份 JSONL，行里是评分器给出的 `messages`，输出上限 8192。Judge 进程关闭插件。Judge 正文里的布尔字段 `correct` 才计入正确或错误；没有这个字段，或正文不是 JSON，记为未决。Judge 流量不进入 solver 吞吐。

轨迹行带 `body`。`body` 的规范 JSON SHA256 必须等于 `source_body_sha256`。规范形式使用 `sort_keys`、`ensure_ascii=false`、分隔符 `(',', ':')`。脚本发送其中的 `messages` 和 `tools`，并设置 `tool_choice=none`、新的 `cache_salt`、`enable_thinking=false`。脚本不执行工具。轨迹协议冻结的是 tokenizer 文件哈希，不是 Transformers 包版本。宿主锁文件里的 Transformers 5.18.0 与协议记录的 5.14.1 不同；文件哈希一致仍不能代替两臂 `/tokenize` 的 token ID 哈希。文件或两臂 token ID 不一致就停，另立 profile。协议附件本身没有逐请求 token ID 哈希。

## 准备

`verify` 同时接受 `--run-guide`。运行指南 SHA256 必须是 `1f8305a89b44fd82fe5cf44be6a930fd33ef537cb8630dc1646f9a7fec68781e`。指南里的耗时属于参考 Engine r6，写入报告时标成历史参照，不能当作本次插件成绩。

MMLU 准备需要当前解释器里的 `pyarrow`。不要为了这个依赖去改锁定宿主。可以用 `KVCOMPRESS_BENCH_PYTHON` 指向已有 pyarrow 的解释器。HLE 与 Frontier 从已核对的源文件按冻结 `case_id` 绑定，不重新抽样。SWE 与 Terminal 按协议里的 URL 把公开轨迹落到 `{pujiang-root}/public-agent-traces/`，先核对文件大小和 SHA256，再核对请求体哈希。下载失败或缓存被改过时，清单记 `missing_source`，不补造、不缩短请求。

```bash
scripts/run_benchmark.sh verify \
  --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --run-guide llm-workloads-and-benchmarks/website-publication/data/dataset-run-guide-v1.json
scripts/run_benchmark.sh prepare-inputs \
  --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --scope full --pujiang-root ../.benchmarks/pujiang \
  --output ../.benchmarks/pujiang/five-datasets-20261113-v1/inputs
scripts/run_benchmark.sh freeze \
  --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --run-guide llm-workloads-and-benchmarks/website-publication/data/dataset-run-guide-v1.json \
  --scope full \
  --example-pair examples/benchmark/pair.json \
  --model-path /path/to/Qwen3.5-35B-A3B \
  --stats-path /path/to/qwen3.5-35b-a3b-stats-v3.pt \
  --preparation ../.benchmarks/pujiang/five-datasets-20261113-v1/inputs/manifest.json \
  --output ../.benchmarks/pujiang/five-datasets-20261113-v1/readiness.json
```

`examples/benchmark/pair.json` 仍是占位模板。`freeze` 把模型路径和校准文件写到结果目录旁的本地 pair，不改仓库里的示例。本地 pair 列出计划中的设备号，不表示这些设备当前可用。

B0 与 B1 的启动参数相同。差别只在 `set_env.sh run` 写入的环境：B0 是 `VLLM_ASCEND_KVCOMPRESS_ENABLED=0`、`VLLM_PLUGINS=ascend`；B1 再加插件入口和 `VLLM_ASCEND_KVCOMPRESS_CONFIG`。配置文件存在、安装成功或 HTTP 200 都不算压缩已经发生。日志里要同时有 `KV compression scheduler commit` 和 `KV compression worker commit acknowledged`。只有 scheduler/cache bound 时记为已加载、未触发。

`tokenize` 只请求 `/tokenize` 并比对两臂 token ID 哈希，不生成。连续 4K/16K C8（60 秒预热、300 秒正式、并发 8）和课题四的 4.1–4.4 需单独执行；未执行的专项在报告中标记为未执行或未测量。快速检查不能代替五项。

## 运行与汇总

```bash
scripts/run_benchmark.sh run --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --scope quick --dataset mmlu --arm b0 \
  --base-url http://127.0.0.1:18180 --served-model qwen35-eval \
  --inputs /path/to/mmlu.jsonl --output /path/to/mmlu-b0

scripts/run_benchmark.sh run --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --scope full --dataset hle --arm b1 \
  --base-url http://127.0.0.1:18180 --served-model qwen35-eval \
  --inputs /path/to/hle.jsonl --output /path/to/hle-b1

scripts/run_benchmark.sh prepare-judge \
  --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --dataset hle --solver-output /path/to/hle-b1 \
  --judge-material /path/to/inputs/hle-judge-material.jsonl \
  --output /path/to/hle-b1-judge-ready

scripts/run_benchmark.sh judge --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --scope full --dataset hle --arm b1 \
  --base-url http://127.0.0.1:18181 --served-model qwen35-eval \
  --inputs /path/to/hle-b1-judge-ready/inputs.jsonl --output /path/to/hle-b1-judge

scripts/run_benchmark.sh report \
  --baseline /path/to/mmlu-b0 --candidate /path/to/mmlu-b1 \
  --output /path/to/mmlu-comparison.json
```

全量对 `mmlu`、`hle`、`frontier`、`swe`、`terminal` 各跑一遍两臂。HLE 与 Frontier 先完成两臂 solver，再在关闭插件的服务上跑 Judge。轨迹的 `quality_status` 是 `not_measured`。

每个输出目录有 `plan.json`、`requests.jsonl` 和 `summary.json`。吞吐是成功输出 token 数除以整批 solver 墙钟，从第一次提交到最后一次完成。TTFT 是提交到首个内容 token。TPOT 只定义输出多于 1 token 的请求。客户端记录不能证明压缩已经执行。

有效算力专项采用 MMLU200、每题最多 256 token、每臂 3 轮。该输出上限低于压缩门槛，与本规程的 8192-token 质量结果分开保存。四项目标、C8 和 32K 窗口按[方案 V2](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/docs/topic4-submission-v2-20261119.md)另测。快速结果的标题写明只含 MMLU200。

Judge 输入可只包含有有效 solver 回答的题目，仍须保持冻结题序；重复、未知或乱序题目会被拒绝。跳过的题目保留在完整计划分母内，记录为未完成及未决。两臂 `/tokenize` 必须均成功；空记录、失败记录或已知 token 数不符不能判为一致。

`prepare-judge` 读取 solver 输出和 `prepare-inputs` 生成的原答案材料，写出 `inputs.jsonl`、跳过项及来源哈希，不调用模型。Frontier 使用 `--dataset frontier` 和对应的 `frontier-judge-material.jsonl`。`judge` 校验输入的评分器身份后发起裁判请求。

| 数据集 | 评分规则 |
| --- | --- |
| HLE | 固定提示词和 `ExtractedAnswer` schema；包含答案提取、理由、`correct=yes/no`、0–100 整数置信度及 `strict=true`，按 `strict_json` 校验并要求正常停止。 |
| Frontier Olympiad | 固定 Olympiad 模板，提取首个完整的 `VERDICT: CORRECT/INCORRECT`。 |
| Frontier Research | 固定 Research 模板，按 rubric 给 0–10 分；提取首个完整数值 `VERDICT`，至少 7 分成功。 |

评分定义及来源哈希集中在 [`graders.py`](../../scripts/benchmark/pujiang_standard/graders.py)，绑定参考提交 `ceeff236d26e1922bc09448322defb7dcbf12b2d`。该模块保留提示词来源与 CC BY 4.0 归属。HLE 的裁判服务须支持所需的结构化输出；Frontier 使用 `mmlu_extract_first` 解析策略。

同一评分器身份的已有 judge 输出可以仅在 CPU 上重解析：

```bash
scripts/run_benchmark.sh rescore \
  --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --dataset hle --judge-output /path/to/hle-b1-judge \
  --output /path/to/hle-b1-rescored
```

`rescore` 只解析评分器身份匹配的裁判输出，不调用模型。身份缺失或不匹配时返回 `rejudge_required`，需要重新执行 `judge`。未产生有效质量结果时 `quality` 为 `null`。准备、裁判执行和离线评分分别记录状态；结果写入独立目录，并保留输入来源哈希。

`tokenize` 对 HLE、Frontier 和两项轨迹使用与生成相同的 `enable_thinking=false`，避免核验时的模板尾部与实际请求不同。

MMLU 的提取器逐字沿用冻结原件 `mmlu_pro_pyramidkv.py` 中的 `extract_answer`（文件 SHA256 `c2237c69f848e2358abe71c68f54143b5c090a81bd4f7915088b19b8ae157801`）：支持 `answer is (B)`；依次使用原始 answer-is、Answer: 与最终独立单词 A–J 规则，匹配顺序和大小写语义不变。“独立”指词边界，不要求独占一行。确定性重评分保留输入响应和评分记录，不重新生成或改题。

两臂使用宿主默认图执行、编译与异步调度。`--gpu-memory-utilization 0.85` 为图捕获预留显存；在新硬件上需复核容量并同时冻结两臂参数。编译启动器使用两臂相同的局部 AOT 缓存兼容桥接。容器中的 `ASCEND_RT_VISIBLE_DEVICES` 使用实际运行时编号；本地 pair 可另写 `physical_devices: [6, 7]` 记录对应设备节点，必须核实映射，不能直接假定物理编号等于运行时编号。
