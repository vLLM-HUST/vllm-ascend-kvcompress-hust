# TriAttention 昇腾适配

[English](ascend-adaptation-vs-triattention-vllm.md) | 简体中文 | [文档导航](../README.zh.md)

[论文](https://arxiv.org/abs/2604.04921)和[参考实现](https://github.com/WeianMao/triattention/tree/a4bc3c8f709db60f016ef42c3feb290fd0c00c1b)提供评分思路。插件针对昇腾分页 KV 实现评分、选择和缓存事务。以下流程适用于默认的 [TriAttention 后端](methods.zh.md)。

## 评分与选择

1. 用[校准统计](../development/calibration-artifacts.zh.md)估计缓存 Key 对未来 Query 的重要程度。融合均值评分路径可以直接读取分页 Key。算子选择取决于设备和依赖，比较内核时应检查实际执行路径。
2. 按步长抽取全注意力层。归一化各头分数后取头间最大值。张量并行（TP）时，对采样层合并执行一次逐元素 MAX all-reduce，再对层求均值或最大值。
3. 两种策略都保护配置的前缀和最近窗口。`global` 在其余位置全局择优。`v3` 把中间区域分段，按长度分配驱逐数。每段取相邻累计整数配额的差，避免独立舍入改变总预算。
4. [位置选择](../../src/vllm_ascend_kvcompress/methods/triattention/selection.py)按原顺序返回恰好 `kv_budget` 个位置。对**全部**绑定层复制对应 K/V，包括未参与评分的层。保留的 Key 沿用原有 RoPE 旋转。

## 事务边界

1. **预留。** 调度后检查[触发条件](../usage/configuration.zh.md)，跳过已有待确认事务的请求和未完成的预填充。预留与源块不重叠的私有目标块，空间不足则跳过本次机会。异步调度暂时冻结该请求的后续步骤。
2. **写入。** 前向和采样后，worker 用本地长度与块表核对计划，写入所选 KV 并记录待确认状态。源块仍然可读。
3. **提交。** 宿主接受输出后计划才可提交。同步模式在下次调度前提交。异步模式在输出确认后提交，等已排队批次结束再释放源块。
4. **生效。** 请求再次调度时，worker 切换本地块表并确认提交。若语义长度 `S` 对应压缩后的物理长度 `P`，下一个语义位置 `S` 写入槽位 `P`。后续解码沿用偏移 `S − P`，直至下一次提交。结束或抢占时清理相关请求状态。

## 前缀缓存与投机解码

自动前缀缓存（APC）开启且提示词长度与请求输出上限都达到门槛时，最多可复用 `max(0, min(prompt_tokens - 1, prompt_tokens - recompute_window))` 个 token。剩余后缀执行预填充。共享源块保留原哈希，压缩后的目标块保持私有。

普通解码可以多次达到阈值。[实验性 MTP2 检查](../../src/vllm_ascend_kvcompress/host/contracts.py)要求 `VLLM_ASCEND_KVCOMPRESS_EXPERIMENTAL_MTP2=1`、[Qwen3.5 混合模型](qwen3.5-35b-a3b-adaptation.zh.md)、`mamba_cache_mode=align`、`method=mtp`，固定两个草稿 token，不能随批大小变化。只允许在未调度草稿的最后一个预填充步骤首次压缩。匹配的 MTP 辅助注意力缓存跟随目标层搬运，不参与目标模型评分。草稿 KV 可能回退，投机解码期间无法触发压缩。
