# 压缩方法架构

[English](methods.md) | 简体中文 | [文档导航](../README.zh.md)

插件通过 `vllm.general_plugins` 发现入口，适配 HUST 内部调度器和 worker 接口。[配置](../usage/configuration.zh.md)决定使用哪个后端。两种内置方法共用宿主校验，管理 KV 的时机不同。

## 运行时分工

| 组件 | 职责 |
| --- | --- |
| `core` 与 `host` | 判断启用状态、读取配置、描述模型、接入宿主钩子并校验布局 |
| `CompressionBackend` | 解析方法选项、声明 `runtime_spec`，为各进程选择调度器和 provider 工厂 |
| 调度器 | 管理请求状态和块的分配、回收。默认实现还授权并提交事务 |
| Provider | 绑定 worker 缓存、转换坐标、维护跨步骤的 worker 状态 |
| `KVCompressionMethod` | 检查方法兼容性、绑定模型运行器并执行算法 |

各进程独立构造后端。调度器读取静态预算时无需创建 worker 算法或分配设备缓冲。worker 在宿主加载权重之前调用 `prepare_model_load`。provider 通过 `create_method` 创建算法，并绑定已校验的逐层缓存。[源码阅读指南](../development/source-reading.zh.md)列出各阶段的实现与测试。

## TriAttention

TriAttention 用校准 Query 统计为缓存 Key 评分。请求满足条件时，默认运行时预留私有目标块。前向和采样结束后，worker 把选中的 KV 复制到目标块。宿主接受输出后，调度器才能提交缩短后的物理历史。语义位置继续推进。详见[选择策略与事务边界](ascend-adaptation-vs-triattention-vllm.zh.md)。

## AoH 动态比例窗口

实验性 [AoH](https://github.com/ernie-research/AoH) 后端提供专用调度器和 provider，在注意力计算中写入 KV，无需 Query 校准或采样后的压缩事务。操作见[离线分类](../usage/calibration.zh.md)和[执行与性能采集](../usage/serving.zh.md)。

**分头规则。** 对每个全注意力层，去掉 Q 投影中的 gate 行，通过 FP32 薄 QR 和小矩阵 SVD 得到 `KᵀQ` 的奇异值。设归一化奇异值为 `p`，有效秩为 `exp(-∑ p log p)`。对共享一个 KV 头的 Q 头分数取均值，最低分的组成为全局头，同分时头号小者优先。调度器根据该表计算容量，worker 还会核验 Q/K 指纹。

**可见范围。** 对下标为 `i` 的查询，令 `L = i + 1`、`S = prefix_tokens`。全局头可见全部历史，局部头按下式计算包含前缀的预算。

`W = min(L, max(min_window_tokens, ceil(window_ratio × L)))`

`W = L` 时全部可见，否则可见 `[0,S)` 与 `[L-W+S,L)`。例如 `L=6000`、`S=128`、下限 512、比例 0.1 时，局部头可见 128 个前缀 token 和最近 472 个 token。

**存储与执行。** 每个请求的全注意力块按层和 KV 头拆成 128-token 页。局部头复用自身完全过期的页，全局头持续追加。重算时根据语义页号和请求块表重建映射。调度器取各 rank 的最大需求，向上取整到逻辑页。

快速路径的预填充使用昇腾融合推理注意力，应用因果掩码或逐行窗口掩码。前缀和尾部共用一次 softmax。打包超出工作区限制时由 Triton 直接读页。混合批次开头的单 token 行走分页解码。解码将当前 KV 写入与分段注意力融合，再归并部分结果。整图重放使用固定地址的缓冲区，填充行不写 KV。

**TP 均衡。** 两个 KV 头、TP=2 时，可在加载权重期间交换选定层的 Q、gate、K、V 分片及对应输出投影列。调度器和 worker 使用相同的置换，磁盘权重与分类表不变。即使跨层全局头总数均衡，单层计算量仍可能不同。

## 注册其他方法

实现可调用工厂 `create_backend(options, vllm_config, model_shape)`，返回 [CompressionBackend](../../src/vllm_ascend_kvcompress/methods/backend.py)。以下注册方式任选一种。进程内注册应在方法查找前完成。

```python
from my_package.method import create_backend
from vllm_ascend_kvcompress import register_method

register_method("my_method", create_backend)
```

独立安装的扩展可在包中声明入口点。

```toml
[project.entry-points."vllm_ascend_kvcompress.methods"]
my_method = "my_package.method:create_backend"
```

[注册表](../../src/vllm_ascend_kvcompress/methods/registry.py)去除名称两端空白并转小写。名称由字母或数字组成，可含 `-` 或 `_`。重复注册、后端名称不匹配或工厂直接返回 worker 算法都会报错。内置方法通过[延迟工厂](../../src/vllm_ascend_kvcompress/methods/builtins.py)注册。

- 在 `MethodRuntimeSpec` 中声明触发阈值、必需后缀、目标容量和请求输出下限。将 worker 准备工作放在 `prepare_model_load`，由 `create_method` 返回 [KVCompressionMethod](../../src/vllm_ascend_kvcompress/methods/base.py)。
- 使用默认 provider 时，`compress(request)` 须完成所有层的写入并返回统一的 `CompressionResult.physical_num_tokens`，其值必须等于 `runtime_spec.max_physical_num_tokens`。请求与块表由调度器负责修改。
- 生命周期不同时覆盖 `create_provider` 与 `create_scheduler`。Query 观察和逐层物理长度属于需要显式选择、已停止维护的[旧扩展适配器](../../src/vllm_ascend_kvcompress/extensions/legacy.py)。新后端应自行维护所需扩展。
- 测试覆盖注册、配置、生命周期、失败清理和数值行为。声明服务支持或性能结论前，在目标宿主与负载上验证。

[冻结的方法说明](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/b3d2ed2692b5575b5ae77b93fc82e32c9119be8e/archive/mod-targeted-20261023/compress-mixed/snapshot/docs/design/methods.zh.md)保留早期接口和测量背景。
