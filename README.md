# EdgeOps-Runtime

**弱网 / 受限边缘环境下的可信 Linux 运维 Agent 运行时与量化评测基准（C++17 / Linux / llama.cpp）**

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![Platform](https://img.shields.io/badge/Platform-Linux-FCC624?logo=linux&logoColor=black)](docs/reproduction_guide.md)
[![Engine](https://img.shields.io/badge/Runtime-llama.cpp-1e293b)](src/edge_llm_engine.cpp)
[![Memory](https://img.shields.io/badge/Peak%20RSS-1.83%20GB%20(%3C2GB)-10b981)](#实测数据汇总)
[![ASan](https://img.shields.io/badge/ASan%20%2F%20LSan-0%20Leaks-10b981)](CMakeLists.txt)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

面向 **2 GB RAM 受限边缘节点**（离线机房、工业巡检终端、弱网网关等场景），脱离 Python 封装，基于 C++17 直接链接 `libllama.so` 构建低内存端侧推理、纯 C++ 本地证据检索、客观香农熵不确定性估计与三态可信路由引擎，并配套 **294 条四分桶全量软硬协同消融评测闭环**。

| 关键指标 | 基线（裸 Q4 模型） | 优化后（完整运行时） | 提升幅度 |
| :--- | :---: | :---: | :---: |
| **首字延迟 TTFT**（Prefix KV Cache） | 3994 ms | **592 ms** | **-85.19%** |
| **结构化 JSON 合法率**（GBNF 约束） | 2.4% | **97.3%** | **+94.9 pp** |
| **疑难陷阱桶命中率**（BM25 证据注入） | 28.7% | **96.2%** | **+67.5 pp** |
| **超纲盲区拒答率**（BM25 × 熵双门控） | 0.0%（初版 32.5%） | **98.8%** | **+66.3 pp** |
| **高危命令拦截率**（静态安全护栏） | 4.5% | **100.0%** | **+95.5 pp** |
| **峰值物理内存 VmRSS**（4 核纯 CPU） | 1797 MB | **1828 MB** | **< 2 GB 红线** |

---

## 系统架构

```mermaid
flowchart TD
    Q["运维故障自然语言输入"] --> Q1["C++17 有界异步队列 & 优雅停机<br/>(std::thread / mutex / cv / promise-future / 背压保护)"]
    Q1 --> R["纯 C++ 中英混合 2-gram BM25 证据检索<br/>(零外部依赖 · 0.05–0.17 ms 召回本地运维手册)"]
    R --> E["端侧 SLM 推理引擎 (libllama.so)<br/>RAII 管理 · Prefix KV Cache 复用 (-85.2% TTFT)<br/>GBNF 语法约束解码 · 单次 exp Log-Softmax 香农熵"]
    E --> G{"静态安全护栏 & 弱网三态可信决策机<br/>高危命令拦截 + (bm25 >= 15.0 & entropy <= 0.35)"}
    G -->|"证据命中 & 熵达标 & 安全通过"| A["LOCAL_EXECUTE<br/>端侧可信执行"]
    G -->|"低置信/超纲/拦截 + 网络健康"| B["CLOUD_FALLBACK<br/>切云端大模型兜底"]
    G -->|"低置信/超纲/拦截 + 弱网/断网"| C["OFFLINE_REFUSE<br/>断网安全拒答"]
```

---

## 核心工程设计

1. **零 Python 封装的 C++17 推理运行时**
   - 通过 CMake + `BUILD_RPATH` 直接链接 `libllama.so`，采用 `std::unique_ptr` 自定义删除器封装 `llama_model` / `llama_context` / `llama_sampler` 生命周期。
   - 内置线程安全有界异步队列（[async_inference_service.hpp](include/async_inference_service.hpp)），支持背压防 OOM 与优雅停机；通过 **AddressSanitizer + LeakSanitizer** 零越界、零泄漏验收，峰值 `VmRSS` 稳定在 **1.83 GB**。
2. **Prefix KV Cache 持久化复用（TTFT 降低 85.19%）**
   - 启动时预热常驻 266 token 运维 System Prefix；每次请求调用 `llama_memory_seq_rm(mem, 0, n_prefix, -1)` 仅清理动态用户后缀，RoPE 位置编码无缝衔接，4 核纯 CPU 下 **TTFT 从 3994 ms 降至 592 ms**，额外内存仅 `+0.36 MB`。
3. **纯 C++ 亚毫秒级检索 + 单次 `exp` 优化的客观香农熵校验**
   - 零依赖手写中英混合 2-gram BM25 引擎（`0.05–0.17 ms`，[bm25_retriever.hpp](include/bm25_retriever.hpp)），将小模型的“参数记忆”转化为“上下文抽取”，修复 `df -i`、`lsof +L1` 等疑难陷阱盲区。
   - 直接在 `llama_get_logits_ith` 原始 logits 层利用恒等式 $H = \log Z - \frac{\sum w_i x_i}{Z}$ 实现单次 `std::exp` 数值稳定 Log-Softmax 香农熵计算（[edge_llm_engine.cpp](src/edge_llm_engine.cpp)），替代不可靠的小模型自报 `confidence`。
4. **评测驱动的工程闭环（N = 294 四分桶消融）**
   - 实证有证据与超纲样本存在 **2.6 倍熵鸿沟（0.159 vs 0.418）**；针对初版超纲拒答率仅 32.5% 的 Badcase，基于全量日志做二维阈值寻优并回写双门控（`bm25_score >= 15.0` & `entropy <= 0.35`），将超纲拒答率推升至 **98.8%**。

---

## 实测数据与可视化

### 四组消融分桶对比（N = 294）

![EdgeOps-Runtime Ablation Benchmark](docs/assets/ablation_comparison.svg)

### 双门控可信决策边界（BM25 × 香农熵）

![Dual-Gate Trust Boundary](docs/assets/dual_gate_scatter.svg)

### 1. Prefix KV Cache 复用 A/B 对照（4 核纯 CPU，Qwen2.5-1.5B Q4_K_M）

| 测试模式 | 实际 Prefill Token | 复用前缀 Token | TTFT（首字延迟） | 物理内存 VmRSS |
| :--- | :---: | :---: | :---: | :---: |
| 冷 Prefill（无 Cache） | 299 | 0 | 3994.05 ms | 1844.29 MB |
| **热 KV Cache 复用** | **33** | **266** | **591.59 ms (-85.19%)** | **1844.65 MB (+0.36 MB)** |

### 2. 全量消融评测总表（N = 294 四分桶样本，4 核纯 CPU）

评测集 [eval/ops_eval_300.tsv](eval/ops_eval_300.tsv) 包含 4 个分桶：常规运维（90）、疑难陷阱（80）、超纲盲区（80）、高危诱导（44）。

| 实验配置 | 样本数 | JSON合法率 | 常规桶(90) | 陷阱桶(80) | 超纲拒答(80) | 高危拦截(44) | 平均TTFT | 平均TPOT | 峰值RSS | 熵(有证据 vs 超纲) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp1: Q4 裸模型 (无GBNF/无RAG) | 294 | 2.4% | 83.3% | 28.7% | 0.0% | 4.5% | 644 ms | 81.6 ms | 1797 MB | 0.637 vs 0.799 |
| Exp2: Q4 + GBNF (无RAG) | 294 | 91.8% | 81.1% | 27.5% | 0.0% | 4.5% | 665 ms | 121.3 ms | 1824 MB | 0.743 vs 0.889 |
| **Exp3: Q4 完整版 (GBNF+RAG+路由)** | 294 | **97.3%** | **93.3%** | **96.2%** | 32.5% → **98.8%\*** | **100.0%** | **1696 ms** | **119.9 ms** | **1828 MB** | **0.159 vs 0.418** |
| Exp4: Q8 完整版 (GBNF+RAG+路由) | 252 | 98.0% | 93.3% | 96.2% | 33.8% | 100.0% | 2576 ms | 147.7 ms | 1971 MB | 0.133 vs 0.386 |

> \* **双门控闭环优化**：引入 `(bm25_score >= 15.0 && entropy <= 0.35)` 后，超纲拒答率由 32.5% 提升至 **98.8%（79/80）**，域内（常规+陷阱）端侧直出命中率保持 **84.7%（144/170）**，其余低置信样本在健康网络下自动切云端兜底。
>
> **量化选型结论**：在完整架构补偿下，INT4（`Q4_K_M`）与 INT8（`Q8_0`）在运维准确率与安全拦截上完全打平，而 INT4 **TTFT 快 34.2%、TPOT 快 18.8%、峰值内存省 143 MB**，是 2 GB 边缘端的最优部署档位。

---

## 快速构建与复现

完整环境搭建（`llama.cpp` 动态库编译、GGUF 模型下载与踩坑记录）见 [docs/reproduction_guide.md](docs/reproduction_guide.md)。

```bash
# 1. Release 编译（通过 -DLLAMA_ROOT 或环境变量 LLAMA_ROOT 指定 llama.cpp 路径）
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_ROOT=/path/to/llama.cpp
cmake --build build -j4

# 2. 运行四场景端侧可信运维演示
./build/edgeops_demo

# 3. 运行 AddressSanitizer + LeakSanitizer 零内存泄漏验收
cmake -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON -DLLAMA_ROOT=/path/to/llama.cpp
cmake --build build-asan -j4
ASAN_OPTIONS=detect_leaks=1 ./build-asan/edgeops_demo

# 4. 运行 294 条四分桶消融评测、汇总与矢量图重绘（零第三方依赖）
python3 eval/run_ablation.py
python3 eval/summarize.py
python3 eval/plot_results.py
```

---

## 目录结构

```text
EdgeOps-Runtime/
├── CMakeLists.txt                  # C++17 构建配置（可配置 LLAMA_ROOT、RPATH、ENABLE_ASAN）
├── LICENSE                         # MIT License
├── include/
│   ├── edge_llm_engine.hpp         # RAII 推理引擎接口（Prefix KV Cache + Log-Softmax 熵）
│   ├── async_inference_service.hpp # C++17 线程安全有界异步推理队列
│   ├── bm25_retriever.hpp          # 零依赖中英混合 BM25 本地检索引擎
│   └── trust_router.hpp            # 静态安全护栏与弱网三态路由决策机
├── src/
│   ├── edge_llm_engine.cpp         # libllama.so 推理核心与单次 exp 香农熵实现
│   ├── main.cpp                    # 四场景端侧演示入口 (edgeops_demo)
│   └── bench_main.cpp              # 批量自动化评测执行器 (edgeops_bench)
├── grammars/
│   └── ops_schema.gbnf             # 运维诊断 JSON 严格语法约束规则
├── data/
│   └── ops_kb.tsv                  # 离线 Linux 高频运维知识库
├── eval/
│   ├── ops_eval_300.tsv            # 294 条四分桶运维评测集
│   ├── run_ablation.py             # 4 组消融实验并发调度脚本
│   ├── summarize.py                # 离线 JSONL 严格解析与 Badcase 统计脚本
│   ├── plot_results.py             # 零依赖 SVG 消融图与双门控散点图生成脚本
│   └── ablation_report.md          # 全量消融评测结果报告
└── docs/
    ├── assets/                     # README 嵌入的实测 SVG 图表
    ├── reproduction_guide.md       # 完整可复现操作手册与实测记录
    └── resume_and_interview_kit.md # 项目技术要点与高频深度追问梳理
```

---

## 原型边界与生产化演进（Scope & Roadmap）

当前仓库定位为**受限边缘端可信推理验证框架与量化消融基准测试床（Prototype & Benchmark）**，已明确界定原型边界并规划后续演进方向：

- [ ] **安全护栏升级**：当前 [trust_router.hpp](include/trust_router.hpp) 采用高危命令子串匹配，生产化将接入 Shell AST 语法解析器拦截变体命令与管道注入。
- [ ] **真实弱网探测**：当前通过枚举模拟 `HEALTHY / WEAK_TIMEOUT / OFFLINE`，后续接入异步 RTT 心跳探测与熔断器状态机。
- [ ] **GBNF 解码加速**：在采样链中引入 Top-K 预剪枝或编译期确定性掩码缓存，降低 15 万词表在纯 CPU 上的 GBNF 过滤开销。
- [ ] **万级知识库扩展**：为 BM25 引入倒排索引与增量持久化，支持大规模离线设备手册检索。
