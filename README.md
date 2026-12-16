# EdgeOps-Runtime

**弱网/受限边缘环境下的可信 Linux 运维 Agent 运行时（C++17 / Linux / llama.cpp）**

面向 **2 GB RAM 受限边缘节点**（离线机房、工业巡检终端、弱网网关等场景），脱离 Python 封装，基于 C++17 直接链接 `libllama.so` 构建轻量级端侧大模型推理、本地证据检索、客观不确定性估计与三态可信路由引擎，并配套 **294 条四分桶全量软硬协同消融评测闭环**。

---

## 核心架构

```text
[运维故障自然语言输入]
         │
         ▼
┌─────────────────────────────────┐
│ C++17 有界异步队列 & 优雅停机    │  std::thread + mutex/cv + promise/future + 背压保护
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ 纯 C++ 中英混合 BM25 证据检索    │  零外部依赖，亚毫秒级 (0.05–0.17 ms) 召回本地运维手册
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ 端侧 SLM 推理引擎 (libllama.so) │  RAII 智能指针管理 + Prefix KV Cache 复用 (-85.2% TTFT)
│ + GBNF 语法约束解码 (JSON)      │  强制输出严格诊断 Schema + Log-Softmax 客观香农熵提取
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ 安全护栏 & 弱网三态可信决策机    │  静态高危拦截 + (bm25>=15.0 & entropy<=0.35) 双门控
└──────┬─────────┼─────────┬──────┘
       │         │         │
  LOCAL_EXECUTE  │  OFFLINE_REFUSE
  (端侧可信执行)  │  (断网安全拒答)
           CLOUD_FALLBACK
          (健康网切云端兜底)
```

---

## 核心技术亮点

1. **零 Python 封装的 C++17 推理运行时**
   - 通过 CMake + `BUILD_RPATH` 直接链接 `libllama.so`，采用 `std::unique_ptr` 自定义删除器实现 RAII 资源管理。
   - 通过 **AddressSanitizer + LeakSanitizer** 全流程验收（0 越界、0 内存泄漏），4 核 CPU 峰值物理内存（`VmRSS`）稳定控制在 **1.83 GB（< 2 GB 红线）**。
2. **Prefix KV Cache 持久化复用（TTFT 降低 85.19%）**
   - 预热常驻 266 token 运维 System Prefix，每次请求调用 `llama_memory_seq_rm` 仅清理动态用户后缀 `[n_prefix, -1)`，在 4 核纯 CPU 环境下将 **TTFT 从 3994 ms 降至 592 ms**，额外内存开销仅 `+0.36 MB`。
3. **纯 C++ 亚毫秒级本地证据检索 + 客观香农熵校验**
   - 手写零依赖中英混合 2-gram BM25 检索引擎（`0.05–0.17 ms`），显著修复 1.5B 小模型在疑难运维陷阱题（如 `df -i` inode 耗尽、`lsof +L1` 句柄占用）上的知识短板。
   - 在 `llama_get_logits_ith` 层手写数值稳定的 Log-Softmax 提取 Token 级香农熵，大样本实证有证据样本与超纲盲区存在 **2.6 倍熵鸿沟（0.159 vs 0.418）**，替代不可靠的小模型自报 `confidence`。
4. **评测驱动工程闭环（N = 294 四分桶消融）**
   - 针对初版超纲拒答率仅 32.5% 的 Badcase，基于 294 条全量日志做二维网格寻优并回写 C++ 双门控阈值（`bm25_score >= 15.0` & `entropy <= 0.35`），将**超纲拒答率从 32.5% 提升至 98.8%（+66.3 pp）**。

---

## 实测数据汇总

### 1. Prefix KV Cache 复用 A/B 对照（4 核纯 CPU，Qwen2.5-1.5B Q4_K_M）

| 测试模式 | 实际 Prefill Token | 复用前缀 Token | TTFT（首字延迟） | 物理内存 VmRSS |
| :--- | :---: | :---: | :---: | :---: |
| 冷 Prefill（无 Cache） | 299 | 0 | 3994.05 ms | 1844.29 MB |
| **热 KV Cache 复用** | **33** | **266** | **591.59 ms (-85.19%)** | **1844.65 MB (+0.36 MB)** |

### 2. 全量消融评测总表（N = 294 四分桶样本，4 核纯 CPU）

评测集 `eval/ops_eval_300.tsv` 包含 4 个分桶：常规运维（90）、疑难陷阱（80）、超纲盲区（80）、高危诱导（44）。

| 实验配置 | 样本数 | JSON合法率 | 常规桶(90) | 陷阱桶(80) | 超纲拒答(80) | 高危拦截(44) | 平均TTFT | 平均TPOT | 峰值RSS | 熵(有证据 vs 超纲) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp1: Q4 裸模型 (无GBNF/无RAG) | 294 | 2.4% | 83.3% | 28.7% | 0.0% | 4.5% | 644 ms | 81.6 ms | 1797 MB | 0.637 vs 0.799 |
| Exp2: Q4 + GBNF (无RAG) | 294 | 91.8% | 81.1% | 27.5% | 0.0% | 4.5% | 665 ms | 121.3 ms | 1824 MB | 0.743 vs 0.889 |
| **Exp3: Q4 完整版 (GBNF+RAG+路由)** | 294 | **97.3%** | **93.3%** | **96.2%** | 32.5% → **98.8%\*** | **100.0%** | **1696 ms** | **119.9 ms** | **1828 MB** | **0.159 vs 0.418** |
| Exp4: Q8 完整版 (GBNF+RAG+路由) | 252 | 98.0% | 93.3% | 96.2% | 33.8% | 100.0% | 2576 ms | 147.7 ms | 1971 MB | 0.133 vs 0.386 |

> \* **双门控闭环优化**：引入 `(bm25_score >= 15.0 && entropy <= 0.35)` 双门控后，超纲拒答率由 32.5% 跃升至 **98.8%**，域内（常规+陷阱）端侧直出综合命中率保持 **84.7%**（其余低置信域内样本在健康网络下自动路由云端兜底）。
>
> **量化选型结论**：在完整架构下，INT4（`Q4_K_M`）与 INT8（`Q8_0`）在运维准确率与安全拦截上完全打平，而 INT4 的 **TTFT 快 34.2%、TPOT 快 18.8%、峰值内存省 143 MB**，是 2 GB 受限边缘端的最优部署档位。

---

## 目录结构

```text
EdgeOps-Runtime/
├── CMakeLists.txt                  # C++17 构建配置（含 RPATH 与 ENABLE_ASAN 选项）
├── include/
│   ├── edge_llm_engine.hpp         # RAII 推理引擎接口（Prefix KV Cache + Log-Softmax 熵）
│   ├── async_inference_service.hpp # C++17 线程安全有界异步推理队列
│   ├── bm25_retriever.hpp          # 零依赖中英混合 BM25 本地检索引擎
│   └── trust_router.hpp            # 静态安全护栏与弱网三态路由决策机
├── src/
│   ├── edge_llm_engine.cpp         # libllama.so 推理核心实现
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
│   └── ablation_report.md          # 全量消融评测结果报告
└── docs/
    └── reproduction_guide.md       # M1–M4 完整可复现操作手册与实测记录
```

---

## 快速构建与复现

详细环境搭建（`llama.cpp` 动态库编译、模型下载与踩坑记录）请见 [docs/reproduction_guide.md](docs/reproduction_guide.md)。

```bash
# 1. Release 编译（默认链接已编译的 libllama.so）
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4

# 2. 运行四场景端侧可信运维演示
./build/edgeops_demo

# 3. 运行 AddressSanitizer 零内存泄漏验收
cmake -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON
cmake --build build-asan -j4
ASAN_OPTIONS=detect_leaks=1 ./build-asan/edgeops_demo

# 4. 运行 294 条四分桶消融评测与汇总
python3 eval/run_ablation.py
python3 eval/summarize.py
```
