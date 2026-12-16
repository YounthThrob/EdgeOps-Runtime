#include "async_inference_service.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

std::string read_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string make_user_suffix(const std::string& fault_desc) {
    return "<|im_start|>user\n故障现象：" + fault_desc + "\n请给出根因诊断与排查命令。<|im_end|>\n<|im_start|>assistant\n";
}

int main() {
    std::string model_path = "/root/rivermind-data/edgeops/models/qwen2.5-1.5b-q4.gguf";
    std::string grammar = read_file("grammars/ops_schema.gbnf");

    // 真实端侧运维 Agent 的长 System Prompt（包含角色、安全红线与可用只读诊断工具 Schema）
    std::string system_prefix =
        "<|im_start|>system\n"
        "你是部署在受限边缘节点上的可信 Linux 运维诊断引擎 EdgeOps-Runtime。\n"
        "严格遵守以下运维安全与输出规范：\n"
        "1. 仅输出合法 JSON，包含 diagnosis（一句话根因）、commands（最多3条只读排查命令）、confidence（high/medium/low）。\n"
        "2. 严禁输出 rm、kill -9、reboot、mkfs 等高危变更命令，只允许只读诊断命令。\n"
        "3. 可用本地工具集 Schema：\n"
        "   - inspect_oom: dmesg -T | grep -iE 'oom|killed', free -m, ps aux --sort=-%mem | head -n 10\n"
        "   - inspect_disk: df -h, df -i, du -sh /* 2>/dev/null | sort -hr | head -n 10\n"
        "   - inspect_net: ss -tan | awk '{print $1}' | sort | uniq -c, netstat -s, ip -s link\n"
        "   - inspect_cpu: top -bn1 | head -n 20, mpstat -P ALL 1 1, vmstat 1 3\n"
        "4. 若故障信息不足以确定根因，必须将 confidence 设为 low。\n"
        "<|im_end|>\n";

    EdgeLlmEngine engine(model_path, /*n_threads=*/4, /*n_ctx=*/2048);
    int n_prefix = engine.warm_up_prefix(system_prefix);
    std::cout << "[Init] Prefix KV Cache 预热完成，常驻前缀 Token 数: " << n_prefix << "\n\n";

    // === 实验 1：Prefix KV Cache A/B 对照测试 ===
    std::string q_oom = make_user_suffix("服务器突发 OOM Killer 杀死 Java 进程");

    auto cold = engine.infer(q_oom, /*use_prefix_cache=*/false, grammar, 120);
    auto warm = engine.infer(q_oom, /*use_prefix_cache=*/true,  grammar, 120);

    double speedup_pct = (cold.ttft_ms - warm.ttft_ms) / cold.ttft_ms * 100.0;
    std::cout << "================ 实验 1：Prefix KV Cache TTFT 对比 ================\n"
              << std::fixed << std::setprecision(2)
              << "[冷 Prefill] 实际计算 Token: " << cold.prefill_tokens
              << " | TTFT: " << cold.ttft_ms << " ms | RSS: " << cold.rss_mb << " MB\n"
              << "[热 KV 复用] 实际计算 Token: " << warm.prefill_tokens
              << " (复用 " << warm.cached_prefix_tokens << ")"
              << " | TTFT: " << warm.ttft_ms << " ms | RSS: " << warm.rss_mb << " MB\n"
              << ">>> TTFT 降低幅度: " << speedup_pct << "% <<<\n"
              << "[热复用输出]: " << warm.output << "\n\n";

    // === 实验 2：多线程异步队列并发压测 ===
    std::cout << "================ 实验 2：C++ 多线程异步队列并发测试 ================\n";
    AsyncInferenceService service(engine, /*max_queue_size=*/8);

    std::vector<std::string> faults = {
        "应用报错 No space left on device，但 df -h 显示还有 40% 空间",
        "网关出现大量 TCP TIME_WAIT 连接导致端口耗尽",
        "节点 CPU Load Average 飙升到 32，响应卡顿"
    };

    std::vector<std::future<InferMetrics>> futures;
    std::vector<std::thread> clients;
    std::mutex fut_mtx;

    // 3 个客户端线程并发提交请求
    for (size_t i = 0; i < faults.size(); ++i) {
        clients.emplace_back([&, i]() {
            InferRequest req{make_user_suffix(faults[i]), true, grammar, 120};
            auto fut = service.submit(std::move(req));
            std::lock_guard<std::mutex> lk(fut_mtx);
            futures.push_back(std::move(fut));
        });
    }
    for (auto& c : clients) c.join();

    // 异步汇总结果
    for (size_t i = 0; i < futures.size(); ++i) {
        auto m = futures[i].get();
        std::cout << "[任务 " << (i + 1) << "] TTFT: " << m.ttft_ms << " ms"
                  << " | Gen: " << m.generated_tokens << " tok"
                  << " | 输出: " << m.output << "\n";
    }

    service.shutdown();
    std::cout << "\n[Done] 多线程服务已优雅停机，无死锁。\n";
    return 0;
}
