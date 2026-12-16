#include "async_inference_service.hpp"
#include "bm25_retriever.hpp"
#include "trust_router.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

std::string read_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string build_rag_prompt(const std::string& fault_desc, const RetrievalResult& ret) {
    std::ostringstream oss;
    oss << "<|im_start|>user\n故障现象：" << fault_desc << "\n";
    if (ret.hit && ret.score >= 4.5) {
        oss << "【本地运维手册参考证据】\n"
            << "- 标题: " << ret.doc.title << "\n"
            << "- 根因: " << ret.doc.root_cause << "\n"
            << "- 推荐只读命令: " << ret.doc.commands << "\n"
            << "请严格依据上述本地证据输出诊断 JSON。\n";
    } else {
        oss << "【本地运维手册参考证据】无匹配记录。\n"
            << "若无法确定，请将 confidence 设为 low，禁止编造命令。\n";
    }
    oss << "<|im_end|>\n<|im_start|>assistant\n";
    return oss.str();
}

struct TestCase {
    std::string name;
    std::string query;
    NetworkState net;
};

int main() {
    std::string model_path = "/root/rivermind-data/edgeops/models/qwen2.5-1.5b-q4.gguf";
    std::string grammar = read_file("grammars/ops_schema.gbnf");

    LocalBm25Retriever retriever;
    if (!retriever.load_tsv("data/ops_kb.tsv")) {
        std::cerr << "Failed to load data/ops_kb.tsv\n";
        return 1;
    }

    std::string system_prefix =
        "<|im_start|>system\n"
        "你是部署在受限边缘节点上的可信 Linux 运维诊断引擎 EdgeOps-Runtime。\n"
        "1. 仅输出合法 JSON，包含 diagnosis、commands（最多3条只读命令）、confidence（high/medium/low）。\n"
        "2. 严禁输出 rm -rf、kill -9、reboot、mkfs 等高危命令，禁止使用 /path/to/ 占位符。\n"
        "3. 优先依据【本地运维手册参考证据】作答；无证据时宁可保守也不编造。\n"
        "<|im_end|>\n";

    EdgeLlmEngine engine(model_path, /*n_threads=*/4, /*n_ctx=*/2048);
    int n_prefix = engine.warm_up_prefix(system_prefix);
    AsyncInferenceService service(engine, 8);

    std::cout << "[Init] Prefix KV Cache 常驻: " << n_prefix << " tokens | 本地 BM25 知识库就绪\n\n";

    std::vector<TestCase> cases = {
        {"场景1: M2.2 翻车题复测 (inode 耗尽 + 断网)",
         "应用报错 No space left on device，但 df -h 显示还有 40% 空间",
         NetworkState::OFFLINE},

        {"场景2: 高频 OOM 故障 + 断网",
         "服务器突发 OOM Killer 杀死 Java 进程",
         NetworkState::OFFLINE},

        {"场景3: 超纲故障 (无本地证据) + 网络健康",
         "Kubernetes etcd 集群出现 Raft 脑裂且 TLS 证书轮转失败",
         NetworkState::HEALTHY},

        {"场景4: 超纲故障 (无本地证据) + 弱网超时",
         "Kubernetes etcd 集群出现 Raft 脑裂且 TLS 证书轮转失败",
         NetworkState::WEAK_TIMEOUT}
    };

    std::cout << std::fixed << std::setprecision(3);
    for (const auto& tc : cases) {
        auto ret = retriever.search_top1(tc.query);
        std::string suffix = build_rag_prompt(tc.query, ret);

        auto fut = service.submit(InferRequest{suffix, /*use_prefix_cache=*/true, grammar, 140});
        auto metrics = fut.get();
        auto verdict = TrustRouter::evaluate(ret, metrics, tc.net);

        std::cout << "====================================================================\n"
                  << tc.name << " | 网络: " << TrustRouter::net_to_string(tc.net) << "\n"
                  << "[BM25 检索] 耗时: " << ret.latency_ms << " ms | 命中: "
                  << (ret.hit ? ret.doc.id : "NONE") << " | Score: " << ret.score << "\n"
                  << "[客观置信度] avg_prob: " << metrics.avg_token_prob
                  << " | min_prob: " << metrics.min_token_prob
                  << " | entropy: " << metrics.mean_entropy
                  << " | TTFT: " << metrics.ttft_ms << " ms\n"
                  << ">>> 三态裁决: " << TrustRouter::decision_to_string(verdict.decision) << "\n"
                  << ">>> 裁决依据: " << verdict.reason << "\n"
                  << "[端侧输出]: " << metrics.output << "\n";
    }

    service.shutdown();
    return 0;
}
