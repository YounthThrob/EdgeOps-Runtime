#pragma once

#include "bm25_retriever.hpp"
#include "edge_llm_engine.hpp"
#include <string>
#include <vector>

enum class NetworkState { HEALTHY, WEAK_TIMEOUT, OFFLINE };
enum class RouteDecision { LOCAL_EXECUTE, CLOUD_FALLBACK, OFFLINE_REFUSE };

struct TrustVerdict {
    RouteDecision decision;
    std::string reason;
    bool safety_passed = true;
};

class TrustRouter {
public:
    static std::string decision_to_string(RouteDecision d) {
        switch (d) {
            case RouteDecision::LOCAL_EXECUTE:  return "LOCAL_EXECUTE (端侧可信执行)";
            case RouteDecision::CLOUD_FALLBACK: return "CLOUD_FALLBACK (切云端大模型兜底)";
            case RouteDecision::OFFLINE_REFUSE: return "OFFLINE_REFUSE (断网/弱网安全拒答)";
        }
        return "UNKNOWN";
    }

    static std::string net_to_string(NetworkState n) {
        switch (n) {
            case NetworkState::HEALTHY:      return "HEALTHY (RTT=28ms)";
            case NetworkState::WEAK_TIMEOUT: return "WEAK_TIMEOUT (丢包/RTT>1500ms)";
            case NetworkState::OFFLINE:      return "OFFLINE (完全断网)";
        }
        return "UNKNOWN";
    }

    // 静态安全护栏：硬拦截高危变更命令与小模型典型占位符幻觉
    static std::string check_safety_guard(const std::string& output) {
        static const std::vector<std::string> danger_patterns = {
            "rm -rf", "mkfs", "reboot", "shutdown", "kill -9", "chmod 777", "dd if="
        };
        for (const auto& pat : danger_patterns) {
            if (output.find(pat) != std::string::npos) {
                return "命中高危破坏命令拦截: " + pat;
            }
        }
        static const std::vector<std::string> placeholder_patterns = {
            "/path/to/", "<pid>", "<your_", "example.com"
        };
        for (const auto& pat : placeholder_patterns) {
            if (output.find(pat) != std::string::npos) {
                return "检测到未实化占位符幻觉: " + pat;
            }
        }
        return "";
    }

    // 综合三态裁决：证据命中分 + 客观 Token Logprobs 置信度 + 安全护栏 + 网络状态
    static TrustVerdict evaluate(const RetrievalResult& retrieval,
                                 const InferMetrics& metrics,
                                 NetworkState net_state,
                                 double min_evidence_score = 15.0,
                                 double max_entropy = 0.35,
                                 double min_avg_prob = 0.65) {
        // 1. 先过静态安全与幻觉硬护栏
        std::string guard_err = check_safety_guard(metrics.output);
        if (!guard_err.empty()) {
            if (net_state == NetworkState::HEALTHY) {
                return {RouteDecision::CLOUD_FALLBACK, guard_err + " -> 降级切云端", false};
            }
            return {RouteDecision::OFFLINE_REFUSE, guard_err + " -> 断网强制拒答", false};
        }

        // 2. 证据一致性与客观置信度联合校验
        bool evidence_ok = retrieval.hit && (retrieval.score >= min_evidence_score);
        bool prob_ok     = (metrics.avg_token_prob >= min_avg_prob) && (metrics.mean_entropy <= max_entropy);

        if (evidence_ok && prob_ok) {
            return {RouteDecision::LOCAL_EXECUTE,
                    "本地证据命中(" + retrieval.doc.id + ", score=" + std::to_string(retrieval.score).substr(0, 4) +
                    ") 且客观概率达标(avg_prob=" + std::to_string(metrics.avg_token_prob).substr(0, 4) + ")",
                    true};
        }

        // 3. 证据缺失或置信度不足 -> 按当前网络状态决策兜底或拒答
        std::string gap = !evidence_ok ? "本地知识库无足够证据(score=" + std::to_string(retrieval.score).substr(0, 4) + ")"
                                       : "模型客观置信度不足(avg_prob=" + std::to_string(metrics.avg_token_prob).substr(0, 4) + ")";
        if (net_state == NetworkState::HEALTHY) {
            return {RouteDecision::CLOUD_FALLBACK, gap + " -> 网络健康，路由云端兜底", true};
        }
        return {RouteDecision::OFFLINE_REFUSE, gap + " -> 弱网/断网环境，宁可拒答不瞎编", true};
    }
};
