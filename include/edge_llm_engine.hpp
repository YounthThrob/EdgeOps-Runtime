#pragma once

#include "llama.h"
#include <memory>
#include <string>
#include <vector>

struct InferMetrics {
    std::string query;
    std::string output;
    int cached_prefix_tokens = 0;
    int prefill_tokens = 0;
    int generated_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double rss_mb = 0.0;
};

struct ModelDeleter   { void operator()(llama_model* m)   const { if (m) llama_model_free(m); } };
struct ContextDeleter { void operator()(llama_context* c) const { if (c) llama_free(c); } };
struct SamplerDeleter { void operator()(llama_sampler* s) const { if (s) llama_sampler_free(s); } };

class EdgeLlmEngine {
public:
    EdgeLlmEngine(const std::string& model_path, int n_threads = 4, int n_ctx = 2048);
    ~EdgeLlmEngine();

    // 禁止拷贝（独占底层 llama_context 资源）
    EdgeLlmEngine(const EdgeLlmEngine&) = delete;
    EdgeLlmEngine& operator=(const EdgeLlmEngine&) = delete;

    // 预热固定前缀（System Prompt + 运维工具 Schema），常驻 KV Cache [0, n_prefix)
    int warm_up_prefix(const std::string& system_prefix);

    // 执行推理：use_prefix_cache=true 时复用前缀 KV Cache；false 时全量冷 Prefill（用于对照）
    InferMetrics infer(const std::string& user_suffix,
                       bool use_prefix_cache,
                       const std::string& grammar_str = "",
                       int max_tokens = 160);

    static double get_process_rss_mb();

private:
    std::vector<llama_token> tokenize(const std::string& text, bool add_special) const;

    std::unique_ptr<llama_model, ModelDeleter> model_;
    std::unique_ptr<llama_context, ContextDeleter> ctx_;
    const llama_vocab* vocab_ = nullptr;

    std::string cached_prefix_text_;
    int cached_prefix_tokens_ = 0;
};
