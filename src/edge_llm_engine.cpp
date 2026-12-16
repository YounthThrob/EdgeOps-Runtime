#include "edge_llm_engine.hpp"

#include <chrono>
#include <fstream>
#include <sstream>
#include <stdexcept>

double EdgeLlmEngine::get_process_rss_mb() {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            long kb = 0;
            iss >> kb;
            return static_cast<double>(kb) / 1024.0;
        }
    }
    return -1.0;
}

EdgeLlmEngine::EdgeLlmEngine(const std::string& model_path, int n_threads, int n_ctx) {
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    model_.reset(llama_model_load_from_file(model_path.c_str(), mparams));
    if (!model_) {
        throw std::runtime_error("Failed to load model: " + model_path);
    }

    vocab_ = llama_model_get_vocab(model_.get());

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    ctx_.reset(llama_init_from_model(model_.get(), cparams));
    if (!ctx_) {
        throw std::runtime_error("Failed to create llama_context");
    }
}

EdgeLlmEngine::~EdgeLlmEngine() {
    ctx_.reset();
    model_.reset();
    llama_backend_free();
}

std::vector<llama_token> EdgeLlmEngine::tokenize(const std::string& text, bool add_special) const {
    int n = -llama_tokenize(vocab_, text.c_str(), text.size(), nullptr, 0, add_special, true);
    if (n <= 0) return {};
    std::vector<llama_token> tokens(n);
    if (llama_tokenize(vocab_, text.c_str(), text.size(), tokens.data(), tokens.size(), add_special, true) < 0) {
        throw std::runtime_error("Tokenization failed");
    }
    return tokens;
}

int EdgeLlmEngine::warm_up_prefix(const std::string& system_prefix) {
    llama_memory_clear(llama_get_memory(ctx_.get()), true);
    auto tokens = tokenize(system_prefix, /*add_special=*/true);
    if (tokens.empty()) return 0;

    llama_batch batch = llama_batch_get_one(tokens.data(), tokens.size());
    if (llama_decode(ctx_.get(), batch) != 0) {
        throw std::runtime_error("Prefix warm-up decode failed");
    }
    cached_prefix_text_ = system_prefix;
    cached_prefix_tokens_ = static_cast<int>(tokens.size());
    return cached_prefix_tokens_;
}

InferMetrics EdgeLlmEngine::infer(const std::string& user_suffix,
                                  bool use_prefix_cache,
                                  const std::string& grammar_str,
                                  int max_tokens) {
    InferMetrics res;
    res.query = user_suffix;
    auto t_start = std::chrono::steady_clock::now();

    std::vector<llama_token> prompt_tokens;
    if (use_prefix_cache && cached_prefix_tokens_ > 0) {
        // 仅清理 [cached_prefix_tokens_, -1) 的动态上下文，保留前缀 KV Cache！
        llama_memory_seq_rm(llama_get_memory(ctx_.get()), 0, cached_prefix_tokens_, -1);
        prompt_tokens = tokenize(user_suffix, /*add_special=*/false);
        res.cached_prefix_tokens = cached_prefix_tokens_;
    } else {
        // 冷启动对照：清空全部 KV Cache，从头 Prefill 完整 Prompt
        llama_memory_clear(llama_get_memory(ctx_.get()), true);
        prompt_tokens = tokenize(cached_prefix_text_ + user_suffix, /*add_special=*/true);
        res.cached_prefix_tokens = 0;
    }
    res.prefill_tokens = static_cast<int>(prompt_tokens.size());

    auto sparams = llama_sampler_chain_default_params();
    std::unique_ptr<llama_sampler, SamplerDeleter> smpl(llama_sampler_chain_init(sparams));
    if (!grammar_str.empty()) {
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_grammar(vocab_, grammar_str.c_str(), "root"));
    }
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_greedy());

    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
    if (llama_decode(ctx_.get(), batch) != 0) {
        throw std::runtime_error("Prefill decode failed");
    }

    for (int i = 0; i < max_tokens; ++i) {
        llama_token tok = llama_sampler_sample(smpl.get(), ctx_.get(), -1);
        if (i == 0) {
            auto t_first = std::chrono::steady_clock::now();
            res.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
        }
        if (llama_vocab_is_eog(vocab_, tok)) {
            break;
        }

        char buf[256];
        int n = llama_token_to_piece(vocab_, tok, buf, sizeof(buf), 0, true);
        if (n > 0) {
            res.output.append(buf, n);
        }
        res.generated_tokens++;

        batch = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx_.get(), batch) != 0) {
            break;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    res.rss_mb = get_process_rss_mb();

    // 如果是冷启动测试，推理完重新预热前缀，保证后续热复用可用
    if (!use_prefix_cache && !cached_prefix_text_.empty()) {
        warm_up_prefix(cached_prefix_text_);
    }
    return res;
}
