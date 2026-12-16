#include "llama.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

double get_process_rss_mb() {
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

std::string read_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

struct ModelDeleter   { void operator()(llama_model* m)   const { if (m) llama_model_free(m); } };
struct ContextDeleter { void operator()(llama_context* c) const { if (c) llama_free(c); } };
struct SamplerDeleter { void operator()(llama_sampler* s) const { if (s) llama_sampler_free(s); } };

struct InferMetrics {
    std::string output;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    int generated_tokens = 0;
    double rss_mb = 0.0;
};

class EdgeLlmEngine {
public:
    EdgeLlmEngine(const std::string& model_path, int n_threads, int n_ctx = 2048) {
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

    ~EdgeLlmEngine() {
        ctx_.reset();
        model_.reset();
        llama_backend_free();
    }

    InferMetrics infer(const std::string& prompt, const std::string& grammar_str, int max_tokens = 200) {
        InferMetrics res;
        auto t_start = std::chrono::steady_clock::now();

        int n_prompt = -llama_tokenize(vocab_, prompt.c_str(), prompt.size(), nullptr, 0, true, true);
        std::vector<llama_token> prompt_tokens(n_prompt);
        if (llama_tokenize(vocab_, prompt.c_str(), prompt.size(),
                           prompt_tokens.data(), prompt_tokens.size(), true, true) < 0) {
            throw std::runtime_error("Tokenization failed");
        }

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
                std::string piece(buf, n);
                std::cout << piece << std::flush;
                res.output += piece;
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
        return res;
    }

private:
    std::unique_ptr<llama_model, ModelDeleter> model_;
    std::unique_ptr<llama_context, ContextDeleter> ctx_;
    const llama_vocab* vocab_ = nullptr;
};

int main(int argc, char** argv) {
    std::string model_path = "/root/rivermind-data/edgeops/models/qwen2.5-1.5b-q4.gguf";
    std::string grammar_path = (argc > 1) ? argv[1] : "";
    std::string grammar_str = grammar_path.empty() ? "" : read_file(grammar_path);

    std::string prompt =
        "<|im_start|>system\n"
        "你是一名严谨的Linux端侧运维诊断助手。针对运维故障给出根因判断和3条核心排查命令。<|im_end|>\n"
        "<|im_start|>user\n"
        "服务器出现OOM Killer杀死进程，请给出诊断和排查命令。<|im_end|>\n"
        "<|im_start|>assistant\n";

    std::cout << "=== 模式: " << (grammar_str.empty() ? "自由生成 (无约束)" : "GBNF 语法约束 (严格 JSON)") << " ===\n";

    EdgeLlmEngine engine(model_path, /*n_threads=*/4);
    auto m = engine.infer(prompt, grammar_str, 180);

    double tpot_ms = (m.generated_tokens > 1) ? (m.total_ms - m.ttft_ms) / (m.generated_tokens - 1) : 0.0;
    std::cout << "\n\n--- 端侧实测指标 ---\n"
              << "TTFT (首字延迟): " << m.ttft_ms << " ms\n"
              << "TPOT (单Token) : " << tpot_ms << " ms (" << (tpot_ms > 0 ? 1000.0 / tpot_ms : 0) << " tok/s)\n"
              << "生成 Token 数  : " << m.generated_tokens << "\n"
              << "进程物理内存RSS: " << m.rss_mb << " MB\n";
    return 0;
}
