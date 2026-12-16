#pragma once

#include "edge_llm_engine.hpp"
#include <condition_variable>
#include <future>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>

struct InferRequest {
    std::string user_suffix;
    bool use_prefix_cache = true;
    std::string grammar_str;
    int max_tokens = 160;
};

class AsyncInferenceService {
public:
    AsyncInferenceService(EdgeLlmEngine& engine, size_t max_queue_size = 16)
        : engine_(engine), max_queue_size_(max_queue_size), stop_(false) {
        worker_ = std::thread(&AsyncInferenceService::worker_loop, this);
    }

    ~AsyncInferenceService() {
        shutdown();
    }

    // 生产者提交任务（异步返回 future），超过有界队列上限时触发背压拒绝，防边缘端 OOM
    std::future<InferMetrics> submit(InferRequest req) {
        std::promise<InferMetrics> prom;
        auto fut = prom.get_future();

        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (stop_) {
                throw std::runtime_error("Service is shutting down");
            }
            if (queue_.size() >= max_queue_size_) {
                throw std::runtime_error("Inference queue full (backpressure triggered)");
            }
            queue_.push(Task{std::move(req), std::move(prom)});
        }
        cv_.notify_one();
        return fut;
    }

    // 优雅停机：处理完队列剩余任务后安全回收线程
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (stop_) return;
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

private:
    struct Task {
        InferRequest req;
        std::promise<InferMetrics> prom;
    };

    void worker_loop() {
        while (true) {
            Task task;
            {
                std::unique_lock<std::mutex> lock(mtx_);
                // 带谓词等待，防止操作系统虚假唤醒
                cv_.wait(lock, [this]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) {
                    return;
                }
                task = std::move(queue_.front());
                queue_.pop();
            }

            try {
                auto result = engine_.infer(
                    task.req.user_suffix,
                    task.req.use_prefix_cache,
                    task.req.grammar_str,
                    task.req.max_tokens
                );
                task.prom.set_value(std::move(result));
            } catch (...) {
                task.prom.set_exception(std::current_exception());
            }
        }
    }

    EdgeLlmEngine& engine_;
    size_t max_queue_size_;
    bool stop_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::queue<Task> queue_;
    std::thread worker_;
};
