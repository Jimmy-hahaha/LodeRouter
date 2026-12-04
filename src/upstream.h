#pragma once

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "../include/cpp-httplib/httplib.h"
#include "config.h"
#include "log.h"

// ───────── 上游连接池：按 target.url 复用 Client，避免每请求 TCP/TLS 握手 ─────────
class ClientPool {
public:
    struct Handle {
        std::unique_ptr<httplib::Client> cli;
        std::string key;
        ClientPool* pool = nullptr;
        bool reusable = true;

        Handle(std::unique_ptr<httplib::Client> c, std::string k, ClientPool* p, bool r)
            : cli(std::move(c)), key(std::move(k)), pool(p), reusable(r) {}
        ~Handle();
        Handle(Handle&&) noexcept = default;
        Handle& operator=(Handle&&) noexcept = default;
        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;
    };

    Handle acquire(const Target& target) {
        std::unique_ptr<httplib::Client> client;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = idle_.find(target.url);
            if (it != idle_.end()) {
                while (!it->second.empty()) {
                    client = std::move(it->second.back());
                    it->second.pop_back();
                    if (client && client->is_valid()) break;
                    client.reset();
                }
            }
        }
        if (!client) {
            client = std::make_unique<httplib::Client>(target.url);
            if (!client->is_valid()) {
                log_error("invalid target url '" + target.url + "'");
            }
        }
        configure(*client, target);
        return Handle{std::move(client), target.url, this, true};
    }

    void release(const std::string& key, std::unique_ptr<httplib::Client> client, bool reusable) {
        if (!client || !reusable || !client->is_valid()) return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto& list = idle_[key];
        if (list.size() >= 8) return;
        list.push_back(std::move(client));
    }

    static void configure(httplib::Client& cli, const Target& target) {
        cli.set_connection_timeout(target.connect_timeout_s);
        cli.set_read_timeout(target.first_byte_timeout_s);
        cli.set_write_timeout(target.timeout_s);
        cli.set_keep_alive(true);
    }

private:
    std::mutex mutex_;
    std::unordered_map<std::string, std::vector<std::unique_ptr<httplib::Client>>> idle_;
};

inline ClientPool::Handle::~Handle() {
    if (pool && cli) pool->release(key, std::move(cli), reusable);
}

inline ClientPool g_clients;

// ───────── 流式桥：上游线程写队列，HTTP 线程从队列读，首字节可单独计时 ─────────
struct StreamBridge {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::string> chunks;
    std::string tail;
    std::string error;
    int status = 0;
    bool done = false;
    bool failed = false;
    bool aborted = false;
    std::size_t max_chunks = 64;
    std::function<void(const std::string&)> on_complete;

    bool push(const char* data, std::size_t len) {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return aborted || chunks.size() < max_chunks; });
        if (aborted) return false;
        chunks.emplace_back(data, len);
        tail.append(data, len);
        if (tail.size() > 16 * 1024) tail.erase(0, tail.size() - 16 * 1024);
        cv.notify_all();
        return true;
    }

    void finish(bool ok, int code, std::string err) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            done = true;
            failed = !ok;
            status = code;
            error = std::move(err);
        }
        cv.notify_all();
        if (on_complete) on_complete(tail);
    }

    bool wait_first(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait_for(lock, timeout, [&] { return !chunks.empty() || done; });
        return !chunks.empty();
    }

    bool pop(std::string& out, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        if (!cv.wait_for(lock, timeout, [&] { return !chunks.empty() || done; })) {
            aborted = true;
            return false;
        }
        if (chunks.empty()) return false;
        out = std::move(chunks.front());
        chunks.pop_front();
        cv.notify_all();
        return true;
    }

    void abort() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            aborted = true;
        }
        cv.notify_all();
    }
};

// ───────── 非流式转发：把整个响应收集起来，保留上游状态码与 Content-Type ─────────
struct BufferedResponse {
    bool ok = false;
    int status = 0;
    std::string body;
    std::string content_type = "application/json";
    std::string error;
};

inline BufferedResponse post_buffered(ClientPool::Handle& handle, const Target& target,
                                      const std::string& body,
                                      const httplib::Headers& headers) {
    BufferedResponse out;
    std::string collected;
    auto first = std::make_shared<std::atomic<bool>>(true);
    auto res = handle.cli->Post(
        "/v1/chat/completions", headers, body, "application/json",
        [&](const char* data, std::size_t len) -> bool {
            if (first->exchange(false)) handle.cli->set_read_timeout(target.timeout_s);
            collected.append(data, len);
            return true;
        },
        nullptr);
    if (!res) {
        out.error = httplib::to_string(res.error());
        handle.reusable = false;
        return out;
    }
    out.status = res->status;
    out.body = std::move(collected);
    out.content_type = res->get_header_value("Content-Type");
    if (out.content_type.empty()) out.content_type = "application/json";
    out.ok = res->status >= 200 && res->status < 300;
    handle.reusable = res->status < 500;
    return out;
}

// ───────── 流式转发：返回 bridge；调用方等首字节，失败就换下一个 target ─────────
inline std::shared_ptr<StreamBridge> post_stream(ClientPool::Handle handle, const Target& target,
                                                 const std::string& body,
                                                 const httplib::Headers& headers,
                                                 std::function<void(const std::string&)> on_complete = {}) {
    auto bridge = std::make_shared<StreamBridge>();
    bridge->on_complete = std::move(on_complete);
    std::thread([bridge, handle = std::move(handle), target, body, headers]() mutable {
        auto first = std::make_shared<std::atomic<bool>>(true);
        auto res = handle.cli->Post(
            "/v1/chat/completions", headers, body, "application/json",
            [bridge, first, &handle, &target](const char* data, std::size_t len) -> bool {
                if (first->exchange(false)) handle.cli->set_read_timeout(target.timeout_s);
                return bridge->push(data, len);
            },
            nullptr);
        if (!res) {
            handle.reusable = false;
            bridge->finish(false, 0, httplib::to_string(res.error()));
        } else {
            handle.reusable = res->status < 500;
            bridge->finish(res->status >= 200 && res->status < 300, res->status, {});
        }
    }).detach();
    return bridge;
}
