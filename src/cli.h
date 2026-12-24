// What every engine has in common: the interface, the command line and the loop
// that writes one token after the other.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "model_file.h"

class Engine {
public:
    Engine(const Config& config, int max_tokens) : config(config), max_tokens(max_tokens) {}
    virtual ~Engine() = default;

    // Reads new tokens and remembers them. Returns the scores for the next token,
    // after the last token only or after every token.
    virtual std::vector<float> forward(const std::vector<int>& tokens, bool all_scores) = 0;

    // Reads one new token and returns the token with the highest score after it.
    virtual int next(int token) {
        const std::vector<float> scores = forward({token}, false);
        return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
    }

    const Config config;
    const int max_tokens;
    int length = 0;         // tokens in the KV cache

protected:
    // Has to be called before new tokens go into the cache. Writing behind its end would
    // damage other data without any message.
    void check_room(int new_tokens) const {
        if (length + new_tokens > max_tokens)
            fail("the text is longer than the " + std::to_string(max_tokens) + " tokens that fit in the cache");
    }
};

// How much room a text needs in the cache, as an int, which the engines count with.
inline int text_length(size_t prompt, int count) {
    const size_t length = prompt + size_t(std::max(0, count));
    if (length > 1 << 20) fail("a text of " + std::to_string(length) + " tokens is too long");
    return int(length);
}

// program MODEL --option value ..., for example
// engine MODEL --prompt 1,2,3 [--count 60] [--chunk 0] [--ignore-eos 0] [--scores FILE]
struct Options {
    std::string model;
    std::vector<int> prompt;
    std::map<std::string, std::string> values = {
        {"--prompt", ""},       // token numbers with commas between them
        {"--count", "60"},      // how many tokens to write
        {"--chunk", "0"},       // read the prompt in pieces of this size, 0: all at once
        {"--ignore-eos", "0"},  // 1: go on after the end of the answer (for benchmarks)
        {"--scores", ""},       // save the scores after every prompt token in this file
    };

    Options(int argc, char** argv, const std::map<std::string, std::string>& extra) {
        values.insert(extra.begin(), extra.end());
        if (argc < 2) fail("usage: " + std::string(argv[0]) + " MODEL --prompt 1,2,3");
        model = argv[1];
        for (int i = 2; i < argc; i += 2) {
            if (!values.count(argv[i])) fail("unknown option " + std::string(argv[i]));
            if (i + 1 == argc) fail(std::string(argv[i]) + " needs a value");
            values[argv[i]] = argv[i + 1];
        }
        const std::vector<std::vector<int>> all = prompts();
        if (!all.empty()) prompt = all[0];
    }

    // Several prompts can be given, with ; between them.
    std::vector<std::vector<int>> prompts() const {
        std::vector<std::vector<int>> result;
        std::stringstream list(values.at("--prompt"));
        for (std::string part; std::getline(list, part, ';');) {
            std::stringstream numbers(part);
            result.emplace_back();
            for (std::string item; std::getline(numbers, item, ',');) result.back().push_back(to_int(item));
            if (result.back().empty()) fail("--prompt has an empty part");
        }
        return result;
    }

    const std::string& operator[](const std::string& name) const { return values.at(name); }
    int number(const std::string& name) const { return to_int(values.at(name)); }
    int max_tokens() const { return text_length(prompt.size(), number("--count")); }

private:
    static int to_int(const std::string& text) {
        char* end;
        const long value = std::strtol(text.c_str(), &end, 10);
        if (text.empty() || *end) fail("'" + text + "' is not a number");
        if (value != int(value)) fail(text + " is too large");
        return int(value);
    }
};

inline void run(Engine& engine, const Options& options) {
    using Clock = std::chrono::steady_clock;
    auto seconds = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    if (options.prompt.empty()) fail("--prompt needs at least one token");
    for (int token : options.prompt)
        if (token < 0 || token >= engine.config.vocab) fail("the prompt has an unknown token");

    // Read the prompt.
    const int size = int(options.prompt.size()), vocab = engine.config.vocab;
    const int chunk = options.number("--chunk") > 0 ? options.number("--chunk") : size;
    const bool save = !options["--scores"].empty();
    std::vector<float> scores, saved;
    const auto start = Clock::now();
    for (int i = 0; i < size; i += chunk) {
        const auto first = options.prompt.begin() + i;
        scores = engine.forward({first, first + std::min(chunk, size - i)}, save);
        if (save) saved.insert(saved.end(), scores.begin(), scores.end());
    }
    const auto middle = Clock::now();

    // Write the answer.
    int written = 0;
    const auto last = scores.end() - vocab;
    int token = int(std::max_element(last, scores.end()) - last);
    for (; written < options.number("--count"); ++written) {
        if (engine.config.ends_answer(token) && !options.number("--ignore-eos")) break;
        std::printf("%d\n", token);
        std::fflush(stdout);
        token = engine.next(token);
    }
    const auto end = Clock::now();

    std::fprintf(stderr, "prompt: %d tokens, %.1f tokens per second\n", size, size / seconds(start, middle));
    if (written) std::fprintf(stderr, "answer: %d tokens, %.1f tokens per second\n",
                              written, written / seconds(middle, end));
    if (save) {
        FILE* file = std::fopen(options["--scores"].c_str(), "wb");
        if (!file || std::fwrite(saved.data(), sizeof(float), saved.size(), file) != saved.size())
            fail("cannot write " + options["--scores"]);
        std::fclose(file);
    }
}
