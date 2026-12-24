// Answers many users at once and measures how long each of them waits.
//
// server_cuda MODEL --requests FILE --slots 32
//
// Each line of the file is one user: the arrival in seconds, the number of tokens to
// write and the tokens of the prompt with commas between them. Prints one answer per line.
#include <chrono>
#include <fstream>
#include <thread>

#include "fast_engine.h"
#include "scheduler.h"

std::vector<Request> read_requests(const std::string& path, const Config& config) {
    std::ifstream file(path);
    if (!file) fail("cannot read " + path);
    std::vector<Request> requests;
    for (std::string line; std::getline(file, line);) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::stringstream numbers(line);
        Request request;
        if (!(numbers >> request.arrival >> request.count)) fail("a request is not readable: " + line);
        for (int token; numbers >> token;) {
            if (token < 0 || token >= config.vocab) fail("a prompt has an unknown token");
            request.prompt.push_back(token);
        }
        if (!numbers.eof()) fail("a request is not readable: " + line);
        if (request.prompt.empty() || request.count < 1) fail("a request needs a prompt and a count above 0");
        requests.push_back(request);
    }
    if (requests.empty()) fail("there are no requests in " + path);
    return requests;
}

// The value that a share of all numbers does not exceed, 0.5 for the median.
double quantile(std::vector<double> values, double share) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    return values[size_t(share * (values.size() - 1) + 0.5)];
}

void print_report(const std::vector<Request>& requests, double seconds) {
    size_t written = 0, read = 0;
    std::vector<double> first, gaps;
    for (const Request& r : requests) {
        written += r.answer.size();
        read += r.prompt.size();
        if (!r.times.empty()) first.push_back(1000 * (r.times[0] - r.arrival));
        for (size_t i = 1; i < r.times.size(); ++i) gaps.push_back(1000 * (r.times[i] - r.times[i - 1]));
    }
    std::fprintf(stderr, "%zu users, %zu tokens read, %zu written in %.3f s\n", requests.size(), read, written, seconds);
    std::fprintf(stderr, "all users together: %.1f tokens per second\n", written / seconds);
    std::fprintf(stderr, "first token after: median %.1f ms, 95%% within %.1f ms\n", quantile(first, 0.5), quantile(first, 0.95));
    std::fprintf(stderr, "time between tokens: median %.2f ms, 95%% within %.2f ms\n", quantile(gaps, 0.5), quantile(gaps, 0.95));
}

template <class Format>
void serve(const ModelFile& file, const Options& options) {
    std::vector<Request> requests = read_requests(options["--requests"], file.config);
    const int slots = options.number("--slots"), budget = options.number("--budget");
    if (slots < 1 || budget < 1) fail("--slots and --budget have to be at least 1");
    int longest = 0;
    for (const Request& r : requests) longest = std::max(longest, text_length(r.prompt.size(), r.count));

    FastEngine<Format> engine(file, longest, std::max(budget, slots), false,
                              options.number("--profile"), slots);
    Scheduler scheduler(requests, slots, budget, options["--batching"] == "continuous", file.config,
                        options.number("--ignore-eos"));
    engine.step({0}, {{0, 0}}, 1);              // the first launch is slow, so do it before the clock starts

    const auto start = std::chrono::steady_clock::now();
    auto now = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
    while (!scheduler.finished()) {
        const Step step = scheduler.plan(now());
        if (step.tokens.empty()) {              // nobody is here, wait for the next user
            std::this_thread::sleep_for(std::chrono::duration<double>(std::max(0.0, scheduler.next_arrival() - now())));
            continue;
        }
        const std::vector<int> best = engine.step(step.tokens, step.places, int(step.slots.size()));
        scheduler.deliver(step, best, now());
    }
    const double seconds = now();

    for (const Request& request : requests) {
        for (size_t i = 0; i < request.answer.size(); ++i) std::printf(i ? ",%d" : "%d", request.answer[i]);
        std::printf("\n");
    }
    print_report(requests, seconds);
    engine.profiler.print();
}

int main(int argc, char** argv) {
    const Options options(argc, argv, {{"--requests", ""}, {"--slots", "32"}, {"--budget", "256"},
                                     {"--batching", "continuous"}, {"--weights", "int8"}, {"--profile", "0"}});
    const std::string weights = options["--weights"], batching = options["--batching"];
    if (batching != "continuous" && batching != "static") fail("--batching has to be continuous or static");
    const ModelFile file = load_model(options.model);
    if (weights == "f32") serve<Float32>(file, options);
    else if (weights == "bf16") serve<BFloat16>(file, options);
    else if (weights == "int8") serve<Int8>(file, options);
    else fail("--weights has to be f32, bf16 or int8");
}
