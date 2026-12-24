// Writes with a large model that is helped by guesses.
//
// speculate_cuda MODEL --prompt 1,2,3 --draft SMALL_MODEL    a small model guesses
// speculate_cuda MODEL --prompt 1,2,3 --draft lookup         guesses from the text so far
// speculate_cuda MODEL --prompt 1,2,3 --draft none           no guesses, to compare
//
// Several prompts can be given, with ; between them.
#include <chrono>

#include "speculative.h"

template <class Format>
void write(const ModelFile& file, const Options& options, const std::vector<std::vector<int>>& prompts) {
    using Clock = std::chrono::steady_clock;
    const std::string draft = options["--draft"];
    const int count = options.number("--count"), ahead = options.number("--ahead");
    if (ahead < 1) fail("--ahead has to be at least 1");
    size_t longest = 0;
    for (const auto& prompt : prompts) longest = std::max(longest, prompt.size());
    // The first launches below need room for 5 tokens, also if the texts are shorter.
    const int max_tokens = std::max(5, text_length(longest, std::max(count, 1)));
    const int max_new = std::max(int(longest), text_length(1, ahead));

    FastEngine<Format> engine(file, max_tokens, max_new, true, options.number("--profile"), 1, ahead + 1);
    std::unique_ptr<Guesser> guesser;
    if (draft == "lookup") {
        guesser = std::make_unique<LookupGuesser>();
    } else if (draft != "none") {
        const ModelFile small = load_model(draft);
        if (small.config.vocab != file.config.vocab) fail("the two models use different tokens");
        guesser = std::make_unique<ModelGuesser>(small, max_tokens, false);
    }
    engine.check({0, 0});                       // the first launches are slow, so do them before the clock starts
    engine.length = 0;
    engine.next(0);
    if (guesser) guesser->guess({0, 0, 0, 0}, 2);

    for (const std::vector<int>& prompt : prompts) {
        engine.length = 0;
        std::vector<int> text = prompt;
        const std::vector<float> scores = engine.forward(prompt, false);
        const int first = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
        const auto start = Clock::now();
        const Statistics s = write_answer(engine, guesser.get(), text, first, count, ahead,
                                          options.number("--ignore-eos"));
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();

        const size_t written = text.size() - prompt.size();
        for (size_t i = prompt.size(); i < text.size(); ++i) std::printf(i > prompt.size() ? ",%d" : "%d", text[i]);
        std::printf("\n");
        std::fprintf(stderr, "answer: %zu tokens, %.1f tokens per second, %d steps, %d of %d guesses right\n",
                     written, written / seconds, s.steps, s.accepted, s.guessed);
    }
    engine.profiler.print();
}

int main(int argc, char** argv) {
    const Options options(argc, argv, {{"--draft", "lookup"}, {"--ahead", "4"}, {"--weights", "int8"}, {"--profile", "0"}});
    const std::string weights = options["--weights"];
    const ModelFile file = load_model(options.model);
    const std::vector<std::vector<int>> prompts = options.prompts();
    for (const auto& prompt : prompts)
        for (int token : prompt)
            if (token < 0 || token >= file.config.vocab) fail("the prompt has an unknown token");
    if (prompts.empty()) fail("--prompt needs at least one token");
    if (weights == "f32") write<Float32>(file, options, prompts);
    else if (weights == "bf16") write<BFloat16>(file, options, prompts);
    else if (weights == "int8") write<Int8>(file, options, prompts);
    else fail("--weights has to be f32, bf16 or int8");
}
