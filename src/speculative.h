// Speculative decoding: writes several tokens per step of a large model.
//
// Checking a few tokens together takes a large model less time than computing them one
// by one, because its weights are loaded only once. So something fast guesses the next
// tokens, and the large model checks all guesses at once. It keeps them up to the first
// wrong one, and adds its own choice there. The answer is the one that the large model
// would have written alone.
#pragma once
#include <memory>

#include "fast_engine.h"

class Guesser {
public:
    virtual ~Guesser() = default;
    // Up to `count` tokens that may come after the text.
    virtual std::vector<int> guess(const std::vector<int>& text, int count) = 0;
};

// Looks for the last few tokens earlier in the text and repeats what came after them.
// Costs nothing, and works well if the answer repeats parts of the question.
class LookupGuesser : public Guesser {
public:
    std::vector<int> guess(const std::vector<int>& text, int count) override {
        const int size = int(text.size());
        for (int length = 3; length >= 2; --length)
            for (int end = size - 1; end >= length; --end)
                if (std::equal(text.end() - length, text.end(), text.begin() + end - length))
                    return {text.begin() + end, text.begin() + std::min(size, end + count)};
        return {};
    }
};

// Asks a small model.
class ModelGuesser : public Guesser {
public:
    ModelGuesser(const ModelFile& file, int max_tokens, bool profile)
        : engine_(file, max_tokens, max_tokens, true, profile) {}

    std::vector<int> guess(const std::vector<int>& text, int count) override {
        // Forget the guesses that turned out to be wrong.
        size_t same = 0;
        while (same < read_.size() && same + 1 < text.size() && read_[same] == text[same]) ++same;
        read_.resize(same);
        engine_.length = int(same);

        if (text.size() - same > 2) {           // at the start: the whole prompt
            engine_.forward({text.begin() + same, text.end() - 1}, false);
            read_.assign(text.begin(), text.end() - 1);
        }
        while (read_.size() + 1 < text.size()) next(text[read_.size()]);
        std::vector<int> guesses;
        for (int token = text.back(); int(guesses.size()) < count;) guesses.push_back(token = next(token));
        return guesses;
    }

private:
    int next(int token) {
        read_.push_back(token);
        return engine_.next(token);
    }

    FastEngine<Int8> engine_;
    std::vector<int> read_;                     // the tokens in its KV cache
};

struct Statistics {
    int steps = 0, guessed = 0, accepted = 0;
};

// Writes up to `count` tokens after `text` and appends them to it. `token` is the first
// of them. The engine has to have read the text already.
template <class Format>
Statistics write_answer(FastEngine<Format>& engine, Guesser* guesser, std::vector<int>& text, int token,
                        int count, int ahead, bool ignore_eos) {
    Statistics result;
    auto ends = [&](int t) { return engine.config.ends_answer(t) && !ignore_eos; };
    if (count < 1 || ends(token)) return result;
    text.push_back(token);
    for (int written = 1; written < count; ++result.steps) {
        std::vector<int> guesses;
        const int room = std::min(ahead, count - written - 1);
        if (guesser && room > 0) guesses = guesser->guess(text, room);

        std::vector<int> best;
        if (guesses.empty()) {
            best = {engine.next(text.back())};
        } else {
            std::vector<int> tokens = {text.back()};
            tokens.insert(tokens.end(), guesses.begin(), guesses.end());
            best = engine.check(tokens);
        }
        size_t right = 0;
        while (right < guesses.size() && guesses[right] == best[right]) ++right;
        engine.length -= int(guesses.size() - right);       // forget the wrong ones
        result.guessed += int(guesses.size());
        result.accepted += int(right);

        // best[0], best[1], ... are the right guesses, and then the engine's own choice.
        for (size_t k = 0; k <= right; ++k, ++written) {
            if (ends(best[k])) return result;
            text.push_back(best[k]);
        }
    }
    return result;
}
