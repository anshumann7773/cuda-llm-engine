// Decides which tokens the GPU computes next when many users ask at the same time.
//
// The GPU is hardly slower with 32 tokens at once than with one, so the scheduler
// fills every step with work. Each user who is being answered has a slot, which is a
// place in the KV cache. A step holds
//   - the newest token of every answer that is being written, and
//   - as many tokens of waiting prompts as still fit.
// As soon as an answer ends, the next user gets its slot ("continuous batching").
#pragma once
#include <algorithm>
#include <deque>
#include <vector>

#include "kernels_fast.h"

struct Request {
    double arrival;                     // seconds after the start
    int count;                          // tokens to write
    std::vector<int> prompt;

    std::vector<int> answer;            // filled in by the scheduler
    std::vector<double> times;          // when each token of the answer was ready
};

struct Step {
    std::vector<int> tokens;
    std::vector<Place> places;
    std::vector<int> slots;             // whose next token comes from tokens 0, 1, 2, ...
};

class Scheduler {
public:
    // budget: the most tokens in one step. If `continuous` is false, new users wait
    // until everyone in the group before them is finished ("static batching").
    Scheduler(std::vector<Request>& requests, int slots, int budget, bool continuous, const Config& config,
              bool ignore_eos)
        : requests_(requests), slots_(slots), budget_(std::max(budget, slots)), continuous_(continuous),
          config_(config), ignore_eos_(ignore_eos) {
        for (int r = 0; r < int(requests.size()); ++r) waiting_.push_back(r);
        std::stable_sort(waiting_.begin(), waiting_.end(),
                         [&](int a, int b) { return requests[a].arrival < requests[b].arrival; });
    }

    bool finished() const { return waiting_.empty() && !anyone_active(); }
    double next_arrival() const { return requests_[waiting_.front()].arrival; }

    // The work for the next step. Empty if everyone who has arrived is finished.
    Step plan(double now) {
        if (continuous_ || !anyone_active())
            for (Slot& slot : slots_)
                if (slot.request < 0 && !waiting_.empty() && next_arrival() <= now) {
                    slot = {waiting_.front(), 0};
                    waiting_.pop_front();
                }

        // Tokens whose answer is needed have to come first in a step.
        Step step, rest;
        for (int s = 0; s < int(slots_.size()); ++s)
            if (slots_[s].request >= 0 && writing(slots_[s])) {
                step.tokens.push_back(requests_[slots_[s].request].answer.back());
                step.places.push_back({s, slots_[s].length++});
                step.slots.push_back(s);
            }
        int room = budget_ - int(step.tokens.size());
        for (int s = 0; s < int(slots_.size()) && room > 0; ++s) {
            Slot& slot = slots_[s];
            if (slot.request < 0 || writing(slot)) continue;
            const std::vector<int>& prompt = requests_[slot.request].prompt;
            for (; room > 0 && slot.length < int(prompt.size()); --room) {
                const bool last = slot.length + 1 == int(prompt.size());
                Step& part = last ? step : rest;
                if (last) step.slots.push_back(s);
                part.tokens.push_back(prompt[slot.length]);
                part.places.push_back({s, slot.length++});
            }
        }
        step.tokens.insert(step.tokens.end(), rest.tokens.begin(), rest.tokens.end());
        step.places.insert(step.places.end(), rest.places.begin(), rest.places.end());
        return step;
    }

    // Hands the results of a step to the users.
    void deliver(const Step& step, const std::vector<int>& best, double now) {
        for (size_t k = 0; k < best.size(); ++k) {
            Slot& slot = slots_[step.slots[k]];
            Request& request = requests_[slot.request];
            const bool ends = config_.ends_answer(best[k]) && !ignore_eos_;
            if (!ends) {
                request.answer.push_back(best[k]);
                request.times.push_back(now);
            }
            if (ends || int(request.answer.size()) == request.count) slot = {};
        }
    }

private:
    struct Slot {
        int request = -1;               // -1: free
        int length = 0;                 // tokens in the KV cache
    };

    bool writing(const Slot& slot) const {
        return slot.length >= int(requests_[slot.request].prompt.size());
    }
    bool anyone_active() const {
        return std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.request >= 0; });
    }

    std::vector<Request>& requests_;
    std::deque<int> waiting_;           // in the order of their arrival
    std::vector<Slot> slots_;
    const int budget_;
    const bool continuous_;
    const Config config_;
    const bool ignore_eos_;
};
