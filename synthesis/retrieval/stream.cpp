// Run the complete update/check loop through a single Python call. The caller
// owns Online and its state. Use exactly the same definition as online_rank.
#include "online.cpp"

namespace sl {
struct StreamResult {
    int64_t hit, checks, rows, pairs, reused, inferred, events;
};

void run_stream(Online& engine, const int32_t* events, int count, int target,
                int cadence, int first, bool skip, StreamResult& result) {
    result = {};
    if (!events || count <= 0 || target < 0 || cadence <= 0 || first <= 0)
        throw std::invalid_argument("Invalid event stream or schedule");
    const int64_t horizon = count;
    const int64_t last = 1 + (horizon - 1) / cadence;
    if (first > last) throw std::invalid_argument("First check exceeds the horizon");

    auto advance_to = [&](int64_t end) {
        if (end > result.events) {
            engine.advance(events + 6 * result.events, static_cast<int>(end - result.events));
            result.events = end;
        }
    };
    int64_t check = first;
    while (check <= last) {
        advance_to(std::min(horizon, check * cadence));
        OnlineResult measured{};
        engine.check(target, measured);
        ++result.checks;
        result.rows += measured.rows;
        result.pairs += measured.pairs;
        result.reused += measured.reused;
        if (measured.passed) {
            result.hit = check;
            return;
        }
        // Each event can create at most one new hit. The bound includes
        // equality, and the last checkpoint may occur before last*cadence.
        if (skip && measured.slack > 0) {
            const int64_t through = result.events + measured.slack;
            const int64_t safe = through >= horizon ? last : through / cadence;
            result.inferred += safe - check;
            check = safe;
        }
        ++check;
    }
    // Inferred failures avoid inspections only. Apply every remaining update.
    advance_to(horizon);
}
} // namespace sl

extern "C" const char* sl_stream(sl::Online* engine, const int32_t* events,
                                 int count, int target, int cadence, int first,
                                 int skip, sl::StreamResult* result) {
    return sl::checked([&] {
        if (!engine || !result) throw std::invalid_argument("Missing online engine or result");
        sl::run_stream(*engine, events, count, target, cadence, first, skip != 0, *result);
    });
}
