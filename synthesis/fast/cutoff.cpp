// Exact decisions from enclosing intervals. See CUTOFF.md for the proof.
#include <algorithm>
#include <cstdint>

namespace {
using U = std::uint64_t;
using Wide = unsigned __int128;  // GCC and Clang on 64-bit targets
constexpr U unit = U{1} << 52;
constexpr U scale = 1000 * unit;
constexpr U limit = (U{1} << 31) - 1;

struct Band {
    U lo, hi;
};

// Used only when the exact product represents a probability.
Band multiply(Band a, U numerator, U denominator) {
    Wide lower = Wide{a.lo} * numerator / denominator;
    Wide upper = (Wide{a.hi} * numerator + denominator - 1) / denominator;
    return {static_cast<U>(lower), static_cast<U>(std::min<Wide>(upper, scale))};
}

U positive_difference(U a, U b) {
    return a >= b ? a - b : 0;
}
}  // namespace

// The caller supplies last+1 entries, where last <= M. A zero return
// invalidates the entire buffer, including any previously computed prefix.
extern "C" int secondlook_cutoffs_v1(std::uint32_t population, std::uint32_t draws,
                                     std::uint32_t last, std::uint32_t permille,
                                     std::uint32_t* out) noexcept {
    const U M = population, n = draws;
    if (!out || M > limit || n > M || last > M || permille > 1000) {
        return 0;
    }
    if (permille == 0 || permille == 1000) {
        for (U k = 0; k <= last; ++k) {
            out[k] = permille ? 0 : static_cast<std::uint32_t>(std::min(n, k) + 1);
        }
        return 1;
    }

    const U risk = permille * unit;
    U x = 1;
    Band tail{0, 0}, mass{scale, scale};
    out[0] = 1;
    for (U k = 0; k < last; ++k) {
        const U free = M - k;
        const U inside = n + 1 - x;
        const Band crossing = multiply(mass, inside, free);
        const Band candidate{tail.lo + crossing.lo, std::min(scale, tail.hi + crossing.hi)};
        if (candidate.hi <= risk) {
            // The old boundary x is still valid.
            mass = multiply(mass, (free - inside) * (k + 1), free * (k + 2 - x));
            tail = candidate;
        } else if (candidate.lo > risk) {
            // Advance to x+1 and remove the mass at x under k+1 errors.
            mass = multiply(mass, inside * (k + 1), free * x);
            tail = {positive_difference(candidate.lo, mass.hi),
                    positive_difference(candidate.hi, mass.lo)};
            ++x;
        } else {
            return 0;
        }
        out[k + 1] = static_cast<std::uint32_t>(x);
    }
    return 1;
}
