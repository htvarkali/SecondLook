// Exact quantized Hit@10 for Apple silicon, macOS 15+.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <string>
#include "train_rank.hpp"

namespace sl {
constexpr int dim = BPR::width, top = 10, tile = 256;
static_assert(dim == 32 && dim * 127 * 127 < (1 << 24));
enum Mode { matrix, nested, row, priority };

// Round to nearest with ties to even, saturate symmetrically. Products
// and all partial sums on this integer grid are exact in float32.
inline float32x4_t quant(const float* p) {
    const auto x = vrndnq_f32(vmulq_n_f32(vld1q_f32(p), 128.f));
    return vmaxq_f32(vdupq_n_f32(-127.f), vminq_f32(x, vdupq_n_f32(127.f)));
}
inline void quant_float(const float* p, float* out) {
    for (int k = 0; k < dim; k += 4) vst1q_f32(out+k, quant(p+k));
}
inline int8x16_t quant_bytes(const float* p) {
    const auto a = vmovn_s32(vcvtq_s32_f32(quant(p)));
    const auto b = vmovn_high_s32(a, vcvtq_s32_f32(quant(p+4)));
    const auto c = vmovn_s32(vcvtq_s32_f32(quant(p+8)));
    const auto d = vmovn_high_s32(c, vcvtq_s32_f32(quant(p+12)));
    return vmovn_high_s16(vmovn_s16(b), d);
}
inline int float_dot(const float* p, const float* q) {
    auto acc = vdupq_n_f32(0);
    for (int k = 0; k < dim; k += 4)
        acc = vfmaq_f32(acc, vld1q_f32(p+k), vld1q_f32(q+k));
    return static_cast<int>(vaddvq_f32(acc));
}

// Threshold -1 wins ties, 0 loses ties, 127 masks a competitor.
// Saturating the difference to int8 preserves all three comparisons.
inline int count16(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d, const int8_t* mask) {
    const auto ab = vqmovn_high_s32(vqmovn_s32(a), b);
    const auto cd = vqmovn_high_s32(vqmovn_s32(c), d);
    const auto gap = vqmovn_high_s16(vqmovn_s16(ab), cd);
    const auto wins = vcgtq_s8(gap, vld1q_s8(mask));
    return -vaddvq_s8(vreinterpretq_s8_u8(wins));
}
inline int count_gemm(const float* scores, int n, const int8_t* mask, int truth, int wins) {
    const auto t = vdupq_n_f32(static_cast<float>(truth));
    int j = 0;
    for (; j+16 <= n && wins < top; j += 16) {
        auto gap = [&](int k) { return vcvtq_s32_f32(vsubq_f32(vld1q_f32(scores+j+k), t)); };
        wins += count16(gap(0), gap(4), gap(8), gap(12), mask+j);
    }
    for (; j < n && wins < top; ++j)
        wins += mask[j] != 127 && static_cast<int>(scores[j])-truth > mask[j];
    return wins;
}
inline int32x4_t row_dot(const int8_t* p, int8x16_t x, int8x16_t y) {
    auto a = vdotq_s32(vdupq_n_s32(0), vld1q_s8(p), x);
    return vdotq_s32(a, vld1q_s8(p+16), y);
}
inline int32x4_t four_dots(const int8_t* p, int8x16_t x, int8x16_t y) {
    const auto a = vpaddq_s32(row_dot(p,x,y), row_dot(p+dim,x,y));
    const auto b = vpaddq_s32(row_dot(p+2*dim,x,y), row_dot(p+3*dim,x,y));
    return vpaddq_s32(a, b);
}

struct Query { int user, position; };
struct Active { int id, truth, wins; };
struct Result {
    int pass_count, passed, measured;
    int64_t pairs;
};

class Model {
    int items, size;
    BPR net;
    std::vector<int> order;
    std::vector<Query> queries;
    std::vector<int8_t> mask;
    // All workspaces allocated by this model during timed operations.
    std::vector<int8_t> codes;
    std::vector<float> table, features, block, scores;
    std::vector<Active> active;

    int8_t* thresholds(int i) { return mask.data() + static_cast<std::size_t>(i)*items; }

    bool row_hit(int i, int64_t& pairs) {
        const auto [u, pos] = queries[i];
        const auto* user = net.user.data()+dim*u;
        const auto x = quant_bytes(user), y = quant_bytes(user+16);
        const int truth = vaddvq_s32(row_dot(codes.data()+dim*pos, x, y));
        const auto t = vdupq_n_s32(truth);
        const auto* m = thresholds(i);
        int wins = 0, j = 0;
        for (; j+16 <= items && wins < top; j += 16) {
            const auto* p = codes.data() + dim*j;
            auto gap = [&](int k) { return vsubq_s32(four_dots(p+dim*k,x,y), t); };
            wins += count16(gap(0), gap(4), gap(8), gap(12), m+j);
        }
        for (; j < items && wins < top; ++j) {
            const int s = vaddvq_s32(row_dot(codes.data()+dim*j, x, y));
            wins += m[j] != 127 && s-truth > m[j];
        }
        pairs += j;
        return wins < top;
    }

    void rows(int target, Result& result) {
        codes.resize(items*dim);
        for (int j = 0; j < items; ++j) {
            const auto* p = net.item.data() + dim*order[j];
            vst1q_s8(codes.data()+dim*j, quant_bytes(p));
            vst1q_s8(codes.data()+dim*j+16, quant_bytes(p+16));
        }
        int hits = 0;
        for (int i = 0; i < size; ++i) {
            hits += row_hit(i, result.pairs);
            const int remaining = size-i-1;
            if (hits >= target || hits+remaining < target) {
                result.passed = hits >= target;
                if (!remaining) result.pass_count = hits;
                return;
            }
        }
    }
    void prepare() {
        table.resize(items*dim);
        for (int j = 0; j < items; ++j)
            quant_float(net.item.data()+dim*order[j], table.data()+dim*j);
        features.resize(size*dim);
        active.resize(size);
        for (int i = 0; i < size; ++i) {
            auto* p = features.data()+i*dim;
            quant_float(net.user.data()+dim*queries[i].user, p);
            active[i] = {i, float_dot(p, table.data()+dim*queries[i].position), 0};
        }
        block.resize(tile*dim);
    }

    void stage(int start, int width, int count, int base, Result& result) {
        for (int i = 0; i < count; ++i) {
            const auto* p = features.data()+dim*active[base+i].id;
            std::memcpy(block.data()+dim*i, p, dim*sizeof(float));
        }
        if (scores.size() < static_cast<std::size_t>(count)*width)
            scores.resize(static_cast<std::size_t>(count)*width);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, width, dim,
                    1.f, block.data(), dim, table.data()+dim*start, dim,
                    0.f, scores.data(), width);
        result.pairs += static_cast<int64_t>(count)*width;
    }

public:
    Model(int users, int movies, unsigned seed, float rate, bool popular,
          const int32_t* pairs, int n, const uint8_t* seen, const int32_t* q, int count)
        : items(movies), size(count), net(users,movies,seed,rate), order(items),
          queries(count), mask(static_cast<std::size_t>(items)*count) {
        std::iota(order.begin(), order.end(), 0);
        std::vector<int> freq(items, 0);
        for (int i = 0; i < n; ++i) {
            const int u = pairs[2*i], p = pairs[2*i+1];
            if (u<0 || u>=users || p<0 || p>=items)
                throw std::invalid_argument("Training pair outside dimensions");
            if (popular) ++freq[p];
        }
        if (popular)
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return freq[a] > freq[b]; });
        std::vector<int> position(items), by_user(users, -1), next(size);
        for (int j = 0; j < items; ++j) position[order[j]] = j;
        // Compute tie thresholds in SIMD, then scatter sparse training positives.
        // The loader constructs seen from exactly these pairs.
        const std::vector<uint16_t> ids(order.begin(), order.end());
        for (int i = 0; i < size; ++i, q += 2) {
            const int u = q[0], t = q[1];
            if (u<0 || u>=users || t<0 || t>=items)
                throw std::invalid_argument("Query outside dimensions");
            if (seen[static_cast<std::size_t>(u)*items+t])
                throw std::invalid_argument("Query item seen in training");
            queries[i] = {u, position[t]};
            next[i] = by_user[u];
            by_user[u] = i;
            auto* m = thresholds(i);
            if (!popular) {
                std::memset(m, -1, t);
            } else {
                const auto limit = vdupq_n_u16(t);
                int j = 0;
                for (; j+16 <= items; j+=16) {
                    const auto a = vmovn_u16(vcltq_u16(vld1q_u16(ids.data()+j),limit));
                    const auto b = vmovn_high_u16(a,vcltq_u16(vld1q_u16(ids.data()+j+8),limit));
                    vst1q_s8(m+j,vreinterpretq_s8_u8(b));
                }
                for (; j<items; ++j) m[j] = -(order[j]<t);
            }
            m[position[t]] = 127;
        }
        for (int j = 0; j < n; ++j) {
            for (int i = by_user[pairs[j*2]]; i != -1; i = next[i])
                thresholds(i)[position[pairs[j*2+1]]] = 127;
        }
    }

    void train(const int32_t* triples, int n) { net.train(triples, n); }

    void score(const int32_t* depths, int length, int target, int mode,
               int32_t* live, Result& result) {
        result = {-1, 0, 0, 0};
        if (mode == row) return rows(target, result);
        if (BLASSetThreading(BLAS_THREADING_SINGLE_THREADED))
            throw std::runtime_error("Accelerate single threading unsupported");
        prepare();
        int start = 0, remaining = size;
        for (int l = 0; l < length; ++l) {
            const int width = depths[l]-start;
            const bool last = mode == priority && l == length-1;
            if (last) {
                std::sort(active.begin(), active.begin()+remaining, [](Active a, Active b) {
                    if (a.wins != b.wins) return a.wins > b.wins;
                    if (a.truth != b.truth) return a.truth < b.truth;
                    return a.id < b.id;
                });
            }
            int kept = 0;
            for (int base = 0; base < remaining;) {
                const int count = std::min(last ? 32 : tile, remaining-base);
                stage(start, width, count, base, result);
                // Stable in-place compaction never overwrites a pending query.
                for (int i = 0; i < count; ++i) {
                    auto a = active[base+i];
                    a.wins = count_gemm(scores.data()+i*width, width,
                                        thresholds(a.id)+start, a.truth, a.wins);
                    if (a.wins < top) active[kept++] = a;
                }
                base += count;
                if (last && base < remaining &&
                    (kept >= target || kept+remaining-base < target)) {
                    result.passed = kept >= target;
                    return;
                }
            }
            live[result.measured++] = kept;
            remaining = kept;
            start = depths[l];
            if (mode != matrix && remaining < target && l+1 < length) {
                return;
            }
        }
        result.pass_count = remaining;
        result.passed = remaining >= target;
    }
};

thread_local std::string error;
template<typename F> const char* checked(F call) noexcept {
    try { call(); return nullptr; }
    catch (const std::exception& e) { error = e.what(); return error.c_str(); }
    catch (...) { return "Unknown ranking failure"; }
}
} // namespace sl

extern "C" {
const char* sl_create(sl::Model** out, int users, int items, unsigned seed, float rate,
                      int popular, const int32_t* pairs, int n, const uint8_t* seen,
                      const int32_t* queries, int count) {
    return sl::checked([&] {
        *out = new sl::Model(users, items, seed, rate, popular, pairs,n,seen,queries,count);
    });
}
void sl_destroy(sl::Model* p) { delete p; }
const char* sl_train(sl::Model* p, const int32_t* triples, int count) {
    return sl::checked([&] { p->train(triples,count); });
}
const char* sl_score(sl::Model* p, const int32_t* depths, int length, int target, int mode,
                     int32_t* live, sl::Result* result) {
    return sl::checked([&] { p->score(depths,length,target,mode,live,*result); });
}
}
