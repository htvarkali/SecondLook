// Reuse identical BPR and quantized NEON dot products from the static study.
#include "rank.cpp"
#include <array>
#include <deque>
namespace sl {
enum Policy { Census, Dirty, Lazy, Witness, EagerWitness, Stack, Recent, Rescan, Reserve };
struct OnlineResult {
    int passed, hits, rows, reused, slack;
    int64_t pairs;
};
class Online {
    int n, m, groups;
    float rate;
    int policy;
    bool eager, lifo, witness;
    std::vector<float> user, item;
    std::vector<int8_t> codes;
    std::vector<uint16_t> order, position, seen, target;
    std::vector<int8_t> status;
    std::vector<std::array<uint16_t,top>> old;
    std::deque<int> pending;
    int known = 0;

    uint16_t* mask(int u) { return seen.data()+static_cast<std::size_t>(groups)*u; }
    static bool used(const uint16_t* s, int j) { return s[j>>4] & (1u<<(j&15)); }
    int dot(int j, int8x16_t x, int8x16_t y) const {
        return vaddvq_s32(row_dot(codes.data()+dim*j,x,y));
    }
    // A prior miss is sufficient only after rechecking all ten witnesses.
    bool reuse(int u, int8x16_t x, int8x16_t y, int truth, OnlineResult& r) {
        const auto* s = mask(u);
        for (int j : old[u]) {
            if (used(s,j)) return false;
            ++r.pairs;
            if (dot(j,x,y)-truth <= -(order[j]<target[u])) return false;
        }
        ++r.reused;
        return true;
    }
    template<bool remember>
    bool hit(int u, OnlineResult& r) {
        ++r.rows;
        const auto* p = user.data()+dim*u;
        const auto x = quant_bytes(p), y = quant_bytes(p+16);
        const int t = target[u], truth = dot(position[t],x,y);
        // -1 is an invalidated miss and -2 an invalidated hit.
        if constexpr (remember)
            if (status[u] == -1 && reuse(u,x,y,truth,r)) return false;
        const auto* s = mask(u);
        const auto bits = vcreate_u8(UINT64_C(0x8040201008040201));
        const auto limit = vdupq_n_u16(t);
        const auto value = vdupq_n_s32(truth);
        int wins = 0, j = 0;
        for (; j+16 <= m && wins < top; j+=16) {
            const auto* a = codes.data()+dim*j;
            auto gap = [&](int k) { return vsubq_s32(four_dots(a+dim*k,x,y),value); };
            const auto ab = vqmovn_high_s32(vqmovn_s32(gap(0)),gap(4));
            const auto cd = vqmovn_high_s32(vqmovn_s32(gap(8)),gap(12));
            const auto delta = vqmovn_high_s16(vqmovn_s16(ab),cd);
            const auto lo = vmovn_u16(vcltq_u16(vld1q_u16(order.data()+j),limit));
            const auto tie = vmovn_high_u16(lo,vcltq_u16(vld1q_u16(order.data()+j+8),limit));
            auto winners = vcgtq_s8(delta,vreinterpretq_s8_u8(tie));
            const uint16_t exclude = s[j>>4];
            if constexpr (remember) {
                const unsigned low = vaddv_u8(vand_u8(vget_low_u8(winners),bits));
                const unsigned high = vaddv_u8(vand_u8(vget_high_u8(winners),bits));
                unsigned set = (low | (high<<8)) & ~exclude;
                while (set && wins < top) {
                    old[u][wins++] = j + __builtin_ctz(set);
                    set &= set-1;
                }
            } else {
                const auto excluded = vcombine_u8(vdup_n_u8(exclude),vdup_n_u8(exclude>>8));
                winners = vbicq_u8(winners,vtstq_u8(excluded,vcombine_u8(bits,bits)));
                wins -= vaddvq_s8(vreinterpretq_s8_u8(winners));
            }
        }
        for (; j < m && wins < top; ++j) {
            const int score = dot(j,x,y);
            if (!used(s,j) && score-truth > -(order[j]<t)) {
                if constexpr (remember) old[u][wins] = j;
                ++wins;
            }
        }
        r.pairs += j;
        return wins < top;
    }
    void step(float* x, const float* p, const float* q) {
        float gap = 0.f;
        for (int k = 0; k < dim; ++k) gap += x[k]*(p[k]-q[k]);
        const float z = std::exp(-std::fabs(gap));
        const float g = (gap > 0.f ? z : 1.f)/(1.f+z);
        for (int k = 0; k < dim; ++k)
            x[k] += rate*(g*(p[k]-q[k])-.001f*x[k]);
    }
public:
    Online(const float* table, int movies, int users, const int32_t* targets,
           const int32_t* popular, float lr, int mode)
        : n(users), m(movies), groups((m+15)/16), rate(lr), policy(mode),
          eager(mode == Dirty || mode == EagerWitness), lifo(mode == Stack || mode == Recent),
          witness(mode == Witness || mode == EagerWitness || mode == Recent),
          user(n*dim,0.f), item(table,table+dim*m), codes(m*dim),
          order(m), position(m), seen(static_cast<std::size_t>(groups)*n),
          target(n), status(n), old(witness ? n : 0) {
        if (!std::isfinite(lr) || lr < 0) throw std::invalid_argument("Invalid learning rate");
        std::vector<uint8_t> present(m);
        for (int j = 0; j < m; ++j) {
            const int id = popular[j];
            if (id<0 || id>=m || present[id]) throw std::invalid_argument("Invalid item order");
            present[id] = 1;
            position[id] = j;
            order[j] = id;
            const auto* p = table+dim*id;
            vst1q_s8(codes.data()+dim*j,quant_bytes(p));
            vst1q_s8(codes.data()+dim*j+16,quant_bytes(p+16));
        }
        for (int u = 0; u < n; ++u) {
            if (targets[u]<0 || targets[u]>=m) throw std::invalid_argument("Invalid target movie");
            target[u] = targets[u];
            // Zero embeddings tie everywhere. No interactions are excluded yet.
            status[u] = target[u] < top;
            known += status[u];
            if (witness && !status[u])
                for (int j = 0; j < top; ++j) old[u][j] = position[j];
        }
    }

    void advance(const int32_t* events, int count) {
        for (int i = 0; i < count; ++i, events += 6) {
            const int u = events[0], p = events[1];
            if (u<0 || u>=n || p<0 || p>=m || p==target[u])
                throw std::invalid_argument("Invalid event or held-out positive");
            for (int k=2; k<6; ++k)
                if (events[k]<0 || events[k]>=m || events[k]==p)
                    throw std::invalid_argument("Invalid negative movie");
            if (policy!=Census && policy!=Rescan && status[u]>=0) {
                pending.push_back(u);
                known -= status[u];
                status[u] = -1-status[u];
            }
            const int j = position[p];
            mask(u)[j>>4] |= 1u<<(j&15);
            for (int k=2; k<6; ++k)
                step(user.data()+dim*u,item.data()+dim*p,item.data()+dim*events[k]);
        }
    }

    void check(int goal, OnlineResult& r) {
        r = {};
        if (policy == Census || policy == Rescan) {
            int hits = 0;
            for (int u=0; u<n; ++u) {
                hits += hit<false>(u,r);
                if (policy == Rescan && (hits>=goal || hits+n-u-1<goal)) break;
            }
            r.passed = hits>=goal;
            r.hits = r.rows==n ? hits : -1;
            return;
        }
        auto upper = [&]() { return known+static_cast<int>(pending.size()); };
        const int reserve = policy==Reserve && upper()>=goal ? 32 : 0;
        while (!pending.empty() && (eager || (known<goal && upper()+reserve>=goal))) {
            const int u = lifo ? pending.back() : pending.front();
            if (lifo) pending.pop_back();
            else pending.pop_front();
            status[u] = witness ? hit<true>(u,r) : hit<false>(u,r);
            known += status[u];
        }
        r.passed = known>=goal;
        r.hits = pending.empty() ? known : -1;
        if (!r.passed) r.slack = goal-1-upper();
    }
};
} // namespace sl
extern "C" {
const char* fit_items(float* table, int users, int movies, unsigned seed, float rate,
                      const int32_t* stream, int n) {
    return sl::checked([&] {
        sl::BPR b(users,movies,seed,rate);
        b.train(stream,n);
        std::copy(b.item.begin(),b.item.end(),table);
    });
}
const char* online_create(sl::Online** out, const float* table, int movies, int users,
                          const int32_t* targets, const int32_t* order, float rate, int mode) {
    return sl::checked([&] { *out = new sl::Online(table,movies,users,targets,order,rate,mode); });
}
void online_destroy(sl::Online* p) { delete p; }
const char* online_advance(sl::Online* p, const int32_t* events, int count) {
    return sl::checked([&] { p->advance(events,count); });
}
const char* online_check(sl::Online* p, int goal, sl::OnlineResult* r) {
    return sl::checked([&] { p->check(goal,*r); });
}
}
