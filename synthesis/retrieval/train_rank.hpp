#ifndef SECONDLOOK_TRAIN_RANK_HPP
#define SECONDLOOK_TRAIN_RANK_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <vector>

namespace sl {

// Pairwise matrix factorization. No biases or global updates. An untouched
// user/movie pair retains exactly its old score after any number of steps.
class BPR {
public:
    static constexpr int width = 32;
    std::vector<float> user;
    std::vector<float> item;

    BPR(int users, int items, unsigned seed, float rate)
        : user(size(users)), item(size(items)), rate_(rate) {
        if (!std::isfinite(rate) || rate < 0.0f) {
            throw std::invalid_argument("Invalid BPR learning rate");
        }
        // Uniform midpoint grid on +/- sqrt(3) * 0.1. No implementation-
        // dependent standard-library distribution or normal transform.
        std::mt19937 rng(seed);
        for (auto* matrix : {&user, &item}) {
            for (float& x : *matrix) {
                const float center = static_cast<float>(rng() >> 9) - 4194303.5f;
                x = center * (0.17320508075688773f / 4194304.0f);
            }
        }
    }

    void train(const std::int32_t* triples, int n) {
        if (n < 0 || (n != 0 && !triples)) {
            throw std::invalid_argument("Invalid BPR stream");
        }
        for (int t = 0; t < n; ++t, triples += 3) {
            const auto u = triples[0], i = triples[1], j = triples[2];
            if (static_cast<std::size_t>(u) >= user.size() / width ||
                static_cast<std::size_t>(i) >= item.size() / width ||
                static_cast<std::size_t>(j) >= item.size() / width || i == j) {
                throw std::out_of_range("Invalid BPR triple");
            }
            float* x = user.data() + static_cast<std::size_t>(u) * width;
            float* p = item.data() + static_cast<std::size_t>(i) * width;
            float* q = item.data() + static_cast<std::size_t>(j) * width;

            float gap = 0.0f;
            for (int k = 0; k < width; ++k) {
                gap += x[k] * (p[k] - q[k]);
            }
            // Numerically stable sigmoid(-gap).
            const float z = std::exp(-std::fabs(gap));
            const float g = (gap > 0.0f ? z : 1.0f) / (1.0f + z);
            constexpr float reg = 0.001f;
            for (int k = 0; k < width; ++k) {
                const float a = x[k], b = p[k], c = q[k];
                x[k] = a + rate_ * (g * (b - c) - reg * a);
                p[k] = b + rate_ * (g * a - reg * b);
                q[k] = c + rate_ * (-g * a - reg * c);
            }
        }
    }

private:
    static std::size_t size(int rows) {
        if (rows <= 0 || static_cast<std::size_t>(rows) > std::vector<float>().max_size() / width) {
            throw std::invalid_argument("Invalid BPR dimensions");
        }
        return static_cast<std::size_t>(rows) * width;
    }
    float rate_;
};

}  // namespace sl
#endif
