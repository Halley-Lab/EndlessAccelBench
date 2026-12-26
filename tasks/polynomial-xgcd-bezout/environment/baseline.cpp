// Classical extended Euclid over F_p[x]. Coefficients are stored in ascending order.
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace {
using Word = uint32_t;
using Wide = uint64_t;
using Poly = std::vector<Word>;
constexpr Word P = 998244353;

struct Answer {
    Poly g, u, v, s, t;
};

Word mul(Word x, Word y) {
    return Wide(x) * y % P;
}

Word inverse(Word x) {
    Word y = 1;
    for (Word e = P - 2; e; e >>= 1) {
        if (e & 1) y = mul(y, x);
        x = mul(x, x);
    }
    return y;
}

// Only the two quotient coefficients are scaled by R = 2^32. The inner loop
// reduces their combined product once and keeps every entry in [0, 2p).
Word scaled(Word x) {
    return (Wide(x) << 32) % P;
}

Word accumulate(Word x, Wide product) {
    constexpr Word neg_inv = P - 2;
    static_assert(P * neg_inv == UINT32_MAX);
    const Word correction = Word(product) * neg_inv;
    // product < 4p^2 < Rp, so the corrected sum fits and the quotient is < 2p.
    const Word sum = x + Word((product + Wide(correction) * P) >> 32);
    return sum >= 2 * P ? sum - 2 * P : sum;
}

// Add x^offset * (lo + hi*x) * b to a. One sweep covers the usual linear quotient.
void update(Poly& a, const Poly& b, size_t offset, Word lo, Word hi) {
    const size_t n = b.size();
    if (!n) return;
    const size_t end = offset + n + (hi != 0);
    if (a.size() < end) a.resize(end);
    Word* dst = a.data() + offset;
    dst[0] = accumulate(dst[0], Wide(lo) * b[0]);
    for (size_t i = 1; i < n; ++i) {
        dst[i] = accumulate(dst[i], Wide(lo) * b[i] + Wide(hi) * b[i - 1]);
    }
    if (hi) dst[n] = accumulate(dst[n], Wide(hi) * b[n - 1]);
}

struct Row {
    Poly r, s, t;  // r = s*A + t*B
};

void reduce(Row& a, const Row& b) {
    const Word neg_recip = P - inverse(b.r.back());
    const size_t m = b.r.size() - 1;
    const Word next = m ? b.r[m - 1] : 0;
    while (a.r.size() > m) {
        size_t shift = a.r.size() - 1 - m;
        Word hi = 0;
        if (shift) {
            hi = mul(a.r.back(), neg_recip);
            --shift;
        }
        const Word lo = mul(a.r[m + shift] + mul(next, hi), neg_recip);
        const Word k0 = scaled(lo), k1 = scaled(hi);
        update(a.r, b.r, shift, k0, k1);
        update(a.s, b.s, shift, k0, k1);
        update(a.t, b.t, shift, k0, k1);
        while (!a.r.empty() && (a.r.back() == 0 || a.r.back() == P)) a.r.pop_back();
    }
}

void scale(Poly& a, Word c) {
    for (Word& x : a) x = mul(x, c);
}

Answer solve(Poly A, Poly B) {
    Row a{std::move(A), {1}, {}}, b{std::move(B), {}, {1}};
    bool odd = false;
    while (!b.r.empty()) {
        reduce(a, b);
        std::swap(a, b);
        odd = !odd;
    }

    // The two rows now give (lambda*G, 0). Invert the unimodular
    // transformation to read both cofactors directly from the zero row.
    const Word lambda = a.r.back() % P;
    const Word inv = inverse(lambda);
    scale(a.r, inv);
    scale(a.s, inv);
    scale(a.t, inv);
    scale(b.t, odd ? P - lambda : lambda);
    scale(b.s, odd ? lambda : P - lambda);
    return {std::move(a.r), std::move(b.t), std::move(b.s), std::move(a.s), std::move(a.t)};
}

bool read_poly(Poly& a) {
    return std::fread(a.data(), sizeof(Word), a.size(), stdin) == a.size();
}

bool write_poly(const Poly& a) {
    return a.empty() || std::fwrite(a.data(), sizeof(Word), a.size(), stdout) == a.size();
}
}  // namespace

// Little-endian Harbor batch protocol.
int main() {
    Word count;
    if (std::fread(&count, 4, 1, stdin) != 1) return 1;
    for (Word i = 0; i < count; ++i) {
        Wide bytes;
        Word n, m;
        if (std::fread(&bytes, 8, 1, stdin) != 1 || std::fread(&n, 4, 1, stdin) != 1 ||
            std::fread(&m, 4, 1, stdin) != 1 || n > 65535 || m >= n ||
            bytes != 4 * (Wide(n) + m + 4)) return 1;
        Poly a(n + 1), b(m + 1);
        if (!read_poly(a) || !read_poly(b)) return 1;
        Answer ans = solve(std::move(a), std::move(b));
        const Word d = Word(ans.g.size() - 1);
        if (d > m || ans.s.size() > m - d || ans.t.size() > n - d) return 2;
        ans.s.resize(m - d);
        ans.t.resize(n - d);
        const Wide length = 4 * (1 + ans.g.size() + ans.u.size() + ans.v.size() +
                                 ans.s.size() + ans.t.size());
        if (std::fwrite(&length, 8, 1, stdout) != 1 || std::fwrite(&d, 4, 1, stdout) != 1 ||
            !write_poly(ans.g) || !write_poly(ans.u) || !write_poly(ans.v) ||
            !write_poly(ans.s) || !write_poly(ans.t)) return 2;
    }
    return std::fflush(stdout) == 0 ? 0 : 2;
}
