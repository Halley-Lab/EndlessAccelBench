// Jacobi-PCG written as ordinary CG on S A S, with S = diag(A)^(-1/2).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

using Field = std::vector<double>;

// Independent partial sums allow vectorization under strict FP flags.
double dot(const double* x, const double* y, int n) {
    std::array<double, 8> sums{};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; ++j) sums[j] += x[i + j] * y[i + j];
    double result = std::accumulate(sums.begin(), sums.end(), 0.0);
    for (; i < n; ++i) result += x[i] * y[i];
    return result;
}

double harmonic(double a, double b) {
    return 2.0 * a * b / (a + b);
}

struct Stencil {
    const int nx, plane, size;
    Field east, north, up, scale;

    Stencil(int x, int y, int z, const Field& ah, const Field& az, const Field& c)
        : nx(x), plane(x * y), size(plane * z),
          east(size + 1), north(size + nx), up(size + plane), scale(size) {
        // Index each face by the higher cell. Zero weights prevent wraparound.
        for (int i = 0; i < size; ++i) {
            int col = i % nx, row = (i / nx) % y;
            if (col + 1 < nx) east[i + 1] = harmonic(ah[i], ah[i + 1]);
            if (row + 1 < y) north[i + nx] = harmonic(ah[i], ah[i + nx]);
            if (i + plane < size) up[i + plane] = harmonic(az[i], az[i + plane]);
            int walls = (col == 0) + (col + 1 == nx) + (row == 0) + (row + 1 == y);
            double diag = c[i] + 2 * walls * ah[i] + east[i] + east[i + 1]
                        + north[i] + north[i + nx] + up[i] + up[i + plane];
            scale[i] = 1.0 / std::sqrt(diag);
        }
        // Absorb both diagonal factors once. The new diagonal is one.
        for (int i = 1; i < size; ++i) east[i] *= scale[i] * scale[i - 1];
        for (int i = nx; i < size; ++i) north[i] *= scale[i] * scale[i - nx];
        for (int i = plane; i < size; ++i) up[i] *= scale[i] * scale[i - plane];
    }

    // p has one zero plane on each side for the branch-free stencil.
    void apply(const double* p, double* q) const {
        for (int i = 0; i < size; ++i) {
            q[i] = p[i]
                 - (east[i] * p[i - 1] + east[i + 1] * p[i + 1])
                 - (north[i] * p[i - nx] + north[i + nx] * p[i + nx])
                 - (up[i] * p[i - plane] + up[i + plane] * p[i + plane]);
        }
    }
};

bool solve(const Stencil& a, const Field& f, double* u) {
    double peak = 0.0;
    for (double v : f) peak = std::max(peak, std::abs(v));
    if (peak == 0.0) return true;

    const int n = a.size;
    Field direction(n + 2 * a.plane), r(n), q(n);
    double* p = direction.data() + a.plane;
    double norm2 = 0.0;
    for (int i = 0; i < n; ++i) {
        const double rhs = f[i] / peak;
        norm2 += rhs * rhs;
        p[i] = r[i] = rhs * a.scale[i];
    }

    double rho = dot(p, p, n);
    double target = 0.81e-18 * rho;
    for (int step = 0; step < 30000; ++step) {
        a.apply(p, q.data());
        const double alpha = rho / dot(p, q.data(), n);
        for (int i = 0; i < n; ++i) {
            u[i] += alpha * p[i];
            r[i] -= alpha * q[i];
        }
        const double next = dot(r.data(), r.data(), n);
        if (next > target) {
            const double beta = next / rho;
            for (int i = 0; i < n; ++i) p[i] = r[i] + beta * p[i];
            rho = next;
            continue;
        }

        // Check the unpreconditioned residual and restart if needed.
        a.apply(u, q.data());
        double largest = 0.0, sum = 0.0;
        for (int i = 0; i < n; ++i) {
            p[i] = r[i] = (f[i] / peak) * a.scale[i] - q[i];
            const double res = r[i] / a.scale[i];
            sum += res * res;
            largest = std::max(largest, std::abs(res));
        }
        if (sum <= 0.96e-18 * norm2 && largest <= 9.8e-9) {
            for (int i = 0; i < n; ++i) u[i] *= a.scale[i] * peak;
            return true;
        }
        rho = dot(p, p, n);
        target *= 0.25;
    }
    return false;
}

int main() {
    std::uint32_t cases;
    if (std::fread(&cases, 4, 1, stdin) != 1) return 1;
    for (std::uint32_t k = 0; k < cases; ++k) {
        std::uint64_t bytes;
        std::uint32_t dims[3];
        if (std::fread(&bytes, 8, 1, stdin) != 1 || std::fread(dims, 4, 3, stdin) != 3)
            return 1;
        for (auto d : dims) if (d == 0 || d > 256) return 1;
        const int nx = dims[0], ny = dims[1], nz = dims[2], n = nx * ny * nz;
        if (bytes != 12 + 32ULL * n) return 1;
        Field ah(n), az(n), c(n), f(n);
        for (Field* v : {&ah, &az, &c, &f})
            if (std::fread(v->data(), 8, n, stdin) != v->size()) return 1;
        Stencil a(nx, ny, nz, ah, az, c);
        Field pressure(a.size + 2 * a.plane);
        double* u = pressure.data() + a.plane;
        if (!solve(a, f, u)) return 2;
        const std::uint64_t length = 8ULL * n;
        if (std::fwrite(&length, 8, 1, stdout) != 1 ||
            std::fwrite(u, 8, n, stdout) != f.size()) return 1;
    }
}
