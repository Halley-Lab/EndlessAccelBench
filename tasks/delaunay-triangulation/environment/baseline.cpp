// Incremental Bowyer-Watson with a packed circumdisk filter and an explicit hull.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using Wide = __int128;

struct Point {
    int32_t x, y;
};

struct Triangle {
    uint32_t a, b, c;
};

static_assert(sizeof(Point) == 8 && sizeof(Triangle) == 12);

int64_t orient(Point a, Point b, Point c) {
    return int64_t(b.x - a.x) * (c.y - a.y) - int64_t(b.y - a.y) * (c.x - a.x);
}

bool inside_circle(Point a, Point b, Point c, Point d) {
    const int64_t ax = a.x - d.x, ay = a.y - d.y;
    const int64_t bx = b.x - d.x, by = b.y - d.y;
    const int64_t cx = c.x - d.x, cy = c.y - d.y;
    return Wide(ax * ax + ay * ay) * (bx * cy - by * cx)
         + Wide(bx * bx + by * by) * (cx * ay - cy * ax)
         + Wide(cx * cx + cy * cy) * (ax * by - ay * bx) > 0;
}

// Map [-2^29, 2^29) monotonically into 16-bit cells. All bounds are
// conservative. Only the exact determinant can declare a conflict.
constexpr int offset = 1 << 29;
constexpr int cell = 1 << 14;
constexpr int width = 16;

uint16_t clip(Wide numerator, Wide denominator) {
    if (numerator <= 0) return 0;
    if (numerator >= 65535 * denominator) return 65535;
    return uint16_t(numerator / denominator);
}

struct Boxes {
    uint16_t left[width], right[width], bottom[width], top[width];

    void set(int k, Point a, Point b, Point c) {
        const int64_t bx = b.x - a.x, by = b.y - a.y;
        const int64_t cx = c.x - a.x, cy = c.y - a.y;
        const int64_t b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
        const Wide den = 2 * orient(a, b, c);
        // The circumcenter is a + (u,v)/den. Bound the length of (u,v)
        // by max(|u|,|v|) + min(|u|,|v|)/2, rounding outward.
        const Wide u = Wide(b2) * cy - Wide(c2) * by;
        const Wide v = Wide(c2) * bx - Wide(b2) * cx;
        const Wide x = (a.x + offset) * den + u;
        const Wide y = (a.y + offset) * den + v;
        const Wide s = u < 0 ? -u : u, t = v < 0 ? -v : v;
        const Wide radius = std::max(s, t) + (std::min(s, t) + 1) / 2;
        left[k] = clip(x - radius, cell * den);
        right[k] = clip(x + radius, cell * den);
        bottom[k] = clip(y - radius, cell * den);
        top[k] = clip(y + radius, cell * den);
    }

    // Test a whole block before visiting individual candidate faces.
    bool candidates(uint16_t x, uint16_t y, uint16_t* found) const {
        uint16_t any = 0;
        for (int k = 0; k < width; ++k) {
            found[k] = (left[k] <= x) & (x <= right[k]) &
                       (bottom[k] <= y) & (y <= top[k]);
            any |= found[k];
        }
        return any != 0;
    }
};

class Mesh {
    const std::vector<Point>& points;
    std::vector<Boxes> boxes;
    std::vector<int> conflicts;
    std::vector<uint32_t> hull, next_hull;

    // Bucket cavity edges by their smaller endpoint. Within a bucket
    // the larger endpoint alone identifies a pair of cancelling edges.
    struct Edge {
        uint32_t a, b;
        int next;
    };
    std::vector<Edge> edges;
    std::vector<int> first;
    std::vector<uint32_t> touched;
    std::vector<uint8_t> parity;

    void edge(uint32_t a, uint32_t b) {
        const auto key = std::min(a, b);
        if (first[key] < 0) touched.push_back(key);
        edges.push_back({a, b, first[key]});
        first[key] = int(edges.size()) - 1;
    }

    void add(uint32_t a, uint32_t b, uint32_t c) {
        const size_t i = faces.size();
        faces.push_back({a, b, c});
        boxes[i / width].set(i % width, points[a], points[b], points[c]);
    }

    void remove_conflicts(Point p) {
        const uint16_t x = (p.x + offset) / cell, y = (p.y + offset) / cell;
        conflicts.clear();
        for (size_t start = 0; start < faces.size(); start += width) {
            uint16_t found[width];
            if (!boxes[start / width].candidates(x, y, found)) continue;
            for (int k = 0; k < width; ++k) {
                if (!found[k]) continue;
                const size_t i = start + k;
                if (i >= faces.size()) break;
                const Triangle t = faces[i];
                if (inside_circle(points[t.a], points[t.b], points[t.c], p))
                    conflicts.push_back(int(i));
            }
        }
        // Swap-delete in descending index order to keep the scan dense.
        for (auto it = conflicts.rbegin(); it != conflicts.rend(); ++it) {
            const int i = *it, j = int(faces.size()) - 1;
            const Triangle t = faces[i];
            edge(t.a, t.b);
            edge(t.b, t.c);
            edge(t.c, t.a);
            faces[i] = faces[j];
            faces.pop_back();
            Boxes& dst = boxes[i / width];
            const Boxes& src = boxes[j / width];
            dst.left[i % width] = src.left[j % width];
            dst.right[i % width] = src.right[j % width];
            dst.bottom[i % width] = src.bottom[j % width];
            dst.top[i % width] = src.top[j % width];
        }
    }

    void extend_hull(uint32_t p) {
        // A visible hull segment bounds an exterior conflict. Its reversed
        // edge cancels the finite conflict there, if any. No supertriangle.
        next_hull.clear();
        bool prev = orient(points[hull.back()], points[hull.front()], points[p]) < 0;
        for (size_t i = 0; i < hull.size(); ++i) {
            const uint32_t a = hull[i], b = hull[i + 1 == hull.size() ? 0 : i + 1];
            const bool visible = orient(points[a], points[b], points[p]) < 0;
            if (!prev || !visible) next_hull.push_back(a);
            if (!prev && visible) next_hull.push_back(p);
            if (visible) edge(b, a);
            prev = visible;
        }
        hull.swap(next_hull);
    }

public:
    std::vector<Triangle> faces;

    explicit Mesh(const std::vector<Point>& pts)
        : points(pts), boxes((2 * pts.size() + width - 1) / width),
          hull{0, 1, 2}, first(pts.size(), -1), parity(pts.size()) {
        faces.reserve(2 * pts.size());
        if (orient(pts[0], pts[1], pts[2]) < 0) std::swap(hull[1], hull[2]);
        add(0, hull[1], hull[2]);
    }

    void insert(uint32_t p) {
        edges.clear();
        touched.clear();
        remove_conflicts(points[p]);
        extend_hull(p);
        for (uint32_t u : touched) {
            for (int i = first[u]; i >= 0; i = edges[i].next) {
                const auto& e = edges[i];
                parity[std::max(e.a, e.b)] ^= 1;
            }
            for (int i = first[u]; i >= 0; i = edges[i].next) {
                const auto& e = edges[i];
                const auto v = std::max(e.a, e.b);
                if (parity[v]) add(e.a, e.b, p);
                parity[v] = 0;
            }
            first[u] = -1;
        }
    }
};
}  // namespace

// Harbor batch protocol on a little-endian host.
int main() {
    uint32_t count;
    if (std::fread(&count, 4, 1, stdin) != 1) return 1;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t bytes;
        uint32_t n;
        if (std::fread(&bytes, 8, 1, stdin) != 1 || std::fread(&n, 4, 1, stdin) != 1 ||
            n < 3 || n > 65535 || bytes != 4 + 8 * n) return 1;
        std::vector<Point> points(n);
        if (std::fread(points.data(), sizeof(Point), n, stdin) != n) return 1;
        Mesh mesh(points);
        for (uint32_t p = 3; p < n; ++p) mesh.insert(p);
        bytes = mesh.faces.size() * sizeof(Triangle);
        if (std::fwrite(&bytes, 8, 1, stdout) != 1 ||
            std::fwrite(mesh.faces.data(), 1, bytes, stdout) != bytes) return 2;
    }
    return std::fflush(stdout) == 0 ? 0 : 2;
}
