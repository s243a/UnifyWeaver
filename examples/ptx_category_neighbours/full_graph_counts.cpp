// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// The span of every category (descendants.py: distinct categories below it, a
// cycle's members counting none of each other) on a graph too large for one
// bitset each, and how close sketches come. See FULL_GRAPH_COUNTS.md.
// Built and run by full_graph_counts.py; prints one JSON object per line.
//
//   dense   every component with children has a row of bits, one per category
//           of the current block. Up the levels: OR the children's rows, count,
//           then add the component's own members. The next block reuses the rows.
//   mixed   a component with at most LIST categories below it keeps them as a
//           sorted list, which is its exact count. Only the others get rows.
//
// HyperLogLog goes through the same rows, a block being a range of registers.

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using std::string;
using std::vector;
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

static double now() { return omp_get_wtime(); }
[[noreturn]] static void die(const string &why) { fprintf(stderr, "%s\n", why.c_str()); exit(2); }

struct Json {                                            // one line of output
    string s;
    explicit Json(const char *stage) { s = string("{\"stage\": \"") + stage + "\""; }
    Json &raw(const char *k, const string &v) { s += string(", \"") + k + "\": " + v; return *this; }
    Json &str(const char *k, const string &v) { return raw(k, "\"" + v + "\""); }
    Json &num(const char *k, double v) { char b[40]; snprintf(b, sizeof b, "%.6g", v); return raw(k, b); }
    Json &num(const char *k, u64 v) { return raw(k, std::to_string(v)); }
    Json &num(const char *k, u32 v) { return raw(k, std::to_string(v)); }
    Json &num(const char *k, int v) { return raw(k, std::to_string(v)); }
    template <class T> Json &list(const char *k, const vector<T> &v) {
        string t = "[";
        for (size_t i = 0; i < v.size(); i++) t += (i ? ", " : "") + std::to_string(v[i]);
        return raw(k, t + "]");
    }
    ~Json() { printf("%s}\n", s.c_str()); fflush(stdout); }
};

static u64 peak_kb() {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    u64 kb = 0;
    while (f && fgets(line, sizeof line, f)) if (sscanf(line, "VmHWM: %lu", &kb) == 1) break;
    if (f) fclose(f);
    return kb;
}

template <class T> struct Csr {                          // rows of items
    vector<u64> at{0};
    vector<T> item;
    const T *begin(u32 i) const { return item.data() + at[i]; }
    const T *end(u32 i) const { return item.data() + at[i + 1]; }
    u32 size(u32 i) const { return u32(at[i + 1] - at[i]); }
    void close() { at.push_back(item.size()); }
};

struct Links { u32 n = 0; vector<u32> child, parent; };  // 0-based IDs by first appearance, file order

static Links read(const char *path, u64 &bytes, u64 &repeated) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || !st.st_size) die(string(path) + ": cannot be read");
    bytes = st.st_size;
    const char *p = (const char *)mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0), *e = p + bytes;
    if (p == MAP_FAILED) die("mmap failed");
    const char *q = (const char *)memchr(p, '\n', bytes);
    string head(p, q ? q : e);
    if (!head.empty() && head.back() == '\r') head.pop_back();
    if (head != "child\tparent") die("the first line is not 'child<TAB>parent'");
    std::unordered_map<std::string_view, u32> ids;
    ids.reserve(bytes / 200);
    Links g;
    auto id = [&](const char *a, const char *b) {
        if (a == b) die("a line has an empty title");
        return ids.emplace(std::string_view(a, b - a), u32(ids.size())).first->second;
    };
    for (q = q ? q + 1 : e; q < e;) {
        const char *end = (const char *)memchr(q, '\n', e - q), *next;
        if (!end) end = e;
        next = end + 1;
        if (end > q && end[-1] == '\r') end--;
        const char *tab = (const char *)memchr(q, '\t', end - q);
        if (!tab || memchr(tab + 1, '\t', end - tab - 1)) die("a line is not two titles");
        g.child.push_back(id(q, tab));
        g.parent.push_back(id(tab + 1, end));
        q = next;
    }
    g.n = u32(ids.size());
    munmap((void *)p, bytes);
    close(fd);
    // each link once, the first kept
    Csr<u32> up;
    vector<u64> cnt(g.n + 1, 0);
    size_t m = g.child.size(), k = 0;
    for (u32 c : g.child) cnt[c + 1]++;
    for (u32 i = 0; i < g.n; i++) cnt[i + 1] += cnt[i];
    vector<u32> seen(m), used(g.n, 0);
    for (size_t i = 0; i < m; i++) {
        u32 c = g.child[i], pa = g.parent[i], *a = seen.data() + cnt[c];
        if (std::find(a, a + used[c], pa) != a + used[c]) continue;
        a[used[c]++] = pa;
        g.child[k] = c;
        g.parent[k++] = pa;
    }
    repeated = m - k;
    g.child.resize(k);
    g.parent.resize(k);
    return g;
}

static Csr<u32> group(u32 n, const vector<u32> &key, const vector<u32> &val) {   // in the order given
    Csr<u32> r;
    r.at.assign(n + 1, 0);
    for (u32 k : key) r.at[k + 1]++;
    for (u32 i = 0; i < n; i++) r.at[i + 1] += r.at[i];
    r.item.resize(val.size());
    vector<u64> w(r.at.begin(), r.at.end() - 1);
    for (size_t i = 0; i < key.size(); i++) r.item[w[key[i]]++] = val[i];
    return r;
}

// The condensed graph. Components are numbered as Tarjan closes them, children
// first; a category's column is its place in that order, so members of one
// component, and mostly what lies below it, are side by side.
struct Dag {
    u32 n = 0, comps = 0, levels = 0;
    vector<u32> comp, first, who, height;                // of a category; a component's first column; column -> category
    Csr<u32> kids;                                       // component -> child components, once each
    u32 members(u32 c) const { return first[c + 1] - first[c]; }
    bool leaf(u32 c) const { return kids.size(c) == 0; }
};

static Dag condense(const Links &g) {
    Dag d;
    u32 n = d.n = g.n;
    Csr<u32> down = group(n, g.parent, g.child);
    vector<u32> index(n, 0), low(n, 0), stack;
    vector<u8> on(n, 0);
    struct Frame { u32 v; u64 next; };
    vector<Frame> work;
    d.comp.assign(n, 0);
    d.who.reserve(n);
    u32 count = 0;
    auto enter = [&](u32 v) {
        index[v] = low[v] = ++count;
        stack.push_back(v);
        on[v] = 1;
        work.push_back({v, down.at[v]});
    };
    for (u32 root = 0; root < n; root++) {
        if (index[root]) continue;
        enter(root);
        while (!work.empty()) {
            u32 v = work.back().v;
            if (work.back().next < down.at[v + 1]) {
                u32 w = down.item[work.back().next++];
                if (!index[w]) enter(w);
                else if (on[w]) low[v] = std::min(low[v], index[w]);
                continue;
            }
            work.pop_back();
            if (!work.empty()) low[work.back().v] = std::min(low[work.back().v], low[v]);
            if (low[v] != index[v]) continue;
            d.first.push_back(u32(d.who.size()));
            for (u32 w = ~0u; w != v;) {
                w = stack.back();
                stack.pop_back();
                on[w] = 0;
                d.comp[w] = d.comps;
                d.who.push_back(w);
            }
            d.comps++;
        }
    }
    d.first.push_back(n);
    d.height.assign(d.comps, 0);
    vector<u32> mark(d.comps, ~0u);
    for (u32 c = 0; c < d.comps; c++) {
        for (u32 i = d.first[c]; i < d.first[c + 1]; i++)
            for (const u32 *w = down.begin(d.who[i]); w < down.end(d.who[i]); w++) {
                u32 k = d.comp[*w];
                if (k == c || mark[k] == c) continue;
                if (k > c) die("a child component comes after its parent");
                mark[k] = c;
                d.kids.item.push_back(k);
                d.height[c] = std::max(d.height[c], d.height[k] + 1);
            }
        d.kids.close();
        d.levels = std::max(d.levels, d.height[c] + 1);
    }
    return d;
}

// The components that get a row, level by level, and what reaches each from
// children without one: `seeds`, sorted columns.
struct Rows {
    vector<u32> comp, level{0};                          // row -> component; first row of each level
    Csr<u32> kids, seeds;                                // row -> child rows; row -> columns
    vector<u32> small;                                   // span of a component with no row
    u64 listed = 0;                                      // items held in lists
};

static Rows make_rows(const Dag &d, u32 list, int threads) {   // list = 0: dense
    Rows r;
    r.small.assign(d.comps, 0);
    vector<vector<u32>> below(d.comps), seed(d.comps);
    vector<u8> big(d.comps, 0);
    vector<u32> order, start(d.levels + 1, 0);
    for (u32 h : d.height) start[h + 1]++;
    for (u32 l = 0; l < d.levels; l++) start[l + 1] += start[l];
    order.resize(d.comps);
    { vector<u32> w(start.begin(), start.end() - 1); for (u32 c = 0; c < d.comps; c++) order[w[d.height[c]]++] = c; }
    for (u32 l = 1; l < d.levels; l++) {
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
        for (u32 i = start[l]; i < start[l + 1]; i++) {
            u32 c = order[i];
            vector<u32> a;
            bool row = !list;
            for (const u32 *k = d.kids.begin(c); k < d.kids.end(c); k++) {
                if (big[*k]) { row = true; continue; }
                a.insert(a.end(), below[*k].begin(), below[*k].end());
                for (u32 x = d.first[*k]; x < d.first[*k + 1]; x++) a.push_back(x);
            }
            std::sort(a.begin(), a.end());
            a.erase(std::unique(a.begin(), a.end()), a.end());
            a.shrink_to_fit();
            if (row || a.size() > list) { big[c] = 1; seed[c].swap(a); }
            else { r.small[c] = u32(a.size()); below[c].swap(a); }
        }
    }
    for (auto &b : below) { r.listed += b.size(); vector<u32>().swap(b); }
    vector<u32> row(d.comps, ~0u), h(d.comps, 0);        // levels among the rows alone
    u32 levels = 0;
    for (u32 c = 0; c < d.comps; c++) if (big[c]) {
        for (const u32 *k = d.kids.begin(c); k < d.kids.end(c); k++) if (big[*k]) h[c] = std::max(h[c], h[*k] + 1);
        levels = std::max(levels, h[c] + 1);
    }
    vector<u32> at(levels + 1, 0);
    for (u32 c = 0; c < d.comps; c++) if (big[c]) at[h[c] + 1]++;
    for (u32 l = 0; l < levels; l++) at[l + 1] += at[l];
    r.level = at;
    r.comp.resize(at[levels]);
    for (u32 c = 0; c < d.comps; c++) if (big[c]) { row[c] = at[h[c]]++; r.comp[row[c]] = c; }
    for (u32 c : r.comp) {
        for (const u32 *k = d.kids.begin(c); k < d.kids.end(c); k++) if (big[*k]) r.kids.item.push_back(row[*k]);
        r.kids.close();
        r.seeds.item.insert(r.seeds.item.end(), seed[c].begin(), seed[c].end());
        r.seeds.close();
        vector<u32>().swap(seed[c]);
    }
    return r;
}

struct Buffer {                                          // zeroed on first use, page aligned
    u8 *p;
    size_t bytes;
    explicit Buffer(size_t b) : bytes(b ? b : 1) {
        p = (u8 *)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) die("out of memory");
    }
    ~Buffer() { munmap(p, bytes); }
    Buffer(const Buffer &) = delete;
};

struct Sweep { vector<u32> span; u64 blocks = 0, ors = 0, most_ors = 0, active = 0, launches = 0, bytes = 0; };

// The span of every component. `skip` leaves out children whose row is empty.
static Sweep exact(const Dag &d, const Rows &r, u32 bits, int threads, bool skip = true) {
    Sweep out;
    out.span = r.small;
    u32 rows = u32(r.comp.size()), words = bits / 64;
    Buffer mem(out.bytes = u64(rows) * words * 8);
    u64 *bit = (u64 *)mem.p;
    vector<u8> any(rows, 0);
    vector<u64> next(r.seeds.at.begin(), r.seeds.at.end() - 1);
    out.blocks = (u64(d.n) + bits - 1) / bits;
    for (u64 b = 0; rows && b < out.blocks; b++) {
        u32 lo = u32(b * bits), hi = u32(std::min<u64>(d.n, u64(lo) + bits));
        u64 ors = 0;
        for (size_t l = 0; l + 1 < r.level.size(); l++) {
            u32 from = r.level[l], to = r.level[l + 1];
            u64 busy = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : ors, busy) num_threads(threads) if (to - from > 128)
            for (u32 i = from; i < to; i++) {
                u64 *mine = bit + u64(i) * words;
                bool full = false;
                for (const u32 *k = r.kids.begin(i); k < r.kids.end(i); k++) {
                    if (skip && !any[*k]) continue;
                    const u64 *his = bit + u64(*k) * words;
                    if (!full) memcpy(mine, his, words * 8);
                    else for (u32 w = 0; w < words; w++) mine[w] |= his[w];
                    full = true;
                    ors++;
                }
                u64 s = next[i], end = r.seeds.at[i + 1];
                bool seeded = s < end && r.seeds.item[s] < hi;
                u32 c = r.comp[i], own0 = std::max(lo, d.first[c]), own1 = std::min(hi, d.first[c + 1]);
                if (!full && (seeded || own0 < own1 || !skip)) { memset(mine, 0, words * 8); full = true; }
                any[i] = full;
                if (!full) continue;
                busy++;
                for (; s < end && r.seeds.item[s] < hi; s++) mine[(r.seeds.item[s] - lo) >> 6] |= 1ull << ((r.seeds.item[s] - lo) & 63);
                next[i] = s;
                u32 sum = 0;
                for (u32 w = 0; w < words; w++) sum += u32(__builtin_popcountll(mine[w]));
                out.span[c] += sum;                      // before its own members, so none of the cycle counts
                for (u32 x = own0; x < own1; x++) mine[(x - lo) >> 6] |= 1ull << ((x - lo) & 63);
            }
            out.active += busy;
            out.launches += busy > 0;
        }
        out.ors += ors;
        out.most_ors = std::max(out.most_ors, ors);
    }
    return out;
}

static u64 mix(u64 x) {                                  // splitmix64's finalizer: one to one, so no collisions
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static u64 hash(u32 v, u64 seed) { return mix(u64(v) + (seed + 1) * 0x9E3779B97F4A7C15ull); }

// HyperLogLog estimates per component; `regs` registers, `part` at a time.
// Sums are whole numbers of 2^-51, so the parts add up exactly.
static vector<double> hll(const Dag &d, const Rows &r, u32 regs, u32 part, u64 seed, int threads, u64 *check = nullptr) {
    const int top = 51, p = __builtin_ctz(regs);
    u32 rows = u32(r.comp.size());
    Buffer mem(u64(rows) * part);
    vector<u64> sum(rows, 0);
    vector<u32> zero(rows, 0);
    for (u32 b = 0; b < regs; b += part)
        for (size_t l = 0; l + 1 < r.level.size(); l++) {
            u32 from = r.level[l], to = r.level[l + 1];
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads) if (to - from > 128)
            for (u32 i = from; i < to; i++) {
                u8 *mine = mem.p + u64(i) * part;
                memset(mine, 0, part);
                for (const u32 *k = r.kids.begin(i); k < r.kids.end(i); k++) {
                    const u8 *his = mem.p + u64(*k) * part;
                    for (u32 w = 0; w < part; w++) mine[w] = mine[w] > his[w] ? mine[w] : his[w];
                }
                auto add = [&](u32 col) {
                    u64 h = hash(d.who[col], seed), rest = h << p;
                    u32 reg = u32(h >> (64 - p));
                    if (reg < b || reg >= b + part) return;
                    u8 rank = u8(std::min(top, rest ? __builtin_clzll(rest) + 1 : top));
                    if (rank > mine[reg - b]) mine[reg - b] = rank;
                };
                for (const u32 *s = r.seeds.begin(i); s < r.seeds.end(i); s++) add(*s);
                u64 t = 0;
                u32 z = 0;
                for (u32 w = 0; w < part; w++) { t += 1ull << (top - mine[w]); z += !mine[w]; }
                sum[i] += t;
                zero[i] += z;
                for (u32 x = d.first[r.comp[i]]; x < d.first[r.comp[i] + 1]; x++) add(x);
            }
        }
    vector<double> e(r.small.begin(), r.small.end());
    double m = regs, a = 0.7213 / (1 + 1.079 / m);
    if (check) *check = 0;
    for (u32 i = 0; i < rows; i++) {
        double x = a * m * m / (double(sum[i]) / double(1ull << top));
        if (x <= 2.5 * m && zero[i]) x = m * std::log(m / zero[i]);
        e[r.comp[i]] = x;
        if (check) *check = mix(*check ^ sum[i]) + zero[i];
    }
    return e;
}

// Bottom-k (KMV) estimates per component, exact below k.
static vector<double> kmv(const Dag &d, const Rows &r, u32 k, u64 seed, int threads) {
    vector<vector<u64>> keep(r.comp.size());
    vector<double> e(r.small.begin(), r.small.end());
    for (size_t l = 0; l + 1 < r.level.size(); l++) {
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
        for (u32 i = r.level[l]; i < r.level[l + 1]; i++) {
            vector<u64> a, b;
            for (const u32 *s = r.seeds.begin(i); s < r.seeds.end(i); s++) a.push_back(hash(d.who[*s], seed));
            std::sort(a.begin(), a.end());
            if (a.size() > k) a.resize(k);
            auto join = [&](const vector<u64> &o) {
                b.clear();
                std::set_union(a.begin(), a.end(), o.begin(), o.end(), std::back_inserter(b));
                if (b.size() > k) b.resize(k);
                a.swap(b);
            };
            for (const u32 *c = r.kids.begin(i); c < r.kids.end(i); c++) join(keep[*c]);
            u32 c = r.comp[i];
            e[c] = a.size() < k ? double(a.size()) : (k - 1) / (double(a[k - 1]) / 18446744073709551616.0);
            vector<u64> own;
            for (u32 x = d.first[c]; x < d.first[c + 1]; x++) own.push_back(hash(d.who[x], seed));
            std::sort(own.begin(), own.end());
            join(own);
            a.shrink_to_fit();
            keep[i].swap(a);
        }
    }
    return e;
}

// Which parent each category gets: 2 to cap children, the smallest order, the first link on a tie.
struct Choice { Csr<u32> up; vector<u32> size; u32 cap; };

template <class T> static vector<u32> pick(const Choice &c, u32 n, const Dag &d, const vector<T> &by) {
    vector<u32> got(n, ~0u);
    for (u32 x = 0; x < n; x++)
        for (const u32 *p = c.up.begin(x); p < c.up.end(x); p++)
            if (c.size[*p] >= 2 && c.size[*p] <= c.cap && (got[x] == ~0u || by[d.comp[*p]] < by[d.comp[got[x]]])) got[x] = *p;
    return got;
}

static void score(Json &j, const vector<u32> &want, const vector<u32> &got, const vector<u32> &span, const Dag &d) {
    u64 other = 0, tie = 0, larger = 0, zero = 0, over5 = 0, worst = 0;
    double most = 0;
    for (size_t x = 0; x < want.size(); x++) {
        if (want[x] == got[x]) continue;
        other++;
        u64 a = span[d.comp[want[x]]], b = span[d.comp[got[x]]];
        if (a == b) { tie++; continue; }
        larger++;
        worst = std::max(worst, b - a);
        if (!a) { zero++; continue; }                    // no ratio
        double q = double(b) / a - 1;
        most = std::max(most, q);
        over5 += q > 0.05;
    }
    j.num("other_pick", other).num("tied_with_the_right_one", tie).num("larger", larger).num("over_5_percent_larger", over5)
        .num("right_one_was_0", zero).num("most_larger_ratio", most).num("most_larger", worst);
}

static void walks(const Links &g, const Dag &d, const Rows &r, const vector<u32> &span, const Choice &ch, u32 random, int threads) {
    Csr<u32> down = group(g.n, g.parent, g.child);
    std::map<u32, string> todo;
    vector<u32> v(d.comps);
    auto rep = [&](u32 c) { return d.who[d.first[c]]; };
    for (u32 c = 0; c < d.comps; c++) if (d.members(c) > 1) todo.emplace(rep(c), "loop");
    for (u32 c = 0; c < d.comps; c++) v[c] = c;
    u32 top = std::min(random / 8, d.comps);
    std::partial_sort(v.begin(), v.begin() + top, v.end(), [&](u32 a, u32 b) { return span[a] > span[b]; });
    for (u32 i = 0; i < top; i++) todo.emplace(rep(v[i]), "largest");
    vector<u32> f(g.n);
    for (u32 i = 0; i < g.n; i++) f[i] = i;
    top = std::min(random / 8, g.n);
    std::partial_sort(f.begin(), f.begin() + top, f.end(), [&](u32 a, u32 b) { return ch.size[a] > ch.size[b]; });
    for (u32 i = 0; i < top; i++) todo.emplace(f[i], "most children");
    std::mt19937_64 rng(1);
    for (u32 i = 0; i < random; i++) todo.emplace(u32(rng() % g.n), "any");
    for (u32 i = 0; i < random && !r.comp.empty(); i++) todo.emplace(rep(r.comp[rng() % r.comp.size()]), "with a row");
    vector<std::pair<u32, string>> list(todo.begin(), todo.end());
    vector<u8> bad(list.size(), 0);
#pragma omp parallel num_threads(threads)
    {
        vector<u32> mark(g.n, 0), stack;
        vector<u32> found;
#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < list.size(); i++) {       // reached going down and not going up; no step shared with the counts
            u32 start = list[i].first, tag = u32(2 * i + 1);
            found.clear();
            stack.assign(1, start);
            mark[start] = tag;
            while (!stack.empty()) {
                u32 x = stack.back();
                stack.pop_back();
                found.push_back(x);
                for (const u32 *w = down.begin(x); w < down.end(x); w++) if (mark[*w] != tag) { mark[*w] = tag; stack.push_back(*w); }
            }
            u32 both = 0;
            stack.assign(1, start);
            mark[start] = tag + 1;
            // only what both walks reach is on a cycle with the start, and a way back to it stays inside the walk down
            while (!stack.empty()) {
                u32 x = stack.back();
                stack.pop_back();
                both++;
                for (const u32 *w = ch.up.begin(x); w < ch.up.end(x); w++) if (mark[*w] == tag) { mark[*w] = tag + 1; stack.push_back(*w); }
            }
            bad[i] = found.size() - both != span[d.comp[start]];
        }
    }
    std::map<string, u64> n, wrong;
    for (size_t i = 0; i < list.size(); i++) { n[list[i].second]++; wrong[list[i].second] += bad[i]; }
    u64 all = 0;
    for (auto &k : n) { Json("walks").str("which", k.first).num("checked", k.second).num("wrong", wrong[k.first]); all += wrong[k.first]; }
    if (all) die("a count differs from its walk");
}

int main(int argc, char **argv) {
    std::map<string, string> o{{"cap", "32"}, {"list", "512"}, {"bits", "4096,8192,16384"}, {"threads", "0"}, {"reps", "5"},
                               {"seeds", "5"}, {"regs", "4096"}, {"part", "1024"}, {"k", "512"}, {"walks", "400"},
                               {"max-rows-gb", "3"}, {"soft-seconds", "600"}, {"counts", ""}, {"estimates", ""}};
    if (argc < 2) die("usage: full_graph_counts GRAPH.tsv [--name value ..]");
    for (int i = 2; i + 1 < argc; i += 2) {
        string k = argv[i][0] == '-' ? argv[i] + 2 : "";
        if (!o.count(k)) die("unknown option " + string(argv[i]));
        o[k] = argv[i + 1];
    }
    auto I = [&](const char *k) { return u32(std::stoul(o[k])); };
    vector<u32> widths;
    for (size_t a = 0; a < o["bits"].size();) {
        size_t b = o["bits"].find(',', a);
        if (b == string::npos) b = o["bits"].size();
        widths.push_back(u32(std::stoul(o["bits"].substr(a, b - a))));
        if (!widths.back() || widths.back() % 64) die("bits must be a multiple of 64");
        a = b + 1;
    }
    u32 regs = I("regs"), part = I("part"), list = I("list"), k = I("k");
    if (!regs || regs & (regs - 1) || regs > 4096 || !part || regs % part || k < 2) die("bad sketch size");
    double begun = now(), rows_gb = std::stod(o["max-rows-gb"]), soft = std::stod(o["soft-seconds"]);
    int T = I("threads") ? int(I("threads")) : omp_get_num_procs();   // the processors this process may use
    auto fits = [&](const Rows &r, u32 bits) { return double(r.comp.size()) * bits / 8 / 1e9 <= rows_gb; };

    double t = now();
    u64 bytes, repeated;
    Links g = read(argv[1], bytes, repeated);
    u64 self = 0;
    for (size_t i = 0; i < g.child.size(); i++) self += g.child[i] == g.parent[i];
    Json("read").num("seconds", now() - t).num("bytes", bytes).num("categories", g.n).num("links", u64(g.child.size()))
        .num("repeated_links", repeated).num("links_to_itself", self);
    if (!g.n) die("no links");

    t = now();
    Dag d = condense(g);
    double prep = now() - t;
    {
        vector<u32> width(d.levels, 0);
        u64 loops = 0, in = 0, largest = 0, most = 0, leaves = 0, tail = 0;
        for (u32 c = 0; c < d.comps; c++) {
            width[d.height[c]]++;
            if (d.members(c) > 1) { loops++; in += d.members(c); largest = std::max<u64>(largest, d.members(c)); }
            most = std::max<u64>(most, d.kids.size(c));
            leaves += d.leaf(c);
            for (const u32 *x = d.kids.begin(c); x < d.kids.end(c); x++) tail += d.leaf(*x);
        }
        Json("graph").num("seconds", prep).num("components", d.comps).num("links", u64(d.kids.item.size())).num("links_to_a_leaf", tail)
            .num("leaves", leaves).num("levels", d.levels).num("loops", loops).num("categories_in_loops", in)
            .num("largest_loop", largest).num("most_child_components", most).list("components_by_level", width);
    }
    Choice ch{group(g.n, g.child, g.parent), vector<u32>(g.n, 0), I("cap")};
    for (u32 p : g.parent) ch.size[p]++;

    // ---- the counts, both ways, before anything is timed at length
    u32 bits = widths[widths.size() / 2];
    Rows mixed = make_rows(d, list, T), dense = make_rows(d, 0, T);
    auto shape = [&](const char *name, const Rows &r) {
        Json("rows").str("method", name).num("rows", u64(r.comp.size())).num("levels", u64(r.level.size() - 1))
            .num("links_between_rows", u64(r.kids.item.size())).num("seeds", u64(r.seeds.item.size())).num("listed", r.listed)
            .list("first_row_of_level", r.level);
    };
    shape("mixed", mixed);
    shape("dense", dense);
    if (!fits(mixed, bits)) die("the rows would be over --max-rows-gb");
    vector<u32> span = exact(d, mixed, bits, T).span;
    u32 narrow = bits;                                   // the widest of the widths that fits, at most the middle one
    for (u32 b : widths) if (!fits(dense, narrow) && b < narrow) narrow = b;
    if (fits(dense, narrow)) {
        u64 bad = 0;
        vector<u32> two = exact(d, dense, narrow, T).span;
        for (u32 c = 0; c < d.comps; c++) bad += two[c] != span[c];
        Json("dense_against_mixed").str("complete", "yes").num("bits", narrow).num("components", d.comps).num("wrong", bad);
        if (bad) die("the two ways of counting differ");
    } else Json("dense_against_mixed").str("complete", "no").str("why", "rows over --max-rows-gb at every width");
    walks(g, d, mixed, span, ch, I("walks"), T);
    if (!o["counts"].empty()) {
        FILE *f = fopen(o["counts"].c_str(), "wbx");
        if (!f) die("the counts file exists or cannot be written");
        vector<u32> by(g.n);
        for (u32 v = 0; v < g.n; v++) by[v] = span[d.comp[v]];
        if (fwrite(by.data(), 4, g.n, f) != g.n || fclose(f)) die("the counts could not be written");
    }
    {
        u64 sum = 0, le = 0, inner = 0, eligible = 0, small = 0;
        u32 most = 0;
        for (u32 v = 0; v < g.n; v++) {
            u32 s = span[d.comp[v]];
            sum += s;
            most = std::max(most, s);
            inner += ch.size[v] > 0;
            le += ch.size[v] > 0 && s <= list;
            if (ch.size[v] >= 2 && ch.size[v] <= ch.cap) { eligible++; small += s <= list; }
        }
        Json("spans").num("sum", sum).num("largest", most).num("with_children", inner).num("with_children_and_up_to_list", le)
            .num("eligible_parents", eligible).num("eligible_and_up_to_list", small);
    }

    // ---- picks: by children against by span, then each sketch against the spans
    vector<u32> right = pick(ch, g.n, d, span);
    {
        u64 any = 0, several = 0, other = 0, same_span = 0;
        for (u32 x = 0; x < g.n; x++) {
            u32 least = ~0u, count = 0, p1 = ~0u;
            for (const u32 *p = ch.up.begin(x); p < ch.up.end(x); p++)
                if (ch.size[*p] >= 2 && ch.size[*p] <= ch.cap) { count++; if (ch.size[*p] < least) { least = ch.size[*p]; p1 = *p; } }
            any += count > 0;
            several += count > 1;
            if (p1 != right[x]) { other++; same_span += span[d.comp[p1]] == span[d.comp[right[x]]]; }
        }
        Json("picks_by_children").num("with_an_eligible_parent", any).num("with_several", several).num("other_pick", other)
            .num("tied_spans", same_span);
    }
    auto sketch = [&](const char *name, u64 seed, double seconds, const vector<double> &e) {
        double sq = 0;
        u64 big = 0;
        for (u32 c = 0; c < d.comps; c++) if (span[c] > 2 * k) { double q = e[c] / span[c] - 1; sq += q * q; big++; }
        Json j("sketch");
        j.str("method", name).num("seed", seed).num("merge_seconds", seconds).num("large_components", big)
            .num("rms_error_on_large", big ? std::sqrt(sq / big) : 0);
        score(j, right, pick(ch, g.n, d, e), span, d);
        if (seed || o["estimates"].empty()) return;      // of the first seed, for the tests: one double per category
        FILE *f = fopen((o["estimates"] + "." + name).c_str(), "wbx");
        if (!f) die("an estimates file exists or cannot be written");
        for (u32 v = 0; v < g.n; v++) fwrite(&e[d.comp[v]], 8, 1, f);
        fclose(f);
    };
    bool room = double(dense.comp.size()) * part / 1e9 <= rows_gb;
    for (u32 s = 0; s < I("seeds"); s++) {
        u64 a = 0, b = 0;
        vector<double> e;
        if (room) { t = now(); e = hll(d, dense, regs, part, s, T, s ? nullptr : &a); sketch("hll", s, now() - t, e); }
        if (room && !s && part > 1) {                    // the parts of a sketch add up to the same sketch
            vector<double> h = hll(d, dense, regs, part / 2, s, T, &b);
            Json("hll_parts").num("registers_at_a_time", part).num("against", part / 2).str("same_sums", a == b && h == e ? "yes" : "no");
            if (a != b || h != e) die("the parts of a sketch don't add up to it");
        }
        t = now(); e = hll(d, mixed, regs, part, s, T); sketch("lists_then_hll", s, now() - t, e);
        t = now(); e = kmv(d, dense, k, s, T); sketch("kmv", s, now() - t, e);
    }

    // ---- times: from the links as numbers to every span, all of it each time
    auto timed = [&](u32 lists, u32 b, int threads, bool skip, const char *what) {
        double t0 = now();
        Dag dd = condense(g);
        double t1 = now();
        Rows r = make_rows(dd, lists, threads);
        double t2 = now();
        Sweep s = exact(dd, r, b, threads, skip);
        double t3 = now();
        if (s.span != span) die("a timed run gave other counts");
        Json("time").str("what", what).str("method", lists ? "mixed" : "dense").num("bits", b).num("threads", threads).str("skip_empty", skip ? "yes" : "no")
            .num("seconds", t3 - t0).num("condense", t1 - t0).num("rows", t2 - t1).num("sweep", t3 - t2).num("blocks", s.blocks)
            .num("row_bytes", s.bytes).num("ors", s.ors).num("most_ors_in_a_block", s.most_ors).num("active_rows", s.active).num("launches", s.launches);
        return t3 - t0;
    };
    auto late = [&](const char *what) {
        if (now() - begun < soft) return false;
        Json("left_out").str("what", what).str("why", "past --soft-seconds");
        return true;
    };
    double best[2] = {1e300, 1e300};
    u32 at[2] = {bits, bits}, reps = I("reps");
    for (int m = 1; m >= 0; m--)                         // one run a width, only to choose the width
        for (u32 b : widths) {
            if (!fits(m ? mixed : dense, b)) { Json("left_out").str("what", m ? "mixed width" : "dense width").num("bits", b).str("why", "rows over --max-rows-gb"); continue; }
            if (late(m ? "mixed width" : "dense width")) continue;
            double x = timed(m ? list : 0, b, T, true, "one run to choose a width");
            if (x < best[m]) { best[m] = x; at[m] = b; }
        }
    dense = Rows();
    mixed = Rows();
    vector<int> threads{T};
    for (int th : {4, 1}) if (th < T) threads.push_back(th);
    for (int m = 1; m >= 0; m--)                         // the chosen width of each method, `reps` times; the faster one at fewer threads too
        for (int th : threads)
            for (u32 i = 0; i < reps && best[m] < 1e300 && (th == T || best[m] <= best[!m]); i++)
                if (!late(((m ? "mixed repeat, threads " : "dense repeat, threads ") + std::to_string(th)).c_str())) timed(m ? list : 0, at[m], th, true, "repeated");
    for (const char *name : {"lists_then_hll", "kmv", "hll"})   // each sketch from the links on, the first seed
        for (u32 i = 0; i < reps; i++) {
            if (!room && !strcmp(name, "hll")) { if (!i) Json("left_out").str("what", name).str("why", "rows over --max-rows-gb"); continue; }
            if (late(name)) continue;
            double t0 = now();
            Dag dd = condense(g);
            double t1 = now();
            Rows r = make_rows(dd, strcmp(name, "lists_then_hll") ? 0 : list, T);
            double t2 = now();
            vector<double> e = strcmp(name, "kmv") ? hll(dd, r, regs, part, 0, T) : kmv(dd, r, k, 0, T);
            double t3 = now();
            Json("sketch_time").str("method", name).num("threads", T).num("seconds", t3 - t0).num("condense", t1 - t0).num("rows", t2 - t1).num("merge", t3 - t2);
        }
    if (best[0] < 1e300 && !late("no skipping")) timed(0, at[0], T, false, "one run without skipping");
    Json("done").num("seconds", now() - begun).num("peak_kb", peak_kb()).num("threads", T);
}
