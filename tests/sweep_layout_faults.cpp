// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// sweep_layout.cpp under sanitizers (tests/test_sweep_layout.py builds this): random
// graphs, sizes at the edges, links outside, and every allocation failing in turn.

#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>

static long fail_at = -1;                            // the allocation that fails, or none
static long made_so_far = 0;

static void *get(std::size_t size) {
    if (fail_at >= 0 && made_so_far++ == fail_at) throw std::bad_alloc();
    if (void *p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void *operator new(std::size_t size) { return get(size); }
void *operator new[](std::size_t size) { return get(size); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

#include SOURCE

static void need(bool so, const char *what) {
    if (so) return;
    std::printf("failed: %s\n", what);
    std::exit(1);
}

struct Taken {
    vector<u32> comp, size, column, row, level, first_row, push_at, push, seed_row, seed_col;
    vector<u8> cyclic;
};

// Everything that the library does with one graph. The first status that isn't 0 ends it.
// With `wanted`, only those nodes have a column.
static int32_t all_of_it(u32 n, const vector<u32> &a, const vector<u32> &b, u32 slices, Taken &t, const vector<u32> *wanted = nullptr) {
    void *made = nullptr;
    u64 z[6], l[3];
    double seconds[4];
    const u32 columns = wanted ? u32(wanted->size()) : n;
    int32_t s = sweep_make(n, a.size(), a.data(), b.data(), wanted != nullptr, columns, wanted ? wanted->data() : nullptr, &made, z, seconds);
    need((s == OK) == (made != nullptr), "a handle without a result");
    if (s) return s;
    long keep = fail_at;                             // the caller's own arrays aren't what is tested
    fail_at = -1;
    t.comp.assign(n, 7); t.column.assign(n, 7); t.size.assign(z[0], 7); t.cyclic.assign(z[0], 7); t.row.assign(z[0], 7);
    t.level.assign(z[1], 7); t.push_at.assign(z[1] + 1, 7); t.first_row.assign(z[2], 7); t.push.assign(z[3], 7);
    t.seed_row.assign(z[4], 7); t.seed_col.assign(z[4], 7);
    auto take = [&](const u64 *room) {
        return sweep_take(made, room, t.comp.data(), t.size.data(), t.cyclic.data(), t.column.data(), t.row.data(), t.level.data(),
                          t.first_row.data(), t.push_at.data(), t.push.data(), t.seed_row.data(), t.seed_col.data());
    };
    u64 room[6] = {n, z[0], z[1], z[2], z[3], z[4]};
    for (u64 &x : room) {                            // one less than there is: refused, and nothing written
        x--;
        need(take(room) == BAD_INPUT, "too little room");
        x++;
    }
    need(take(room) == OK, "the arrays");
    sweep_free(made);
    vector<u32> at(size_t(n) + 1), to(a.size());
    const u32 rows = u32(z[1]);
    fail_at = keep;
    s = sweep_check(columns, rows, t.level.data(), t.push_at.data(), z[3], t.push.data(), z[4], t.seed_row.data(), t.seed_col.data(),
                    n, t.column.data());
    if (s) return s;
    const u64 width = u64(256) * slices, all = (columns + width - 1) / width;
    for (u64 from = 0; from < all; from += 64) {
        s = sweep_lists(columns, rows, t.level.data(), t.push_at.data(), z[3], t.push.data(), z[4], t.seed_row.data(),
                        t.seed_col.data(), slices, from, &made, l);
        need((s == OK) == (made != nullptr), "a handle without lists");
        if (s) return s;
        fail_at = -1;
        vector<u64> rows_at(l[0] + 1), cuts_at(l[0] + 1);
        vector<u32> list(l[1]), cuts(l[2]);
        for (u64 &x : l) {
            x--;
            need(sweep_lists_take(made, l, rows_at.data(), list.data(), cuts_at.data(), cuts.data()) == BAD_INPUT, "too little room");
            x++;
        }
        need(sweep_lists_take(made, l, rows_at.data(), list.data(), cuts_at.data(), cuts.data()) == OK, "the lists");
        sweep_lists_free(made);
        fail_at = keep;
        u64 group = 0;
        s = sweep_check_lists(columns, rows, t.level.data(), t.push_at.data(), z[3], t.push.data(), z[4], t.seed_row.data(),
                              t.seed_col.data(), slices, from, l[0], rows_at.data(), l[1], list.data(), cuts_at.data(), l[2],
                              cuts.data(), &group);
        if (s) return s;
    }
    return sweep_group(n, a.size(), a.data(), b.data(), at.data(), to.data());
}

// Any word of any array that a call goes by set to anything: refused or right, and never a step
// outside an array, which the sanitizer would stop. How many were refused.
static int damaged(u32 n, const Taken &good, std::mt19937 &rng, int times) {
    int refused = 0;
    for (int i = 0; i < times; i++) {
        Taken t = good;
        vector<u32> *arrays[] = {&t.level, &t.push_at, &t.push, &t.seed_row, &t.seed_col};
        vector<u32> &x = *arrays[i % 5];
        if (x.empty()) continue;
        const u32 values[] = {0, 0xFFFFFFFFu, 0x80000000u, u32(t.level.size()), u32(t.push.size()), n, x[rng() % x.size()] + 1};
        x[rng() % x.size()] = values[rng() % 7];
        const u32 rows = u32(t.level.size());
        void *made = nullptr;
        u64 l[3], group = 0;
        int32_t s = sweep_check(n, rows, t.level.data(), t.push_at.data(), t.push.size(), t.push.data(), t.seed_row.size(),
                                t.seed_row.data(), t.seed_col.data(), n, t.column.data());
        int32_t u = sweep_lists(n, rows, t.level.data(), t.push_at.data(), t.push.size(), t.push.data(), t.seed_row.size(),
                                t.seed_row.data(), t.seed_col.data(), 1, 0, &made, l);
        need(s == u && (u == OK) == (made != nullptr), "the lists were made of what the check refuses");
        sweep_lists_free(made);
        need(sweep_lists(n, rows, good.level.data(), good.push_at.data(), good.push.size(), good.push.data(), good.seed_row.size(),
                         good.seed_row.data(), good.seed_col.data(), 1, 0, &made, l) == OK, "the lists");
        vector<u64> rows_at(l[0] + 1), cuts_at(l[0] + 1);
        vector<u32> list(l[1]), cuts(l[2]);
        sweep_lists_take(made, l, rows_at.data(), list.data(), cuts_at.data(), cuts.data());
        sweep_lists_free(made);
        auto look = [&](const Taken &k) {
            return sweep_check_lists(n, rows, k.level.data(), k.push_at.data(), k.push.size(), k.push.data(), k.seed_row.size(),
                                     k.seed_row.data(), k.seed_col.data(), 1, 0, l[0], rows_at.data(), l[1], list.data(),
                                     cuts_at.data(), l[2], cuts.data(), &group);
        };
        need(look(good) == OK && (s == OK || look(t) == s), "lists checked by what the check refuses");
        refused += s != OK;
        if (i % 2) rows_at[rng() % rows_at.size()] = rng() % 3 ? rng() % (l[1] + 2) : ~u64(0);
        else cuts_at[rng() % cuts_at.size()] = rng() % 3 ? rng() % (l[2] + 2) : ~u64(0);
        look(good);
        if (!list.empty()) list[rng() % list.size()] = values[rng() % 7];
        look(good);
        if (!cuts.empty()) cuts[rng() % cuts.size()] = values[rng() % 7];
        look(good);
    }
    return refused;
}

// Rows with gaps and room, lists in place of some, and a search from a few nodes.
struct Table {
    u32 n;
    vector<i64> at, used;
    vector<u32> to, other, other_to, start;
    vector<u64> other_at{0};
};

static Table table(u32 n, std::mt19937 &rng) {
    Table t;
    t.n = n;
    for (u32 x = 0; x < n; x++) {
        t.at.push_back(i64(t.to.size()));
        t.used.push_back(rng() % 4);
        for (i64 i = 0; i < t.used[x]; i++) t.to.push_back(rng() % 4 ? rng() % n : NONE);
        for (u32 i = rng() % 3; i; i--) t.to.push_back(NONE);
        if (rng() % 8) continue;
        t.other.push_back(x);
        for (u32 i = rng() % 4; i; i--) t.other_to.push_back(rng() % n);
        t.other_at.push_back(t.other_to.size());
    }
    for (u32 i = n ? rng() % 4 : 0; i; i--) t.start.push_back(rng() % n);
    return t;
}

static int32_t search(const Table &t, u64 most, u64 *work) {
    void *made = nullptr;
    u64 z[2];
    int32_t s = sweep_reach(t.n, t.at.data(), t.used.data(), t.to.size(), t.to.data(), t.other.size(), t.other.data(), t.other_at.data(),
                            t.other_to.size(), t.other_to.data(), t.start.size(), t.start.data(), most, 1, &made, z, work);
    need((s == OK) == (made != nullptr), "a handle without a search");
    if (s) return s;
    long keep = fail_at;
    fail_at = -1;
    vector<u32> nodes(z[0]), of(z[1]), to(z[1]);
    for (u64 &x : z) {
        x--;
        need(sweep_reach_take(made, z, nodes.data(), of.data(), to.data()) == BAD_INPUT, "too little room");
        x++;
    }
    need(sweep_reach_take(made, z, nodes.data(), of.data(), to.data()) == OK, "what was found");
    sweep_reach_free(made);
    for (u64 i = 0; i < z[0]; i++) need(nodes[i] < t.n && (!i || nodes[i] > nodes[i - 1]), "nodes in order");
    for (u64 i = 0; i < z[1]; i++) need(of[i] < z[0] && to[i] < z[0], "links among the nodes");
    fail_at = keep;
    return OK;
}

// Any word of a table set to anything: refused, or a search that is right for it.
static int damaged_table(const Table &good, std::mt19937 &rng, int times) {
    int refused = 0;
    u64 work;
    const i64 values[] = {-1, i64(good.to.size()), i64(1) << 62, i64(good.n), 0xFFFFFFFE, INT64_MIN, INT64_MAX, 0};
    for (int i = 0; i < times; i++) {
        Table t = good;
        const i64 v = values[rng() % 8];
        auto put = [&](auto &x) { if (!x.empty()) x[rng() % x.size()] = typename std::decay<decltype(x[0])>::type(v); };
        switch (i % 7) {
            case 0: put(t.at); break;
            case 1: put(t.used); break;
            case 2: put(t.to); break;
            case 3: put(t.other); break;
            case 4: put(t.other_to); break;
            case 5: put(t.other_at); break;
            default: put(t.start);
        }
        int32_t s = search(t, ~u64(0), &work);
        need(s == OK || s == BAD_INPUT, "a damaged table");
        refused += s != OK;
    }
    return refused;
}

int main() {
    std::mt19937 rng(1);
    auto below = [&](u32 k) { return u32(rng() % k); };
    auto graph = [&](u32 n, size_t links, vector<u32> &a, vector<u32> &b) {
        a.clear();
        b.clear();
        for (size_t i = 0; i < links; i++) {
            u32 x = below(n), y = below(n);
            if (below(20)) { if (x < y) std::swap(x, y); }
            a.push_back(x);
            b.push_back(y);
        }
    };
    vector<u32> a, b;
    int graphs = 0, failures = 0, refused = 0;
    for (u32 n : {0u, 1u, 2u, 255u, 256u, 257u, 16383u, 16384u, 16385u, 40000u})
        for (size_t links : {size_t(0), size_t(1), size_t(n), size_t(3) * n}) {
            graph(n ? n : 1, n ? links : 0, a, b);
            for (u32 slices : {1u, 3u, 64u, 0xFFFFFFFFu}) {
                Taken t;
                need(all_of_it(n, a, b, slices, t) == OK, "a graph");
                graphs++;
            }
        }
    for (int i = 0; i < 3000; i++) {
        u32 n = 1 + below(60);
        graph(n, below(3 * n + 1), a, b);
        Taken t;
        need(all_of_it(n, a, b, 1 + below(3), t) == OK, "a small graph");
        graphs++;
        if (i % 10 == 0) refused += damaged(n, t, rng, 20);
        vector<u32> some;
        for (u32 x = 0; x < n; x++) if (below(2)) some.push_back(x);
        std::shuffle(some.begin(), some.end(), rng);
        need(all_of_it(n, a, b, 1, t, &some) == OK, "a graph with some columns");
        some.push_back(some.empty() ? n : some[0]);
        need(all_of_it(n, a, b, 1, t, &some) == BAD_INPUT, "wanted twice, or outside");
        Table rows = table(n, rng);
        u64 work = 0, again = 0;
        need(search(rows, ~u64(0), &work) == OK && search(rows, work, &again) == OK && work == again, "a search");
        need(!work || search(rows, work - 1, &again) == TOO_WIDE, "a search that is too wide");
        if (i % 10 == 0) refused += damaged_table(rows, rng, 21);
    }
    vector<u32> chain_a, chain_b;                    // as deep as it is long: no recursion
    for (u32 i = 1; i < 200000; i++) { chain_a.push_back(i); chain_b.push_back(i - 1); }
    { Taken t; need(all_of_it(200000, chain_a, chain_b, 64, t) == OK, "a chain"); }
    chain_a.push_back(0);
    chain_b.push_back(199999);
    { Taken t; need(all_of_it(200000, chain_a, chain_b, 64, t) == OK && t.size.size() == 1, "a long loop"); }

    void *made = &rng;
    u64 z[6];
    double seconds[4];
    u32 far = 5, zero = 0, out[8];
    need(sweep_make(5, 1, &far, &zero, 0, 0, nullptr, &made, z, seconds) == BAD_INPUT && !made, "a node outside");
    need(sweep_make(5, 1, &zero, &far, 0, 0, nullptr, &made, z, seconds) == BAD_INPUT && !made, "a next outside");
    need(sweep_make(0, 1, &zero, &zero, 0, 0, nullptr, &made, z, seconds) == BAD_INPUT && !made, "a link and no node");
    need(sweep_make(0xFFFFFFFFu, 0, nullptr, nullptr, 0, 0, nullptr, &made, z, seconds) == BAD_INPUT && !made, "too many nodes");
    need(sweep_make(5, ~u64(0), &zero, &zero, 0, 0, nullptr, &made, z, seconds) == BAD_INPUT && !made, "too many links");
    need(sweep_group(5, 1, &far, &zero, out, out) == BAD_INPUT, "a key outside");
    const u32 both[] = {1, 0}, one[] = {NONE, 0}, same[] = {0, 0};      // columns of two nodes, no rows
    auto columns = [&](u32 many, const u32 *of) { return sweep_check(many, 0, nullptr, &zero, 0, nullptr, 0, nullptr, nullptr, 2, of); };
    need(columns(2, both) == OK && columns(1, one) == OK, "columns as they should be");
    need(columns(2, one) == BROKEN + 5 && columns(1, both) == BROKEN + 5 && columns(2, same) == BROKEN + 5, "columns that aren't");

    graph(900, 2000, a, b);
    { Taken t; need(all_of_it(900, a, b, 1, t) == OK, "a graph"); refused += damaged(900, t, rng, 2000); }

    graph(300, 700, a, b);                           // the first allocation fails, then the second, ...
    vector<u32> some;
    for (u32 x = 0; x < 300; x += 3) some.push_back(x);
    const Table rows = table(300, rng);
    for (long k = 0;; k++) {
        Taken t;
        u64 work;
        made_so_far = 0;
        fail_at = k;
        int32_t s = all_of_it(300, a, b, 1, t, &some);
        if (s == OK) s = search(rows, ~u64(0), &work);
        fail_at = -1;
        if (s == OK) break;
        need(s == NO_MEMORY, "a failed allocation is out of memory");
        failures++;
    }
    std::printf("%d graphs, %d failed allocations, %d damaged\n", graphs, failures, refused);
    return 0;
}
