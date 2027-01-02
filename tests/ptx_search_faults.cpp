// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// ptx_search.cpp as it is printed for a plan, under sanitizers (tests/test_ptx_search.py builds
// this): random rows with gaps and lists in place of some, every allocation failing in turn,
// and every limit of work. Whatever ends a call, its scratch is empty afterwards.

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <thread>

static std::atomic<long> fail_at{-1}, made_so_far{0};        // the allocation that fails, or none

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

struct Table {
    u32 n;
    vector<i64> at, used;
    vector<u32> to, other, other_to;
    vector<u64> other_at;
};
#define OF(t) t.n, t.at.data(), t.used.data(), t.to.size(), t.to.data(), t.other.size(), t.other.data(), t.other_at.data(), \
              t.other_to.size(), t.other_to.data()

constexpr u64 LOTS = u64(1) << 40;

static Table some(std::mt19937 &rng, u32 n, bool lists) {
    Table t{n, {}, {}, {}, {}, {}, {0}};
    for (u32 x = 0; x < n; x++) {
        t.at.push_back(i64(t.to.size()));
        t.used.push_back(rng() % 4);
        for (i64 i = 0; i < t.used[x] + 1; i++) t.to.push_back(rng() % 5 ? rng() % n : NONE);
        if (lists && rng() % 4 == 0) {
            t.other.push_back(x);
            for (u32 i = rng() % 3; i; i--) t.other_to.push_back(rng() % n);
            t.other_at.push_back(t.other_to.size());
        }
    }
    return t;
}

static vector<vector<i64>> take(void *made, const u64 *sizes) {
    vector<u32> nodes(sizes[0]);
    vector<i64> much(sizes[1]);
    vector<u64> words(sizes[2]);
    u64 room[3] = {sizes[0], sizes[1], sizes[2]};
    for (u64 &x : room) {
        x++;
        need(search_take(made, room, nodes.data(), much.data(), words.data()) == BAD_INPUT, "another room");
        x--;
    }
    need(search_take(made, room, nodes.data(), much.data(), words.data()) == OK, "the answer");
    search_free(made);
    return {{nodes.begin(), nodes.end()}, much, {words.begin(), words.end()}};
}

// f(&made, sizes, work): right once, then with each allocation failing, then the same again
template <class F> static long each_failing(void *scratch, F f) {
    void *made = nullptr;
    u64 sizes[3], work = 0;
    need(f(&made, sizes, &work, ~u64(0) >> 2) == OK, "a search");
    const auto want = take(made, sizes);
    const u64 whole = work;
    long k = 0;
    for (;; k++) {
        made_so_far = 0;
        fail_at = k;
        const int32_t status = f(&made, sizes, &work, ~u64(0) >> 2);
        fail_at = -1;
        need(search_clean(scratch), "a scratch that isn't empty");
        if (status == OK) break;
        need(status == NO_MEMORY && made == nullptr, "another status than no memory");
    }
    need(take(made, sizes) == want, "another answer after that");
    for (u64 most : {u64(0), whole / 2, whole - (whole > 0)}) {
        if (most >= whole) continue;
        need(f(&made, sizes, &work, most) == TOO_WIDE && !made && search_clean(scratch), "a limit of work");
    }
    need(f(&made, sizes, &work, whole) == OK, "just enough work");
    search_free(made);
    return k;
}

int main() {
    std::mt19937 rng(7);
    long failed = 0;
    for (int round = 0; round < 60; round++) {
        const u32 n = round % 12 == 11 ? 400 : 1 + rng() % 40;
        const Table a = some(rng, n, false), b = some(rng, n, true);
        vector<u32> cols;
        for (u32 x = 0; x < n; x++) if (rng() % (round % 2 ? 2 : 9) == 0 || (x + 1 == n && cols.empty())) cols.push_back(x);
        void *scratch = nullptr;
        need(search_open(n, &scratch) == OK, "a scratch");
        failed += each_failing(scratch, [&](void **m, u64 *z, u64 *w, u64 most) {
            return search_set(scratch, OF(b), cols.size(), cols.data(), ~u64(0), most, LOTS, m, z, w); });
        failed += each_failing(scratch, [&](void **m, u64 *z, u64 *w, u64 most) {
            return search_bits(scratch, OF(a), cols.size(), cols.data(), most, LOTS, m, z, w); });
        failed += each_failing(scratch, [&](void **m, u64 *z, u64 *w, u64 most) {
            return search_change(scratch, OF(a), OF(b), cols.size(), cols.data(), most, LOTS, m, z, w); });
        vector<u32> table[4];
        for (auto &t : table) for (size_t i = 0; i < cols.size(); i++) t.push_back(rng() % 4 + (&t - table) % 2);
        const u32 twice[3] = {n - 1, 0, n - 1};
        auto again = [&](void **m, u64 *z, u64 *w, u64 most, u64 nodes) {
            return search_again(scratch, OF(b), cols.size(), cols.data(), table[0].data(), table[1].data(), table[2].data(),
                                table[3].data(), 3, twice, nodes, most, LOTS, m, z, w); };
        failed += each_failing(scratch, [&](void **m, u64 *z, u64 *w, u64 most) { return again(m, z, w, most, LOTS); });
        void *none = nullptr;
        u64 sizes[3], work = 0;
        need(again(&none, sizes, &work, LOTS, 0) == TOO_MANY && !none && search_clean(scratch), "a limit of nodes");
        search_close(scratch);
    }
    // one call at a time: while another has the scratch, every one is refused, and nobody looks into it
    {
        const Table t = some(rng, 300, false);
        const u32 cols[3] = {3, 50, 200};
        void *scratch = nullptr, *made = nullptr;
        u64 sizes[3], work = 0;
        need(search_open(300, &scratch) == OK, "a scratch");
        {
            Turn held(*static_cast<Scratch *>(scratch));
            need(held.mine && !search_clean(scratch), "a look at a scratch in use");
            need(search_set(scratch, OF(t), 3, cols, LOTS, LOTS, LOTS, &made, sizes, &work) == IN_USE && !made, "a second call");
            need(search_bits(scratch, OF(t), 3, cols, LOTS, LOTS, &made, sizes, &work) == IN_USE && !made, "a second call");
            need(search_change(scratch, OF(t), OF(t), 3, cols, LOTS, LOTS, &made, sizes, &work) == IN_USE && !made, "a second call");
        }
        need(search_clean(scratch), "a scratch that was let go");
        std::thread other([&]() { for (int i = 0; i < 300; i++) search_clean(scratch); });
        for (int i = 0; i < 300; i++) {
            const int32_t s = search_bits(scratch, OF(t), 3, cols, LOTS, LOTS, &made, sizes, &work);
            need(s == OK || (s == IN_USE && !made), "a search beside one who looks");
            search_free(made);
        }
        other.join();
        need(search_bits(scratch, OF(t), 3, cols, LOTS, 3 * 28, &made, sizes, &work) == NO_ROOM && !made && search_clean(scratch),
             "a scratch without room");
        search_close(scratch);
    }
    // the sweep and the pick, whose threads share the failures
    for (int round = 0; round < 12; round++) {
        const u32 n = 900, rows = 300;
        vector<u32> level(rows), push_at{0}, push, seed_row, seed_col, counts(rows), want(rows);
        for (u32 r = 0; r < rows; r++) level[r] = r / 30;
        for (u32 r = 0; r < rows; r++) {
            for (u32 i = rng() % 3; i && level[r] < 9; i--) push.push_back((level[r] + 1) * 30 + rng() % (rows - (level[r] + 1) * 30));
            push_at.push_back(u32(push.size()));
        }
        for (u32 c = 0; c < n; c++) for (u32 i = rng() % 3; i; i--) { seed_col.push_back(c); seed_row.push_back(rng() % rows); }
        auto sweep = [&](u32 threads, vector<u32> &out, u64 bytes = LOTS) {
            return search_sweep(n, rows, level.data(), push_at.data(), push.size(), push.data(), seed_row.size(), seed_row.data(),
                                seed_col.data(), threads, bytes, out.data());
        };
        need(sweep(1, want) == OK && sweep(4, counts) == OK && counts == want, "a sweep on some threads");
        const u64 lane = rows * 68 + 40;             // what one thread has: 8 words and a count for a row, and a bit
        need(sweep(2, counts, 2 * lane) == OK && counts == want, "just enough room");
        made_so_far = 0;
        fail_at = 1 << 30;
        need(sweep(2, counts, 2 * lane - 1) == NO_ROOM && made_so_far == 0, "too little room, said before anything is made");
        fail_at = -1;
        Table t = some(rng, n, false);
        const vector<u32> at(t.at.begin(), t.at.end()), used(t.used.begin(), t.used.end()), degree(n, 5);
        vector<u32> spans(n), picks(n), other(n);
        for (u32 &x : spans) x = rng() % 50;
        auto pick = [&](u32 threads, vector<u32> &out) {
            return search_pick(n, at.data(), used.data(), t.to.size(), t.to.data(), degree.data(), spans.data(), n, nullptr, threads, out.data());
        };
        need(pick(1, picks) == OK && pick(4, other) == OK && picks == other, "a pick on some threads");
        vector<u32> who, few;
        for (u32 x = n; x--;) if (rng() % 3 == 0) who.push_back(x);
        few.resize(who.size());
        auto pick_few = [&](u64 many, const u32 *of) {
            return search_pick(n, at.data(), used.data(), t.to.size(), t.to.data(), degree.data(), spans.data(), many, of, 3, few.data()); };
        need(pick_few(who.size(), who.data()) == OK && pick_few(0, who.data()) == OK, "a pick for some");
        for (size_t i = 0; i < who.size(); i++) need(few[i] == picks[who[i]], "another answer for some");
        need(pick_few(who.size(), nullptr) == BAD_INPUT && pick_few(u64(n) + 1, who.data()) == BAD_INPUT, "another number of them");
        who[0] = n;
        need(pick_few(who.size(), who.data()) == BAD_INPUT, "a node outside");
        for (long k = 0; k < 24; k++) {
            made_so_far = 0;
            fail_at = k;
            const int32_t s = sweep(3, counts), p = pick(3, other);
            fail_at = -1;
            need((s == OK && counts == want) || s == NO_MEMORY, "a sweep without memory");
            need((p == OK && other == picks) || p == NO_MEMORY, "a pick without memory");
            failed += s != OK;
        }
        t.to[0] = n;
        seed_row[0] = rows;
        need(t.used[0] == 0 || pick(2, other) == BAD_TABLE, "a link outside");
        need(sweep(2, counts) == BROKEN + 4, "a seed outside");
    }
    std::printf("right, and %ld failures taken\n", failed);
}
