// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// The searches of an update, the sweep and the pick on the processor, around loop bodies that
// ptx_search.py prints from Prolog's ops: one goes where a line says `//@ name`. Without
// them this does nothing, and it isn't compiled alone: it goes behind sweep_layout.cpp, whose
// boundary it keeps (fixed-width numbers, a status, no exception, every index looked at first).

#include <atomic>
#include <thread>
#include <utility>

namespace {
enum More : int32_t { TOO_MANY = 6, IN_USE = 7, BAD_TABLE = 8, NO_ROOM = 9 };    // BAD_TABLE: a row or link that can't be

u32 popc(u64 x) { return u32(__builtin_popcountll(x)); }

template <int W> struct Bits {
    u64 w[W] = {};
    bool any() const { for (u64 x : w) if (x) return true; return false; }
    u32 popc() const { u32 n = 0; for (u64 x : w) n += ::popc(x); return n; }
};

// What a search works in. It belongs to one engine, for one call at a time. Between two calls every
// slot is NONE and the lists are empty. Whoever has the handle sees to it that no call is running, or begins,
// when it is closed: `busy` keeps two calls apart, and can't do more, as it goes with the rest.
struct Scratch {
    u32 n;
    vector<u32> slot;                                // a node's place among those touched
    vector<u32> touched, front, next;
    vector<u64> words;                               // W of `seen` and W of `fresh` for each place
    u64 most_bytes = ~u64(0);                        // that these lists may take, for the call that is running
    std::atomic<bool> busy{false};
    explicit Scratch(u32 n_) : n(n_), slot(n_, NONE) {}
};

struct Turn {                                        // one call's use of it
    Scratch &s;
    bool mine;
    explicit Turn(Scratch &s_) : s(s_), mine(!s_.busy.exchange(true)) {}
    ~Turn() { if (mine) s.busy.store(false); }
};

// One closure, with W words of columns for each node. Whatever ends it, the scratch is as it was.
template <int W> struct Search {
    const Links &g;
    Scratch &s;
    const u64 most, most_nodes;
    const u64 room = s.most_bytes / (3 * (16 * W + 12));     // nodes: a list that grows is there three times over at most
    u64 done = 0;
    int32_t bad = OK;

    Search(const Links &g_, Scratch &s_, u64 most_, u64 nodes = ~u64(0)) : g(g_), s(s_), most(most_), most_nodes(nodes) {}
    ~Search() {
        for (u32 x : s.touched) s.slot[x] = NONE;
        for (auto *v : {&s.touched, &s.front, &s.next}) v->clear();
        s.words.clear();
    }
    Search(const Search &) = delete;

    bool stop(int32_t why) { bad = why; return false; }

    bool give(u32 p, const Bits<W> &v) {             // v goes to p
        u32 k = s.slot[p];
        if (k == NONE) {
            if (s.touched.size() >= most_nodes) return stop(TOO_MANY);
            if (s.touched.size() >= room) return stop(NO_ROOM);
            k = u32(s.touched.size());
            s.words.resize(s.words.size() + 2 * W, 0);
            s.touched.push_back(p);
            s.slot[p] = k;                           // last, so that a node with a slot is a touched one
        }
        u64 *seen = &s.words[size_t(k) * 2 * W], *fresh = seen + W, any = 0, had = 0;
        for (int i = 0; i < W; i++) {
            const u64 f = v.w[i] & ~seen[i];
            any |= f;
            had |= fresh[i];
            seen[i] |= f;
            fresh[i] |= f;
        }
        if (any && !had) s.next.push_back(p);
        return true;
    }
    Bits<W> take(u32 x) {                            // what it hasn't passed on
        Bits<W> v;
        u64 *fresh = &s.words[size_t(s.slot[x]) * 2 * W] + W;
        for (int i = 0; i < W; i++) { v.w[i] = fresh[i]; fresh[i] = 0; }
        return v;
    }
    bool send(u32 x, const Bits<W> &v) {             // v goes to all that x has a link to
        const u32 *from = nullptr;
        u64 many = 0, counted = 0;
        bool gaps = true;
        if (!g.row(x, from, many, counted, gaps)) return stop(BAD_TABLE);
        done += 1 + counted;
        if (done > most) return stop(TOO_WIDE);
        for (u64 i = 0; i < many; i++) {
            if (from[i] == NONE && gaps) continue;
            if (from[i] >= g.n) return stop(BAD_TABLE);
            if (!give(from[i], v)) return false;
        }
        return true;
    }
    template <class Begin, class Visit> int32_t run(u64 starts_, const u32 *start, Begin begin, Visit visit) {
        for (u64 j = 0; j < starts_; j++) {
            if (start[j] >= g.n) return BAD_INPUT;
            if (!begin(j, start[j])) return bad;
        }
        while (!s.next.empty()) {
            s.front.swap(s.next);
            s.next.clear();
            for (u32 x : s.front) if (!visit(x)) return bad;
        }
        return OK;
    }
    Bits<W> seen(u32 x) const {
        Bits<W> v;
        if (s.slot[x] != NONE) std::memcpy(v.w, &s.words[size_t(s.slot[x]) * 2 * W], sizeof v.w);
        return v;
    }
};

// ---- What is printed: one search for a set, one with columns, their count, the sweep and the pick
int32_t set_search(Search<1> &s, u64 many, const u32 *start) {
    return s.run(many, start, [&](u64, u32 x) {
        Bits<1> v;
        v.w[0] = 1;
        //@ set.begin
        return true;
    }, [&](u32 x) {
        //@ set.visit
        return true;
    });
}

template <int W> int32_t column_search(Search<W> &s, u64 many, const u32 *start) {
    return s.run(many, start, [&](u64 j, u32 x) {
        Bits<W> v;
        v.w[j / 64] |= u64(1) << (j % 64);
        //@ columns.begin
        return true;
    }, [&](u32 x) {
        //@ columns.visit
        return true;
    });
}

// Of the bits v of node x, those of nodes that have x's own bit: x itself in a loop, and who shares it.
template <int W> u32 own(const Search<W> &s, u32 x, const Bits<W> &v, u64 many, const u32 *cols) {
    const u32 *at = std::lower_bound(cols, cols + many, x);
    if (at == cols + many || *at != x) return 0;     // no column, so no one has its bit
    const u64 j = u64(at - cols);
    u32 both = 0;
    for (int i = 0; i < W; i++)
        for (u64 b = v.w[i]; b; b &= b - 1)
            both += u32(s.seen(cols[64 * i + __builtin_ctzll(b)]).w[j / 64] >> (j % 64) & 1);
    return both;
}

// What the pick makes of a parent: its key, or NO_OFFER where it leaves it out. Place p of the tables is that parent's.
constexpr u64 NO_OFFER = ~u64(0);
u64 offer(u64 p, const u32 *degree, const u32 *spans) {
    u64 least = NO_OFFER;
    u64 best = 0;
    for (bool once = true; once; once = false) {
        //@ pick
    }
    (void)best;
    return least;
}

// Who can have another pick: who has a fact that came or went, and who has a link to one of the `many` parents, if its
// offer isn't the one before.
struct Parents { u64 many; const u32 *node, *degree0, *spans0, *degree1, *spans1; };
int32_t again_search(Search<1> &s, const Parents &o, u64 edits, const u32 *edited) {
    Bits<1> v;
    v.w[0] = 1;
    const auto edit = [&](u32 x) {
        //@ again.edited
        return true;
    };
    const auto other = [&](u32 x) {
        //@ again.offers
        return true;
    };
    for (u64 i = 0; i < edits; i++) {
        if (edited[i] >= s.g.n) return BAD_INPUT;
        if (!edit(edited[i])) return s.bad;
    }
    for (u64 i = 0; i < o.many; i++) {
        if (o.node[i] >= s.g.n) return BAD_INPUT;
        if (offer(i, o.degree0, o.spans0) != offer(i, o.degree1, o.spans1) && !other(o.node[i])) return s.bad;
    }
    return OK;
}

struct Answer { vector<u32> nodes; vector<i64> much; vector<u64> bits; };
typedef vector<std::pair<u32, i64>> Sums;

template <int W> int32_t count_side(const Links &g, Scratch &scratch, u64 many, const u32 *cols, u64 most, i64 sign,
                                    Sums &sums, u64 *work) {
    Search<W> s(g, scratch, most - *work);
    if (int32_t bad = column_search(s, many, cols)) return bad;
    *work += s.done;
    for (u32 x : scratch.touched) {
        const Bits<W> v = s.seen(x);
        //@ count
        if (n) sums.emplace_back(x, sign * i64(n));
    }
    return OK;
}

// Whose count changes, in order, and by how much. `cols` are who can come or go, rising.
template <int W> int32_t change(const Links &before, const Links &after, Scratch &scratch, u64 many, const u32 *cols, u64 most,
                                Answer &o, u64 *work) {
    const Links &lost = before, &won = after;
    Sums sums;
    int32_t bad = OK;
    //@ combine
    std::sort(sums.begin(), sums.end());
    for (size_t i = 0; i < sums.size();) {
        const u32 x = sums[i].first;
        i64 all = 0;
        for (; i < sums.size() && sums[i].first == x; i++) all += sums[i].second;
        if (all) { o.nodes.push_back(x); o.much.push_back(all); }
    }
    return OK;
}

template <int W> int32_t bits(const Links &g, Scratch &scratch, u64 many, const u32 *cols, u64 most, Answer &o, u64 *work) {
    Search<W> s(g, scratch, most);
    if (int32_t bad = column_search(s, many, cols)) return bad;
    *work = s.done;
    o.nodes = scratch.touched;
    std::sort(o.nodes.begin(), o.nodes.end());
    for (u32 x : o.nodes) for (u64 w : s.seen(x).w) o.bits.push_back(w);
    return OK;
}

int32_t rising(u64 many, const u32 *cols, u32 n) {
    if (!many || many > 1024) return BAD_INPUT;
    for (u64 j = 0; j < many; j++) if (cols[j] >= n || (j && cols[j] <= cols[j - 1])) return BAD_INPUT;
    return OK;
}

// f(worker, piece) for each piece, on so many threads. The first status that isn't OK ends it.
template <class F> int32_t shared(u32 threads, u64 pieces, F f) {
    std::atomic<u64> next{0};
    std::atomic<int32_t> bad{OK};
    auto work = [&](u32 me) {
        while (bad.load() == OK) {
            const u64 k = next.fetch_add(1);
            if (k >= pieces) return;
            const int32_t status = guarded([&]() { return f(me, k); });
            int32_t none = OK;
            if (status) bad.compare_exchange_strong(none, status);
        }
    };
    vector<std::thread> others;
    others.reserve(threads);
    try { for (u32 t = 1; t < threads && t < pieces; t++) others.emplace_back(work, t); }
    catch (...) { }                                  // fewer threads do the same work
    work(0);
    for (auto &t : others) t.join();
    return bad.load();
}

constexpr int LANES = 8;                             // words of a row that one thread sweeps at a time

struct Lane {                                        // one thread's rows, all empty between two blocks
    vector<Bits<LANES>> state;
    vector<u64> some;                                // a bit for each row that may have one
    vector<u32> counts;
};

int32_t sweep_block(const Rows &g, Lane &t, u64 first) {
    const u64 end = std::min<u64>(first + 64 * LANES, g.n);
    auto mark = [&](u32 row) { t.some[row / 64] |= u64(1) << (row % 64); };
    for (u64 i = g.first_seed(first), to = g.first_seed(end); i < to; i++) {
        const u32 row = g.seed_row[i], c = g.seed_col[i] - u32(first);
        //@ sweep.seed
        mark(row);
    }
    for (size_t k = 0; k < t.some.size(); k++)       // rows in level order, so children first
        while (t.some[k]) {
            const u32 row = u32(k * 64) + u32(__builtin_ctzll(t.some[k]));
            t.some[k] &= t.some[k] - 1;
            //@ sweep.visit
        }
    return OK;
}
}  // namespace

#define LINKS(x) u32 x##n, const i64 *x##at, const i64 *x##used, u64 x##words, const u32 *x##to, u64 x##others, \
                 const u32 *x##other, const u64 *x##other_at, u64 x##listed, const u32 *x##other_to
#define LINKS_OF(x) {x##n, x##at, x##used, x##words, x##to, x##others, x##other, x##other_at, x##listed, x##other_to}

API uint32_t search_abi() { return 3; }

API int32_t search_open(u32 n, void **made) {
    *made = nullptr;
    return guarded([&]() -> int32_t {
        if (n > MOST) return BAD_INPUT;
        *made = new Scratch(n);
        return OK;
    });
}
API void search_close(void *scratch) { delete static_cast<Scratch *>(scratch); }

// Whether nothing of a call is left in it; no, too, while there is one
API int32_t search_clean(void *scratch) {
    Scratch &s = *static_cast<Scratch *>(scratch);
    Turn turn(s);
    if (!turn.mine) return 0;
    for (u32 k : s.slot) if (k != NONE) return 0;
    return s.touched.empty() && s.front.empty() && s.next.empty() && s.words.empty();
}

// `bytes`, here and below: what the lists of the scratch may take. NO_ROOM before they would take more.
// The nodes of a set, in order. TOO_MANY as soon as there are over `most_nodes`, TOO_WIDE when `work` is over `most`.
API int32_t search_set(void *scratch, LINKS(), u64 starts_, const u32 *start, u64 most_nodes, u64 most, u64 bytes, void **made,
                       u64 *sizes, u64 *work) {
    *made = nullptr;
    return guarded([&]() -> int32_t {
        Scratch &s = *static_cast<Scratch *>(scratch);
        Turn turn(s);
        if (!turn.mine) return IN_USE;
        const Links g = LINKS_OF();
        if (g.n != s.n || g.check()) return BAD_INPUT;
        std::unique_ptr<Answer> o(new Answer);
        s.most_bytes = bytes;
        Search<1> search(g, s, most, most_nodes);
        if (int32_t bad = set_search(search, starts_, start)) return bad;
        o->nodes = s.touched;
        std::sort(o->nodes.begin(), o->nodes.end());
        *work = search.done;
        sizes[0] = o->nodes.size(), sizes[1] = sizes[2] = 0;
        *made = o.release();
        return OK;
    });
}

// Who can have another pick, in order, over the links after. Each of the `many` parents has its number of children and its
// count, before and after. Limits as for a set.
API int32_t search_again(void *scratch, LINKS(), u64 many, const u32 *parent, const u32 *degree0, const u32 *spans0,
                         const u32 *degree1, const u32 *spans1, u64 edits, const u32 *edited, u64 most_nodes, u64 most, u64 bytes,
                         void **made, u64 *sizes, u64 *work) {
    *made = nullptr;
    return guarded([&]() -> int32_t {
        Scratch &s = *static_cast<Scratch *>(scratch);
        Turn turn(s);
        if (!turn.mine) return IN_USE;
        const Links g = LINKS_OF();
        if (g.n != s.n || g.check()) return BAD_INPUT;
        std::unique_ptr<Answer> o(new Answer);
        s.most_bytes = bytes;
        Search<1> search(g, s, most, most_nodes);
        if (int32_t bad = again_search(search, {many, parent, degree0, spans0, degree1, spans1}, edits, edited)) return bad;
        o->nodes = s.touched;
        std::sort(o->nodes.begin(), o->nodes.end());
        *work = search.done;
        sizes[0] = o->nodes.size(), sizes[1] = sizes[2] = 0;
        *made = o.release();
        return OK;
    });
}

// A bit for each of up to 1,024 columns: the nodes that get one, in order, and the words of each
API int32_t search_bits(void *scratch, LINKS(), u64 many, const u32 *cols, u64 most, u64 bytes, void **made, u64 *sizes, u64 *work) {
    *made = nullptr;
    return guarded([&]() -> int32_t {
        Scratch &s = *static_cast<Scratch *>(scratch);
        Turn turn(s);
        if (!turn.mine) return IN_USE;
        const Links g = LINKS_OF();
        if (g.n != s.n || g.check() || rising(many, cols, s.n)) return BAD_INPUT;
        std::unique_ptr<Answer> o(new Answer);
        s.most_bytes = bytes;
        const auto f = many <= 64 ? bits<1> : many <= 256 ? bits<4> : bits<16>;
        if (int32_t bad = f(g, s, many, cols, most, *o, work)) return bad;
        sizes[0] = o->nodes.size(), sizes[1] = 0, sizes[2] = o->bits.size();
        *made = o.release();
        return OK;
    });
}

// The change of the counts, over the links before and after. `work` is that of both searches.
API int32_t search_change(void *scratch, LINKS(a_), LINKS(b_), u64 many, const u32 *cols, u64 most, u64 bytes, void **made,
                          u64 *sizes, u64 *work) {
    *made = nullptr;
    *work = 0;
    return guarded([&]() -> int32_t {
        Scratch &s = *static_cast<Scratch *>(scratch);
        Turn turn(s);
        if (!turn.mine) return IN_USE;
        const Links a = LINKS_OF(a_), b = LINKS_OF(b_);
        if (a.n != s.n || b.n != s.n || a.check() || b.check() || rising(many, cols, s.n)) return BAD_INPUT;
        std::unique_ptr<Answer> o(new Answer);
        s.most_bytes = bytes;
        const auto f = many <= 64 ? change<1> : many <= 256 ? change<4> : change<16>;
        if (int32_t bad = f(a, b, s, many, cols, most, *o, work)) return bad;
        sizes[0] = o->nodes.size(), sizes[1] = o->much.size(), sizes[2] = 0;
        *made = o.release();
        return OK;
    });
}

// `room`: as in `sizes`
API int32_t search_take(const void *made, const u64 *room, u32 *nodes, i64 *much, u64 *words) {
    const Answer &o = *static_cast<const Answer *>(made);
    if (room[0] != o.nodes.size() || room[1] != o.much.size() || room[2] != o.bits.size()) return BAD_INPUT;
    copy(o.nodes, nodes);
    copy(o.much, much);
    copy(o.bits, words);
    return OK;
}
API void search_free(void *made) { delete static_cast<Answer *>(made); }

// Every row's count, by the sweep over a layout (sweep_layout.py). NO_ROOM, before anything is made, if the
// threads that have a block to do would take over `bytes` together.
API int32_t search_sweep(u32 columns, u32 rows, const u32 *level, const u32 *push_at, u64 pushes, const u32 *push, u64 seeds,
                         const u32 *seed_row, const u32 *seed_col, u32 threads, u64 bytes, u32 *counts) {
    return guarded([&]() -> int32_t {
        const Rows g{columns, rows, level, push_at, pushes, push, seeds, seed_row, seed_col};
        if (int32_t bad = g.check()) return bad;
        if (!threads || threads > 256) return BAD_INPUT;
        const u64 blocks = (u64(columns) + 64 * LANES - 1) / (64 * LANES);
        const u64 lane = u64(rows) * (sizeof(Bits<LANES>) + sizeof(u32)) + (u64(rows) + 63) / 64 * 8;
        if (lane * std::min<u64>(threads, blocks) > bytes) return NO_ROOM;
        vector<Lane> lanes(threads);
        const int32_t bad = shared(threads, blocks, [&](u32 me, u64 k) -> int32_t {
            Lane &t = lanes[me];
            if (t.counts.size() != rows) {           // made by the thread that uses it, and only if it does
                t.state.resize(rows);
                t.some.assign((size_t(rows) + 63) / 64, 0);
                t.counts.assign(rows, 0);
            }
            return sweep_block(g, t, k * 64 * LANES);
        });
        if (bad) return bad;
        for (u32 r = 0; r < rows; r++) counts[r] = 0;
        for (const Lane &t : lanes) for (size_t r = 0; r < t.counts.size(); r++) counts[r] += t.counts[r];
        for (const Lane &t : lanes) for (const auto &v : t.state) if (v.any()) return BAD_RESULT;
        return OK;
    });
}

// The answers of the `many` nodes in `who`, or of every node if that is null, 0 for none, over rows with gaps: a node's
// links are `used` words from `at`
API int32_t search_pick(u32 n, const u32 *at, const u32 *used, u64 words, const u32 *to, const u32 *degree, const u32 *spans,
                        u64 many, const u32 *who, u32 threads, u32 *picks) {
    return guarded([&]() -> int32_t {
        if (n > MOST || words > MOST || !threads || threads > 256 || many > n || (!who && many != n)) return BAD_INPUT;
        constexpr u64 PIECE = 4096;
        return shared(threads, (many + PIECE - 1) / PIECE, [&](u32, u64 k) -> int32_t {
            for (u64 i = k * PIECE; i < std::min<u64>((k + 1) * PIECE, many); i++) {
                const u64 x = who ? who[i] : i;
                if (x >= n) return BAD_INPUT;
                if (used[x] > words || at[x] > words - used[x]) return BAD_TABLE;
                u64 least = ~u64(0);
                u32 best = 0;
                for (u32 j = at[x]; j < at[x] + used[x]; j++) {
                    const u32 p = to[j];
                    if (p == NONE) continue;
                    if (p >= n) return BAD_TABLE;
                    //@ pick
                }
                picks[i] = best;
            }
            return OK;
        });
    });
}
