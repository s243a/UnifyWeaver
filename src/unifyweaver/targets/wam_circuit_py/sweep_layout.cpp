// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// What ptx_sweep.Layout works out with NumPy, in C++: loops collapsed, rows by
// level, a column per node or per wanted node, and the rows that each launch may
// touch. The arrays are the same, number for number. And the search that an update
// goes by (ptx_sweep_diffs.Live): all that some nodes lead to, over rows with gaps.
// sweep_layout.py builds and calls this.
//
// The boundary: fixed-width numbers, a status as the result (0 is right), and no
// exception past it. An array's length is a parameter: its own, or n, rows, rows + 1
// or groups + 1 where the name says so; sweep_layout.py holds the arrays to them.
// What is in an array is never trusted: every function looks at all that it goes by,
// in the same call, before it uses any of it as an index. The caller owns every
// array. What a `make` holds until it is taken belongs to its handle, and `free` ends that.
// Node, row and link numbers are below 2^31, so sums of two fit in 32 bits;
// products of sizes are taken in 64.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;
using std::vector;

constexpr u32 NONE = 0xFFFFFFFFu;
constexpr u64 MOST = (u64(1) << 31) - 1 - 256;       // ptx_sweep.MAX_ITEMS
constexpr u64 SLICE = 256;                           // ptx_sweep.SLICE
constexpr u64 BATCH = 64;                            // groups that are worked out at once
// over these: BROKEN + what is wrong with a layout, BAD_LIST + what is wrong with the lists
enum Status : int32_t { OK = 0, NO_MEMORY = 1, BAD_INPUT = 2, BAD_RESULT = 3, OTHER = 4, TOO_WIDE = 5, BROKEN = 10, BAD_LIST = 20 };

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class F> int32_t guarded(F f) {
    try { return f(); }
    catch (const std::bad_alloc &) { return NO_MEMORY; }
    catch (const std::length_error &) { return NO_MEMORY; }
    catch (...) { return OTHER; }
}

template <class T> void copy(const vector<T> &from, T *to) {
    if (!from.empty()) std::memcpy(to, from.data(), from.size() * sizeof(T));
}

struct Csr { vector<u32> at, to; };                  // group k: to[at[k]] .. to[at[k + 1]]

void starts(vector<u32> &at) {                       // sizes in at[1..], to starts
    for (size_t i = 1; i < at.size(); i++) at[i] += at[i - 1];
}

// The links a -> b, by a and then b, each once. Links to itself are left out, and marked in `self`.
Csr sorted_links(u32 n, const u32 *a, const u32 *b, size_t links, u8 *self, u64 *distinct) {
    vector<u32> by_b(links), at(size_t(n) + 1, 0);
    for (size_t i = 0; i < links; i++) at[b[i] + 1]++;
    starts(at);
    vector<u32> next(at.begin(), at.end() - 1);
    for (size_t i = 0; i < links; i++) by_b[next[b[i]]++] = a[i];
    Csr out;
    out.at.assign(size_t(n) + 1, 0);
    out.to.resize(links);
    for (size_t i = 0; i < links; i++) out.at[a[i] + 1]++;
    starts(out.at);
    next.assign(out.at.begin(), out.at.end() - 1);
    for (u32 x = 0; x < n; x++)
        for (u32 j = at[x]; j < at[x + 1]; j++) out.to[next[by_b[j]]++] = x;
    u32 kept = 0, from = 0;
    u64 all = 0;
    for (u32 x = 0; x < n; x++) {
        u32 end = out.at[x + 1], last = NONE;
        for (u32 j = from; j < end; j++) {
            u32 y = out.to[j];
            if (y == last) continue;
            last = y;
            all++;
            if (y != x) out.to[kept++] = y;
            else if (self) self[x] = 1;
        }
        from = end;
        out.at[x + 1] = kept;
    }
    out.to.resize(kept);
    if (distinct) *distinct = all;
    return out;
}

// For each node the least node of its strongly connected component (Tarjan, without recursion).
vector<u32> least_of_component(u32 n, const Csr &g) {
    vector<u32> index(n, NONE), low(n), at(n), least(n), stack, work;
    vector<u8> on(n, 0);
    u32 count = 0;
    auto enter = [&](u32 v) {
        index[v] = low[v] = count++;
        at[v] = g.at[v];
        stack.push_back(v);
        on[v] = 1;
        work.push_back(v);
    };
    for (u32 root = 0; root < n; root++) {
        if (index[root] != NONE) continue;
        enter(root);
        while (!work.empty()) {
            u32 v = work.back();
            if (at[v] < g.at[v + 1]) {
                u32 w = g.to[at[v]++];
                if (index[w] == NONE) enter(w);
                else if (on[w]) low[v] = std::min(low[v], index[w]);
                continue;
            }
            work.pop_back();
            if (!work.empty()) low[work.back()] = std::min(low[work.back()], low[v]);
            if (low[v] != index[v]) continue;
            size_t k = stack.size();
            u32 m = NONE;
            do {
                k--;
                m = std::min(m, stack[k]);
                on[stack[k]] = 0;
            } while (stack[k] != v);
            for (size_t i = k; i < stack.size(); i++) least[stack[i]] = m;
            stack.resize(k);
        }
    }
    return least;
}

struct Made {
    vector<u32> comp, size, column, row, level, push_at, push, seed_row, seed_col, first_row;
    vector<u8> cyclic;
};

// Columns for the wanted nodes only, side by side in the order they had. `seeds` are by column already.
int32_t narrow(u32 n, u64 many, const u32 *wanted, Made &o) {
    vector<u32> to(n, NONE);                         // of a column: the one it becomes
    for (u64 i = 0; i < many; i++) {
        if (wanted[i] >= n || to[o.column[wanted[i]]] == 0) return BAD_INPUT;      // outside, or twice
        to[o.column[wanted[i]]] = 0;
    }
    u32 next = 0;
    for (u32 &c : to) if (c != NONE) c = next++;
    for (u32 &c : o.column) c = to[c];
    size_t kept = 0;
    for (size_t i = 0; i < o.seed_col.size(); i++) {
        if (to[o.seed_col[i]] == NONE) continue;
        o.seed_row[kept] = o.seed_row[i];
        o.seed_col[kept++] = to[o.seed_col[i]];
    }
    o.seed_row.resize(kept);
    o.seed_col.resize(kept);
    return OK;
}

int32_t make(u32 n, u64 links, const u32 *node, const u32 *next_, Made &o, u64 *distinct, double *seconds) {
    double t = now();
    auto lap = [&](int k) { double s = now(); seconds[k] = s - t; t = s; };
    for (u64 i = 0; i < links; i++) if (node[i] >= n || next_[i] >= n) return BAD_INPUT;

    // ---- loops: components numbered by their least node
    vector<u8> self(n, 0);
    Csr g = sorted_links(n, node, next_, links, self.data(), distinct);
    u32 m = 0;
    {
        vector<u32> least = least_of_component(n, g);
        o.comp.resize(n);
        for (u32 x = 0; x < n; x++) o.comp[x] = least[x] == x ? m++ : o.comp[least[x]];
    }
    o.size.assign(m, 0);
    o.cyclic.assign(m, 0);
    for (u32 x = 0; x < n; x++) {
        o.size[o.comp[x]]++;
        o.cyclic[o.comp[x]] |= self[x];
    }
    for (u32 c = 0; c < m; c++) o.cyclic[c] |= o.size[c] > 1;
    if (m != n) {                                    // the links between components
        vector<u32> a(g.to.size()), b(g.to.size());
        for (u32 x = 0; x < n; x++)
            for (u32 j = g.at[x]; j < g.at[x + 1]; j++) {
                a[j] = o.comp[x];
                b[j] = o.comp[g.to[j]];
            }
        g = sorted_links(m, a.data(), b.data(), a.size(), nullptr, nullptr);
    }
    lap(0);

    // ---- levels: the longest way down, from the lowest up; `order` has them rising
    Csr up;                                          // a component's parents, by number
    up.at.assign(size_t(m) + 1, 0);
    up.to.resize(g.to.size());
    for (u32 x : g.to) up.at[x + 1]++;
    starts(up.at);
    {
        vector<u32> next(up.at.begin(), up.at.end() - 1);
        for (u32 x = 0; x < m; x++)
            for (u32 j = g.at[x]; j < g.at[x + 1]; j++) up.to[next[g.to[j]]++] = x;
    }
    vector<u32> level(m, 0), order;
    order.reserve(m);
    {
        vector<u32> left(m);
        for (u32 x = 0; x < m; x++) {
            left[x] = g.at[x + 1] - g.at[x];
            if (!left[x]) order.push_back(x);
        }
        for (size_t i = 0; i < order.size(); i++) {
            u32 x = order[i];
            for (u32 j = up.at[x]; j < up.at[x + 1]; j++) {
                u32 p = up.to[j];
                if (--left[p]) continue;
                level[p] = level[x] + 1;             // x is the last child to be done, and a highest
                order.push_back(p);
            }
        }
    }
    if (order.size() != m) return BAD_RESULT;        // the collapsed graph still has a loop
    g = Csr();
    const u32 levels = m ? level[order.back()] + 1 : 0;
    lap(1);

    // ---- columns: each hangs under its lowest parent, the least number on a tie
    vector<u32> under(m, NONE), first(m);
    {
        for (u32 x = 0; x < m; x++)
            for (u32 j = up.at[x]; j < up.at[x + 1]; j++)
                if (under[x] == NONE || level[up.to[j]] < level[under[x]]) under[x] = up.to[j];
        vector<u32> total(o.size), taken(m, 0), before(m);
        for (u32 x : order) if (under[x] != NONE) total[under[x]] += total[x];
        u32 top = 0;
        for (u32 x = 0; x < m; x++) {
            u32 &at = under[x] == NONE ? top : taken[under[x]];
            before[x] = at;
            at += total[x];
        }
        for (size_t i = m; i--;) {
            u32 x = order[i], p = under[x];
            first[x] = before[x] + (p == NONE ? 0 : first[p] + o.size[p]);
        }
        o.column.resize(n);
        vector<u32> next(first);
        for (u32 x = 0; x < n; x++) o.column[x] = next[o.comp[x]]++;
    }
    lap(2);

    // ---- rows: loops with a parent outside, then what has a child, by level and first column
    vector<u32> members(m, NONE), loops, owner(n, NONE), in_level(size_t(levels) + 1, 0);
    for (u32 x = 0; x < m; x++) {
        owner[first[x]] = x;
        in_level[level[x]]++;
        if (o.size[x] > 1 && up.at[x + 1] > up.at[x]) {
            members[x] = u32(loops.size());
            loops.push_back(x);
        }
    }
    const u32 rows = u32(loops.size()) + m - (m ? in_level[0] : 0);
    o.row.assign(m, NONE);
    o.level.assign(rows, 0);
    {
        vector<u32> next(size_t(levels) + 1, 0);
        u32 at = u32(loops.size());
        for (u32 k = 1; k < levels; k++) {
            next[k] = at;
            at += in_level[k];
        }
        for (u32 c = 0; c < n; c++) {
            u32 x = owner[c];
            if (x == NONE || !level[x]) continue;
            o.row[x] = next[level[x]]++;
            o.level[o.row[x]] = level[x];
        }
    }
    const u32 last = rows ? o.level.back() : 0;
    o.first_row.assign(rows ? size_t(last) + 2 : 1, 0);
    if (rows) o.first_row[1] = u32(loops.size());
    for (u32 k = 1; rows && k <= last; k++) o.first_row[k + 1] = o.first_row[k] + in_level[k];
    // a finished row goes to the rows of the parents; a loop's members go there too
    auto parents = [&](u32 x) { return up.at[x + 1] - up.at[x]; };
    o.push_at.assign(size_t(rows) + 1, 0);
    u64 pushes = 0, seeds = 0;
    for (u32 x = 0; x < m; x++) {
        for (u32 r : {o.row[x], members[x]})
            if (r != NONE) {
                o.push_at[r + 1] = parents(x);
                pushes += parents(x);
            }
        seeds += o.size[x] == 1 ? parents(x) : members[x] != NONE ? o.size[x] : 0;
    }
    if (pushes > MOST || seeds > MOST) return BAD_INPUT;
    starts(o.push_at);
    o.push.resize(pushes);
    for (u32 x = 0; x < m; x++)
        for (u32 r : {o.row[x], members[x]})
            if (r != NONE)
                for (u32 j = up.at[x], k = o.push_at[r]; j < up.at[x + 1]; j++) o.push[k++] = o.row[up.to[j]];
    // the bits set to begin with, by column and then row
    o.seed_row.resize(seeds);
    o.seed_col.resize(seeds);
    size_t at = 0;
    for (u32 c = 0; c < n; c++) {
        u32 x = owner[c];
        if (x == NONE) continue;
        size_t from = at;
        if (o.size[x] > 1) {
            for (u32 i = 0; members[x] != NONE && i < o.size[x]; i++) {
                o.seed_row[at] = members[x];
                o.seed_col[at++] = c + i;
            }
            continue;
        }
        for (u32 j = up.at[x]; j < up.at[x + 1]; j++) {
            o.seed_row[at] = o.row[up.to[j]];
            o.seed_col[at++] = c;
        }
        std::sort(o.seed_row.begin() + from, o.seed_row.begin() + at);
    }
    lap(3);
    return OK;
}

// What makes the rows and links of a layout safe to go by, and right for a sweep.
struct Rows {
    u32 n, rows;
    const u32 *level, *push_at;
    u64 pushes;
    const u32 *push;
    u64 seeds;
    const u32 *seed_row, *seed_col;

    int32_t check() const {
        if (n > MOST || rows > MOST || pushes > MOST || seeds > MOST) return BAD_INPUT;
        for (u32 r = 1; r < rows; r++) if (level[r] < level[r - 1]) return BROKEN + 1;
        if (push_at[0] != 0 || push_at[rows] != pushes) return BROKEN + 2;
        for (u32 r = 0; r < rows; r++) if (push_at[r + 1] < push_at[r]) return BROKEN + 2;
        for (u32 r = 0; r < rows; r++)
            for (u32 j = push_at[r]; j < push_at[r + 1]; j++)
                if (push[j] >= rows || level[push[j]] <= level[r]) return BROKEN + 3;
        for (u64 i = 0; i < seeds; i++)
            if (seed_row[i] >= rows || seed_col[i] >= n || (i && seed_col[i] < seed_col[i - 1])) return BROKEN + 4;
        return OK;
    }
    u64 first_seed(u64 column) const {
        return u64(std::partition_point(seed_col, seed_col + seeds, [=](u32 c) { return c < column; }) - seed_col);
    }
};

// A bit for each of n nodes, and how many are set below one.
struct Marks {
    vector<u64> bits;
    vector<u32> below;
    explicit Marks(u32 n) : bits((size_t(n) + 63) / 64, 0) {}
    bool add(u32 x) {                                // whether it is new
        const u64 b = u64(1) << (x % 64);
        if (bits[x / 64] & b) return false;
        bits[x / 64] |= b;
        return true;
    }
    u32 count() {
        below.resize(bits.size());
        u32 all = 0;
        for (size_t w = 0; w < bits.size(); w++) {
            below[w] = all;
            all += u32(__builtin_popcountll(bits[w]));
        }
        return all;
    }
    bool has(u32 x) const { return x / 64 < bits.size() && bits[x / 64] >> (x % 64) & 1; }
    u32 rank(u32 x) const { return below[x / 64] + u32(__builtin_popcountll(bits[x / 64] & ((u64(1) << (x % 64)) - 1))); }
};

// Each node's links as ptx_sweep_diffs has them: `used` words from `at` on, NONE for a gap.
// The nodes in `other`, rising, have the lists beside it in place of that, which have no gaps.
// These are the rows of the last update that took, and nobody may write to them during a call. What a
// search reads is held to the arrays it lies in; that the rows are whole and apart is their owner's part.
struct Links {
    u32 n;
    const i64 *at, *used;
    u64 words;
    const u32 *to;
    u64 others;
    const u32 *other;
    const u64 *other_at;
    u64 listed;
    const u32 *other_to;

    int32_t check() const {                          // but for `at`, `used` and the links, which `row` and `each` look at
        if (n > MOST || words > MOST || others > n || listed > MOST) return BAD_INPUT;
        if (other_at[0] != 0 || other_at[others] != listed) return BAD_INPUT;
        for (u64 i = 0; i < others; i++)
            if (other[i] >= n || (i && other[i] <= other[i - 1]) || other_at[i + 1] < other_at[i] || other_at[i + 1] > listed)
                return BAD_INPUT;
        return OK;
    }
    // Where the links of x are, and the words that NumPy's search counts for it. False if they can't be there.
    // `gaps`: whether there may be any.
    bool row(u32 x, const u32 *&from, u64 &many, u64 &counted, bool &gaps) const {
        if (at[x] < 0 || used[x] < 0 || u64(used[x]) > words || u64(at[x]) > words - u64(used[x])) return false;
        gaps = true;
        from = to + at[x];
        many = counted = u64(used[x]);
        const u32 *k = std::lower_bound(other, other + others, x);
        if (k != other + others && *k == x) {
            gaps = false;
            from = other_to + other_at[k - other];
            many = other_at[k - other + 1] - other_at[k - other];
            counted += many;
        }
        return true;
    }
};

struct Found { vector<u32> nodes, of, to; };

// `start` and all that its links lead to, in order; and the links of those, by their places in that
// order. `work` is a node each and its words, gaps too. TOO_WIDE as soon as that is over `most`.
int32_t reach(const Links &g, u64 starts_, const u32 *start, u64 most, bool links, Found &o, u64 *work) {
    if (int32_t bad = g.check()) return bad;
    Marks seen(g.n);
    vector<u32> todo;
    for (u64 i = 0; i < starts_; i++) {
        if (start[i] >= g.n) return BAD_INPUT;
        if (seen.add(start[i])) todo.push_back(start[i]);
    }
    u64 done = 0, all = 0, many = 0, counted = 0;
    const u32 *from = nullptr;
    bool gaps = true;
    while (!todo.empty()) {
        const u32 x = todo.back();
        todo.pop_back();
        if (!g.row(x, from, many, counted, gaps)) return BAD_INPUT;
        done += 1 + counted;
        if (done > most) return TOO_WIDE;
        all += many;
        for (u64 i = 0; i < many; i++) {
            if (from[i] == NONE && gaps) continue;
            if (from[i] >= g.n) return BAD_INPUT;
            if (seen.add(from[i])) todo.push_back(from[i]);
        }
    }
    *work = done;
    o.nodes.reserve(seen.count());
    for (size_t w = 0; w < seen.bits.size(); w++)
        for (u64 b = seen.bits[w]; b; b &= b - 1) o.nodes.push_back(u32(w * 64) + u32(__builtin_ctzll(b)));
    if (!links) return OK;
    o.of.reserve(all);
    o.to.reserve(all);
    for (u32 k = 0; k < o.nodes.size(); k++) {
        if (!g.row(o.nodes[k], from, many, counted, gaps)) return BAD_RESULT;
        for (u64 i = 0; i < many; i++) {
            const u32 y = from[i];
            if (y == NONE && gaps) continue;
            if (!seen.has(y)) return BAD_RESULT;     // it was marked above, or the rows have changed since
            o.of.push_back(k);
            o.to.push_back(seen.rank(y));
        }
    }
    return OK;
}

struct Lists { vector<u64> rows_at, cuts_at; vector<u32> rows, cuts; };

// For each of up to 64 groups of columns from `from` on, the rows that get a bit, and where
// each level starts in them: the sweep itself, with a bit for a group.
void lists(const Rows &g, u64 width, u64 from, u64 groups, Lists &o) {
    vector<u64> bits(g.rows, 0);
    vector<vector<u32>> in(groups), cut(groups);
    for (u64 s = g.first_seed(from * width); s < g.seeds && g.seed_col[s] / width < from + groups; s++)
        bits[g.seed_row[s]] |= u64(1) << (g.seed_col[s] / width - from);
    vector<u32> was(groups, NONE);
    for (u32 r = 0; r < g.rows; r++) {
        const u64 v = bits[r];
        if (!v) continue;
        for (u32 j = g.push_at[r]; j < g.push_at[r + 1]; j++) bits[g.push[j]] |= v;
        for (u64 b = v; b; b &= b - 1) {
            int k = __builtin_ctzll(b);
            if (was[k] != g.level[r]) {
                cut[k].push_back(u32(in[k].size()));
                was[k] = g.level[r];
            }
            in[k].push_back(r);
        }
    }
    u64 listed = 0, cuts = 0;
    o.rows_at.assign(1, 0);
    o.cuts_at.assign(1, 0);
    for (u64 k = 0; k < groups; k++) {
        cut[k].push_back(u32(in[k].size()));
        o.rows_at.push_back(listed += in[k].size());
        o.cuts_at.push_back(cuts += cut[k].size());
    }
    o.rows.reserve(listed);
    o.cuts.reserve(cuts);
    for (u64 k = 0; k < groups; k++) {
        o.rows.insert(o.rows.end(), in[k].begin(), in[k].end());
        o.cuts.insert(o.cuts.end(), cut[k].begin(), cut[k].end());
    }
}

// How many groups a batch from `from` on has; 0 if there is none.
u64 batch(u32 n, u32 slices, u64 from) {
    const u64 width = SLICE * slices, all = slices ? (n + width - 1) / width : 0;
    return from < all ? std::min(BATCH, all - from) : 0;
}

int32_t check_lists(const Rows &g, u64 width, u64 from, u64 groups, const u64 *rows_at, const u32 *list,
                    const u64 *cuts_at, const u32 *cuts, u64 *group) {
    vector<u32> in(g.rows, NONE);                    // the last group that had this row
    u64 s = g.first_seed(from * width);
    for (u64 k = 0; k < groups; k++) {
        *group = from + k;
        const u32 *l = list + rows_at[k], *c = cuts + cuts_at[k];
        const u64 many = rows_at[k + 1] - rows_at[k], parts = cuts_at[k + 1] - cuts_at[k];
        for (u64 i = 0; i < many; i++) {
            if (l[i] >= g.rows || (i && l[i] <= l[i - 1])) return BAD_LIST + 2;
            in[l[i]] = u32(k);
        }
        if (many ? parts < 2 || c[0] != 0 || c[parts - 1] != many : parts != 1 || c[0] != 0) return BAD_LIST + 3;
        for (u64 i = 0; i + 1 < parts; i++) {
            if (c[i] >= c[i + 1] || c[i + 1] > many) return BAD_LIST + 3;
            if (g.level[l[c[i]]] != g.level[l[c[i + 1] - 1]]) return BAD_LIST + 4;
            if (i && g.level[l[c[i]]] == g.level[l[c[i] - 1]]) return BAD_LIST + 4;
        }
        for (; s < g.seeds && g.seed_col[s] < (from + k + 1) * width; s++) if (in[g.seed_row[s]] != k) return BAD_LIST + 5;
        for (u64 i = 0; i < many; i++)
            for (u32 j = g.push_at[l[i]]; j < g.push_at[l[i] + 1]; j++) if (in[g.push[j]] != k) return BAD_LIST + 5;
    }
    return OK;
}
}  // namespace

#define API extern "C" __attribute__((visibility("default")))

API uint32_t sweep_abi() { return 3; }

// `some`: whether only the `many` wanted nodes have a column. The others then have NONE.
// sizes: components, rows, first_row, pushes, seeds, distinct links. seconds: loops, levels, columns, rows
API int32_t sweep_make(u32 n, u64 links, const u32 *node, const u32 *next, u32 some, u64 many, const u32 *wanted,
                       void **made, u64 *sizes, double *seconds) {
    *made = nullptr;
    return guarded([&]() -> int32_t {
        if (n > MOST || links > MOST) return BAD_INPUT;
        std::unique_ptr<Made> o(new Made);
        int32_t status = make(n, links, node, next, *o, &sizes[5], seconds);
        if (status == OK && some) status = narrow(n, many, wanted, *o);
        if (status != OK) return status;
        sizes[0] = o->size.size();
        sizes[1] = o->level.size();
        sizes[2] = o->first_row.size();
        sizes[3] = o->push.size();
        sizes[4] = o->seed_row.size();
        *made = o.release();
        return OK;
    });
}

// `room` is what the arrays have room for: nodes, and then as in `sizes`, which it has to be.
API int32_t sweep_take(const void *made, const u64 *room, u32 *comp, u32 *size, u8 *cyclic, u32 *column, u32 *row, u32 *level,
                    u32 *first_row, u32 *push_at, u32 *push, u32 *seed_row, u32 *seed_col) {
    const Made &o = *static_cast<const Made *>(made);
    const u64 due[] = {o.comp.size(), o.size.size(), o.level.size(), o.first_row.size(), o.push.size(), o.seed_row.size()};
    if (!std::equal(due, due + 6, room)) return BAD_INPUT;
    copy(o.comp, comp);
    copy(o.size, size);
    copy(o.cyclic, cyclic);
    copy(o.column, column);
    copy(o.row, row);
    copy(o.level, level);
    copy(o.first_row, first_row);
    copy(o.push_at, push_at);
    copy(o.push, push);
    copy(o.seed_row, seed_row);
    copy(o.seed_col, seed_col);
    return OK;
}

API void sweep_free(void *made) { delete static_cast<Made *>(made); }

// Layout.check: what the kernel takes for granted. Here and below the first number is that of the columns,
// and at the end are the nodes and the column of each, NONE for a node without one.
API int32_t sweep_check(u32 columns, u32 rows, const u32 *level, const u32 *push_at, u64 pushes, const u32 *push,
                        u64 seeds, const u32 *seed_row, const u32 *seed_col, u32 n, const u32 *column) {
    return guarded([&]() -> int32_t {
        if (int32_t bad = Rows{columns, rows, level, push_at, pushes, push, seeds, seed_row, seed_col}.check()) return bad;
        if (n > MOST) return BAD_INPUT;
        vector<u8> seen(columns, 0);
        u32 have = 0;
        for (u32 x = 0; x < n; x++) {
            if (column[x] == NONE) continue;
            if (column[x] >= columns || seen[column[x]]) return BROKEN + 5;
            seen[column[x]] = 1;
            have++;
        }
        return have == columns ? OK : BROKEN + 5;
    });
}

// The lists of the groups from `from` on, 64 or what is left. sizes: groups, rows in all, cuts in all
API int32_t sweep_lists(u32 n, u32 rows, const u32 *level, const u32 *push_at, u64 pushes, const u32 *push,
                        u64 seeds, const u32 *seed_row, const u32 *seed_col, u32 slices, u64 from, void **made, u64 *sizes) {
    *made = nullptr;
    return guarded([&]() -> int32_t {
        const Rows g{n, rows, level, push_at, pushes, push, seeds, seed_row, seed_col};
        if (int32_t bad = g.check()) return bad;
        const u64 groups = batch(n, slices, from);
        if (!groups) return BAD_INPUT;
        std::unique_ptr<Lists> o(new Lists);
        lists(g, SLICE * slices, from, groups, *o);
        sizes[0] = groups;
        sizes[1] = o->rows.size();
        sizes[2] = o->cuts.size();
        *made = o.release();
        return OK;
    });
}

// `room`: as in `sizes`; the two _at have one more than there are groups
API int32_t sweep_lists_take(const void *made, const u64 *room, u64 *rows_at, u32 *rows, u64 *cuts_at, u32 *cuts) {
    const Lists &o = *static_cast<const Lists *>(made);
    const u64 due[] = {o.rows_at.size() - 1, o.rows.size(), o.cuts.size()};
    if (!std::equal(due, due + 3, room)) return BAD_INPUT;
    copy(o.rows_at, rows_at);
    copy(o.rows, rows);
    copy(o.cuts_at, cuts_at);
    copy(o.cuts, cuts);
    return OK;
}

API void sweep_lists_free(void *made) { delete static_cast<Lists *>(made); }

// Layout.check_launch for each of these groups: every row once, a level at a time, and every row
// that gets a bit. `group` is the one that isn't so.
API int32_t sweep_check_lists(u32 n, u32 rows, const u32 *level, const u32 *push_at, u64 pushes, const u32 *push,
                              u64 seeds, const u32 *seed_row, const u32 *seed_col, u32 slices, u64 from, u64 groups,
                              const u64 *rows_at, u64 listed, const u32 *list, const u64 *cuts_at, u64 cut,
                              const u32 *cuts, u64 *group) {
    return guarded([&]() -> int32_t {
        const Rows g{n, rows, level, push_at, pushes, push, seeds, seed_row, seed_col};
        if (int32_t bad = g.check()) return bad;
        if (!groups || groups != batch(n, slices, from) || rows_at[0] || cuts_at[0]) return BAD_LIST + 1;
        if (rows_at[groups] != listed || cuts_at[groups] != cut) return BAD_LIST + 1;
        for (u64 k = 0; k < groups; k++) if (rows_at[k + 1] < rows_at[k] || cuts_at[k + 1] < cuts_at[k]) return BAD_LIST + 1;
        return check_lists(g, SLICE * slices, from, groups, rows_at, list, cuts_at, cuts, group);
    });
}

// `value` grouped by `key` below n, each group in the order given; `at` has n + 1 places.
API int32_t sweep_group(u32 n, u64 many, const u32 *key, const u32 *value, u32 *at, u32 *to) {
    return guarded([&]() -> int32_t {
        if (n > MOST || many > MOST) return BAD_INPUT;
        for (u64 i = 0; i < many; i++) if (key[i] >= n) return BAD_INPUT;
        vector<u32> next(size_t(n) + 1, 0);
        for (u64 i = 0; i < many; i++) next[key[i] + 1]++;
        starts(next);
        copy(next, at);
        for (u64 i = 0; i < many; i++) to[next[key[i]]++] = value[i];
        return OK;
    });
}

// The search over `Links`. `links`: whether those of what is found are wanted too. sizes: nodes, links
API int32_t sweep_reach(u32 n, const i64 *at, const i64 *used, u64 words, const u32 *to, u64 others, const u32 *other,
                        const u64 *other_at, u64 listed, const u32 *other_to, u64 starts, const u32 *start, u64 most,
                        u32 links, void **made, u64 *sizes, u64 *work) {
    *made = nullptr;
    return guarded([&]() -> int32_t {
        std::unique_ptr<Found> o(new Found);
        const Links g{n, at, used, words, to, others, other, other_at, listed, other_to};
        if (int32_t bad = reach(g, starts, start, most, links != 0, *o, work)) return bad;
        sizes[0] = o->nodes.size();
        sizes[1] = o->to.size();
        *made = o.release();
        return OK;
    });
}

// `room`: as in `sizes`
API int32_t sweep_reach_take(const void *made, const u64 *room, u32 *nodes, u32 *of, u32 *to) {
    const Found &o = *static_cast<const Found *>(made);
    if (room[0] != o.nodes.size() || room[1] != o.to.size()) return BAD_INPUT;
    copy(o.nodes, nodes);
    copy(o.of, of);
    copy(o.to, to);
    return OK;
}

API void sweep_reach_free(void *made) { delete static_cast<Found *>(made); }
