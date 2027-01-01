// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// What ptx_sweep.Layout works out with NumPy, in C++: loops collapsed, rows by
// level, a column per node, and the rows that each launch may touch. The arrays
// are the same, number for number. sweep_layout.py builds and calls this.
//
// The boundary: fixed-width numbers, lengths beside their arrays, a status as
// the result, and no exception past it. The caller owns every array. What a
// `make` holds until it is taken belongs to its handle, and `free` ends that.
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
using std::vector;

constexpr u32 NONE = 0xFFFFFFFFu;
constexpr u64 MOST = (u64(1) << 31) - 1 - 256;       // ptx_sweep.MAX_ITEMS
constexpr u64 SLICE = 256;                           // ptx_sweep.SLICE
enum Status : int32_t { OK = 0, NO_MEMORY = 1, BAD_INPUT = 2, BAD_RESULT = 3, OTHER = 4 };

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

struct Lists { vector<u64> rows_at, cuts_at; vector<u32> rows, cuts; };

// For each group of columns the rows that get a bit, and where each level starts in them:
// the sweep itself, with a column for a group, 64 groups at a time.
void lists(u32 n, u32 rows, u64 width, const u32 *level, const u32 *push_at, const u32 *push,
           u64 seeds, const u32 *seed_row, const u32 *seed_col, Lists &o) {
    const u64 groups = (n + width - 1) / width;
    o.rows_at.assign(groups + 1, 0);
    o.cuts_at.assign(groups + 1, 0);
    vector<u64> bits(rows);
    vector<vector<u32>> in(64), cut(64);
    for (u64 from = 0, s = 0; from < groups; from += 64) {
        std::fill(bits.begin(), bits.end(), 0);
        for (; s < seeds && seed_col[s] / width < from + 64; s++) bits[seed_row[s]] |= u64(1) << (seed_col[s] / width - from);
        for (auto &v : in) v.clear();
        for (auto &v : cut) v.clear();
        u32 was[64];
        std::fill(was, was + 64, NONE);
        for (u32 r = 0; r < rows; r++) {
            const u64 v = bits[r];
            if (!v) continue;
            for (u32 j = push_at[r]; j < push_at[r + 1]; j++) bits[push[j]] |= v;
            for (u64 b = v; b; b &= b - 1) {
                int g = __builtin_ctzll(b);
                if (was[g] != level[r]) {
                    cut[g].push_back(u32(in[g].size()));
                    was[g] = level[r];
                }
                in[g].push_back(r);
            }
        }
        for (u64 g = 0; g < 64 && from + g < groups; g++) {
            cut[g].push_back(u32(in[g].size()));
            o.rows.insert(o.rows.end(), in[g].begin(), in[g].end());
            o.cuts.insert(o.cuts.end(), cut[g].begin(), cut[g].end());
            o.rows_at[from + g + 1] = o.rows.size();
            o.cuts_at[from + g + 1] = o.cuts.size();
        }
    }
}
}  // namespace

#define API extern "C" __attribute__((visibility("default")))

API uint32_t sweep_abi() { return 1; }

// sizes: components, rows, first_row, pushes, seeds, distinct links. seconds: loops, levels, columns, rows
API int32_t sweep_make(u32 n, u64 links, const u32 *node, const u32 *next, void **made, u64 *sizes, double *seconds) {
    *made = nullptr;
    return guarded([&]() -> int32_t {
        if (n > MOST || links > MOST) return BAD_INPUT;
        std::unique_ptr<Made> o(new Made);
        int32_t status = make(n, links, node, next, *o, &sizes[5], seconds);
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

API void sweep_take(const void *made, u32 *comp, u32 *size, u8 *cyclic, u32 *column, u32 *row, u32 *level,
                    u32 *first_row, u32 *push_at, u32 *push, u32 *seed_row, u32 *seed_col) {
    const Made &o = *static_cast<const Made *>(made);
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
}

API void sweep_free(void *made) { delete static_cast<Made *>(made); }

// Layout.check: what the kernel takes for granted. 0, the number of the first thing that
// isn't so, or a status below 0.
API int32_t sweep_check(u32 n, u32 rows, const u32 *level, const u32 *push_at, u64 pushes, const u32 *push,
                        u64 seeds, const u32 *seed_row, const u32 *seed_col, const u32 *column) {
    for (u32 r = 1; r < rows; r++) if (level[r] < level[r - 1]) return 1;
    if (push_at[0] != 0 || push_at[rows] != pushes) return 2;
    for (u32 r = 0; r < rows; r++) if (push_at[r + 1] < push_at[r]) return 2;
    for (u32 r = 0; r < rows; r++)
        for (u32 j = push_at[r]; j < push_at[r + 1]; j++)
            if (push[j] >= rows || level[push[j]] <= level[r]) return 3;
    for (u64 i = 0; i < seeds; i++) if (seed_row[i] >= rows || seed_col[i] >= n || (i && seed_col[i] < seed_col[i - 1])) return 4;
    int32_t bad = 0;
    int32_t status = guarded([&]() -> int32_t {
        vector<u8> seen(n, 0);
        for (u32 x = 0; x < n && !bad; x++) {
            if (column[x] >= n || seen[column[x]]) bad = 5;
            else seen[column[x]] = 1;
        }
        return OK;
    });
    return status != OK ? -status : bad;
}

// The arrays have to be ones that sweep_check has passed. sizes: groups, rows in all, cuts in all
API int32_t sweep_lists(u32 n, u32 rows, u32 slices, const u32 *level, const u32 *push_at, const u32 *push,
                        u64 seeds, const u32 *seed_row, const u32 *seed_col, void **made, u64 *sizes) {
    *made = nullptr;
    return guarded([&]() -> int32_t {
        if (!slices) return BAD_INPUT;
        std::unique_ptr<Lists> o(new Lists);
        lists(n, rows, SLICE * slices, level, push_at, push, seeds, seed_row, seed_col, *o);
        sizes[0] = o->rows_at.size() - 1;
        sizes[1] = o->rows.size();
        sizes[2] = o->cuts.size();
        *made = o.release();
        return OK;
    });
}

API void sweep_lists_take(const void *made, u64 *rows_at, u32 *rows, u64 *cuts_at, u32 *cuts) {
    const Lists &o = *static_cast<const Lists *>(made);
    copy(o.rows_at, rows_at);
    copy(o.rows, rows);
    copy(o.cuts_at, cuts_at);
    copy(o.cuts, cuts);
}

API void sweep_lists_free(void *made) { delete static_cast<Lists *>(made); }

// Layout.check_launch for every group: each row once, a level at a time, and every row that gets
// a bit. 0, the number of what isn't so with its group, or a status below 0.
API int32_t sweep_check_lists(u32 n, u32 rows, u32 slices, const u32 *level, const u32 *push_at, const u32 *push,
                              u64 seeds, const u32 *seed_row, const u32 *seed_col, u64 groups,
                              const u64 *rows_at, u64 listed, const u32 *list, const u64 *cuts_at, u64 cut,
                              const u32 *cuts, u64 *group) {
    const u64 width = SLICE * slices;
    if (!slices || groups != (n + width - 1) / width || rows_at[0] || cuts_at[0]) return 1;
    if (rows_at[groups] != listed || cuts_at[groups] != cut) return 1;
    for (u64 g = 0; g < groups; g++) if (rows_at[g + 1] < rows_at[g] || cuts_at[g + 1] < cuts_at[g]) return 1;
    int32_t bad = 0;
    int32_t status = guarded([&]() -> int32_t {
        vector<u32> in(rows, NONE);                  // the last group that had this row
        u64 s = 0;
        for (u64 g = 0; g < groups && !bad; g++) {
            *group = g;
            const u32 *l = list + rows_at[g], *c = cuts + cuts_at[g];
            const u64 many = rows_at[g + 1] - rows_at[g], parts = cuts_at[g + 1] - cuts_at[g];
            for (u64 k = 0; k < many && !bad; k++) {
                if (l[k] >= rows || (k && l[k] <= l[k - 1])) bad = 2;
                else in[l[k]] = u32(g);
            }
            if (bad) break;
            if (many ? parts < 2 || c[0] != 0 || c[parts - 1] != many : parts != 1 || c[0] != 0) { bad = 3; break; }
            for (u64 k = 0; k + 1 < parts && !bad; k++) {
                if (c[k] >= c[k + 1] || c[k + 1] > many) bad = 3;
                else if (level[l[c[k]]] != level[l[c[k + 1] - 1]] || (k && level[l[c[k]]] == level[l[c[k] - 1]])) bad = 4;
            }
            for (; s < seeds && seed_col[s] < (g + 1) * width; s++) if (in[seed_row[s]] != g) bad = 5;
            for (u64 k = 0; k < many && !bad; k++)
                for (u32 j = push_at[l[k]]; j < push_at[l[k] + 1]; j++) if (in[push[j]] != g) bad = 5;
        }
        return OK;
    });
    return status != OK ? -status : bad;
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
