// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// A trial for docs/proposals/PTX_CLOSURE_SEARCH_DESIGN.md, written by hand: the change of the counts by searches
// that carry a bit for each column. No checks of its input, and its working memory is
// shared by all callers, so it is no library. trial.py calls it.
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_map>
typedef uint64_t u64; typedef uint32_t u32; typedef int64_t i64;
struct Rows { const i64 *at, *used; const u32 *to; const i64 *who, *from; const u32 *list; i64 lists; };
struct Row { const u32 *p; i64 n; };
static inline Row row(const Rows &r, const std::vector<int> &mark, u32 x) {
  if (r.lists && mark[x] >= 0) { int k = mark[x]; return {r.list + r.from[k], r.from[k + 1] - r.from[k]}; }
  return {r.to + r.at[x], r.used[x]};
}
static std::vector<int> marks;
template <int W> struct State { std::vector<u64> seen, next; std::vector<u32> touched; };
template <int W> static State<W> &state(i64 n, int which) {
  static State<W> s[2]; auto &t = s[which];
  if ((i64)t.seen.size() != n * W) { t.seen.assign(n * W, 0); t.next.assign(n * W, 0); }
  return t;
}
// out: steps, visits, link words read, the widest front
template <int W> static void up(const Rows &r, i64 n, const i64 *cols, i64 k, State<W> &s, i64 *out) {
  std::vector<u32> front, then;
  auto give = [&](const u32 *p, i64 m, const u64 *bits) {
    for (i64 i = 0; i < m; i++) { u32 y = p[i]; if (y == 0xffffffffu) continue;
      u64 *seen = &s.seen[(i64)y * W], *next = &s.next[(i64)y * W]; u64 any = 0, had = 0, was = 0;
      for (int w = 0; w < W; w++) { u64 f = bits[w] & ~seen[w]; was |= seen[w]; had |= next[w]; seen[w] |= f; next[w] |= f; any |= f; }
      if (any) { if (!was) s.touched.push_back(y); if (!had) then.push_back(y); } } };
  for (i64 j = 0; j < k; j++) { u64 b[W] = {}; b[j >> 6] |= 1ull << (j & 63); Row q = row(r, marks, cols[j]); out[2] += q.n; give(q.p, q.n, b); }
  while (!then.empty()) { front.swap(then); then.clear(); out[0]++; out[1] += front.size(); if ((i64)front.size() > out[3]) out[3] = front.size();
    for (u32 x : front) { u64 b[W]; memcpy(b, &s.next[(i64)x * W], sizeof b); memset(&s.next[(i64)x * W], 0, sizeof b);
      Row q = row(r, marks, x); out[2] += q.n; give(q.p, q.n, b); } }
}
template <int W> static i64 both(const Rows *r, i64 n, const i64 *cols, i64 k, u32 *who, i64 *change, i64 *out) {
  std::unordered_map<u32, int> col; for (i64 j = 0; j < k; j++) col[cols[j]] = j;
  i64 m = 0; static std::vector<i64> sum; if ((i64)sum.size() != n) sum.assign(n, 0);
  for (int t = 0; t < 2; t++) {
    auto &s = state<W>(n, t); for (i64 i = 0; i < r[t].lists; i++) marks[r[t].who[i]] = i;
    up<W>(r[t], n, cols, k, s, out + 4 * t); for (i64 i = 0; i < r[t].lists; i++) marks[r[t].who[i]] = -1;
    for (u32 p : s.touched) { i64 c = 0; for (int w = 0; w < W; w++) c += __builtin_popcountll(s.seen[(i64)p * W + w]);
      auto it = col.find(p); if (it != col.end()) { int j = it->second;        // the loop test: only for rows that are columns too
        for (int w = 0; w < W; w++) for (u64 v = s.seen[(i64)p * W + w]; v; v &= v - 1) { u32 d = cols[64 * w + __builtin_ctzll(v)];
          if (s.seen[(i64)d * W + (j >> 6)] >> (j & 63) & 1) c--; } }
      if (c) { if (!sum[p]) who[m++] = p; sum[p] += t ? c : -c; if (!sum[p]) { /* stays in who */ sum[p] = 0; } } }
  }
  for (int t = 0; t < 2; t++) { auto &s = state<W>(n, t); for (u32 p : s.touched) memset(&s.seen[(i64)p * W], 0, 8 * W); s.touched.clear(); }
  i64 o = 0; for (i64 i = 0; i < m; i++) { i64 c = sum[who[i]]; sum[who[i]] = 0; if (c) { who[o] = who[i]; change[o++] = c; } }
  return o;
}
extern "C" i64 down(const Rows *r, i64 n, const i64 *seeds, i64 k, i64 most, i64 *cols) {     // one bit: a set
  if ((i64)marks.size() != n) marks.assign(n, -1);
  for (i64 i = 0; i < r->lists; i++) marks[r->who[i]] = i;
  static std::vector<char> seen; if ((i64)seen.size() != n) seen.assign(n, 0);
  i64 m = 0; bool full = false;
  for (i64 j = 0; j < k && !full; j++) if (!seen[seeds[j]]) { if (m == most) { full = true; break; } seen[seeds[j]] = 1; cols[m++] = seeds[j]; }
  for (i64 i = 0; i < m && !full; i++) { Row q = row(*r, marks, cols[i]);
    for (i64 a = 0; a < q.n; a++) { u32 y = q.p[a]; if (y == 0xffffffffu || seen[y]) continue; if (m == most) { full = true; break; } seen[y] = 1; cols[m++] = y; } }
  for (i64 i = 0; i < m; i++) seen[cols[i]] = 0;
  for (i64 i = 0; i < r->lists; i++) marks[r->who[i]] = -1;
  return full ? -1 : m;
}
extern "C" i64 change(const Rows *r, i64 n, const i64 *cols, i64 k, u32 *who, i64 *much, i64 *out) {
  if ((i64)marks.size() != n) marks.assign(n, -1);
  if (k <= 64) return both<1>(r, n, cols, k, who, much, out);
  if (k <= 256) return both<4>(r, n, cols, k, who, much, out);
  if (k <= 1024) return both<16>(r, n, cols, k, who, much, out);
  return -1;
}
