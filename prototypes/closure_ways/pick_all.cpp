// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// How long one processor takes to pick every category's closest parent from the padded rows
// (docs/proposals/CLOSURE_WAYS_COMPARED.md, section 3). Reads p_at, p_used, p_to, p_degree, p_spans and
// p_want, 32-bit words as ptx_sweep_diffs.Live has them, from the current folder.
//   g++ -O3 -march=native -fopenmp pick_all.cpp

#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
typedef uint32_t u32;

static std::vector<u32> words(const char *name) {
    FILE *f = fopen(name, "rb");
    if (!f) { perror(name); exit(2); }
    fseek(f, 0, SEEK_END);
    std::vector<u32> v(ftell(f) / 4);
    rewind(f);
    if (fread(v.data(), 4, v.size(), f) != v.size()) exit(2);
    fclose(f);
    return v;
}

int main() {
    const std::vector<u32> at = words("p_at"), used = words("p_used"), to = words("p_to"), degree = words("p_degree"),
                           spans = words("p_spans"), want = words("p_want");
    std::vector<u32> picks(at.size());
    for (int threads : {1, 4}) {
        omp_set_num_threads(threads);
        std::vector<double> ms;
        for (int run = 0; run < 7; run++) {
            const double begun = omp_get_wtime();
#pragma omp parallel for schedule(static)
            for (size_t x = 0; x < at.size(); x++) {
                u32 best = 0, least = ~0u;
                for (u32 i = at[x]; i < at[x] + used[x]; i++) {
                    const u32 p = to[i];                            // ~0 is a gap
                    if (p == ~0u || degree[p] < 2 || degree[p] > 32 || spans[p] >= least) continue;
                    least = spans[p];
                    best = p + 1;
                }
                picks[x] = best;
            }
            ms.push_back(1e3 * (omp_get_wtime() - begun));
        }
        std::sort(ms.begin(), ms.end());
        printf("%d threads: %.1f ms, %.1f to %.1f, %s\n", threads, ms[3], ms[0], ms[6], picks == want ? "right" : "WRONG");
    }
}
