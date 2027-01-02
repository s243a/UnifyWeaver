// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// How long a processor takes to pick closest parents from the padded rows, for all categories and for those
// of one move (docs/proposals/CLOSURE_WAYS_COMPARED.md, section 3). Run it in the folder of pick_lists.py.
//   g++ -O3 -march=native -fopenmp -o picks picks.cpp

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

static void say(const char *what, std::vector<double> ms) {
    std::sort(ms.begin(), ms.end());
    printf("%s: median %.2f ms, 90%% %.2f, most %.2f\n", what, ms[ms.size() / 2], ms[ms.size() * 9 / 10], ms.back());
}

int main() {
    const std::vector<u32> at = words("at"), used = words("used"), to = words("to"), degree = words("degree"),
                           spans = words("spans"), lists = words("lists");
    const auto pick = [&](size_t x) {
        u32 best = 0, least = ~0u;
        for (u32 i = at[x]; i < at[x] + used[x]; i++) {
            const u32 p = to[i];                                    // ~0 is a gap
            if (p == ~0u || degree[p] < 2 || degree[p] > 32 || spans[p] >= least) continue;
            least = spans[p];
            best = p + 1;
        }
        return best;
    };
    std::vector<u32> all(at.size()), some(at.size());
    for (int threads : {1, 4}) {
        omp_set_num_threads(threads);
        std::vector<double> ms;
        for (int run = 0; run < 7; run++) {
            const double begun = omp_get_wtime();
#pragma omp parallel for schedule(static)
            for (size_t x = 0; x < at.size(); x++) all[x] = pick(x);
            ms.push_back(1e3 * (omp_get_wtime() - begun));
        }
        say(threads == 1 ? "all, 1 thread" : "all, 4 threads", ms);
    }
    std::vector<char> other(256 << 20);                             // read between two lists, to clear the caches
    std::vector<double> ms;
    size_t wrong = 0;
    for (size_t i = 0; i < lists.size();) {
        const size_t k = lists[i++];
        for (size_t j = 0; j < other.size(); j += 64) other[j]++;
        const double begun = omp_get_wtime();
        for (size_t j = i; j < i + k; j++) some[lists[j]] = pick(lists[j]);
        ms.push_back(1e3 * (omp_get_wtime() - begun));
        for (size_t j = i; j < i + k; j++) wrong += some[lists[j]] != all[lists[j]];
        i += k;
    }
    say("one move's, 1 thread", ms);
    printf("%zu of them wrong\n", wrong);
    return wrong > 0;
}
