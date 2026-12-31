sum_to(0, 0).
sum_to(N, S) :- N > 0, N1 is N - 1, sum_to(N1, S1), S is N + S1.
