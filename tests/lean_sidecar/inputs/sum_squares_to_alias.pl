sum_squares_to_alias(0, 0).
sum_squares_to_alias(K, Total) :- K > 0, Next is K - 1, sum_squares_to_alias(Next, Prev), Total is K * K + Prev.
