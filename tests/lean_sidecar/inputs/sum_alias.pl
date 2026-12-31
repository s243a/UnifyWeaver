sum_alias([], Seed, Seed).
sum_alias([X|Xs], Seed, Out) :- Next is Seed + X, sum_alias(Xs, Next, Out).
