sumsq_alias([], Seed, Seed).
sumsq_alias([X|Xs], Seed, Out) :- Next is Seed + X * X, sumsq_alias(Xs, Next, Out).
