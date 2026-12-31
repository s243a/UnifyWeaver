mul_alias([], Seed, Seed).
mul_alias([X|Xs], Seed, Out) :- Next is Seed * X, mul_alias(Xs, Next, Out).
