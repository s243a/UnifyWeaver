sub_alias([], Seed, Seed).
sub_alias([X|Xs], Seed, Out) :- Next is Seed - X, sub_alias(Xs, Next, Out).
