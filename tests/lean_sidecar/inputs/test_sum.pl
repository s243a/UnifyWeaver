test_sum([], Acc, Acc).
test_sum([H|T], Acc, S) :- Acc1 is Acc + H, test_sum(T, Acc1, S).
