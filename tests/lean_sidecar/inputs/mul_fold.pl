mul_fold([], Acc, Acc).
mul_fold([H|T], Acc, S) :- Acc1 is Acc * H, mul_fold(T, Acc1, S).
