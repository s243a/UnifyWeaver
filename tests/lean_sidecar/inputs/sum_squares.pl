sum_squares([], Acc, Acc).
sum_squares([H|T], Acc, S) :- Acc1 is Acc + H * H, sum_squares(T, Acc1, S).
