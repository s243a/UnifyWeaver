sub_fold([], Acc, Acc).
sub_fold([H|T], Acc, S) :- Acc1 is Acc - H, sub_fold(T, Acc1, S).
