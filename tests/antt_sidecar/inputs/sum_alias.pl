sumAlias(0, 0).
sumAlias(A, B) :- A > 0, C is A - 1, sumAlias(C, D), B is A + D.
