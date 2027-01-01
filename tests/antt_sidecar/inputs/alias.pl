factAlias(0, 1).
factAlias(A, B) :- A > 0, C is A - 1, factAlias(C, D), B is A * D.
