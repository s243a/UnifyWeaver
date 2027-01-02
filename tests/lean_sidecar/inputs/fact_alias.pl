fact_alias(0, 1).
fact_alias(K, Out) :- K > 0, J is K - 1, fact_alias(J, Prev), Out is K * Prev.
