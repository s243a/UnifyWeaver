% Negative control: real refutation is lost when support also exists.
supported(Q) :- evidence(positive, Q).
contradicted(Q) :- evidence(negative, Q), \+ supported(Q).
