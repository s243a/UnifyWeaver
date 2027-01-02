% Negative control: absence of support is treated as refutation.
supported(Q) :- evidence(positive, Q).
contradicted(Q) :- \+ supported(Q).
