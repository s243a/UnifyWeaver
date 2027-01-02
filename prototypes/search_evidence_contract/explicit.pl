% The source query must be ground; evidence/2 is supplied by the context.
supported(Q) :- evidence(positive, Q).
contradicted(Q) :- evidence(negative, Q).
