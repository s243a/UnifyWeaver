% route_demo_spec.pl - a small spec that needs both routes, and has
% predicates that neither route can take today.

setting(scale, 2.0).

% --- array rules: the direct route ---
scaled(X, Y) :- setting(scale, S), ew(Y, X * S).
shifted(X, Y) :- scaled(X, Z), ew(Y, Z + 1.0).

% --- symbolic, one clause each: Circuit IR only ---
default_leak(uniform).
default_readout(readout(current, with_prior)).
reranker_choice(L, R) :- default_leak(L), default_readout(R).
wrap(X, pair(X, [X])).

% --- out of reach of both ---
color(red).                                       % two clauses: needs choice points
color(green).
double(X, Y) :- Y is X * 2.                       % arithmetic
mixed(X, Y) :- default_leak(_), ew(Y, X * 2.0).   % a symbolic goal and an array goal in one rule
uses_mixed(X, Y) :- mixed(X, Z), ew(Y, Z + 1.0).  % an array rule, but it calls one that is out of reach
