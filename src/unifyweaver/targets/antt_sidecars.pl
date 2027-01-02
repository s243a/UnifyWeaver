:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
:- module(antt_sidecars, [antt_sidecar_package/3]).
:- use_module(library(apply), [maplist/2]).

%% antt_sidecar_package(+Profile, +SourceText, -Package)
% Explicit standalone mathematical model, not a registered executable target.
% Reads exactly two clauses as data; never calls or installs source predicates.
% On refusal throw refused(Reason), leaving a plain output variable unbound.
% Returns only fixed relative filenames and text; never writes any files.
antt_sidecar_package(Profile, SourceText, Package) :-
    require((var(Package), \+ attvar(Package)), output_must_be_variable),
    profile_shape(Profile, BaseValue, Op, ShapeRefusal),
    classify_recursion(SourceText, Name, BaseValue, Op, ShapeRefusal),
    profile_members(Profile, Project, Model, Consumer),
    Package = package(Name/2, Profile,
        [file('antt-project.json', Project),
         file('src/Lib.antt', "pub mod Model\nmod Consumer\n"),
         file('src/Model.antt', Model),
         file('src/Consumer.antt', Consumer)]).

require(Goal, Reason) :-
    ( once(Goal) -> true ; throw(refused(Reason)) ).

% Identity checks refuse unbound or attributed profiles without binding them.
% The two profiles are closed cases, not a generic source or operator API.
profile_shape(Profile, Base, Op, Refusal) :-
    ( Profile == factorial_nat ->
        Base = 1, Op = (*), Refusal = unsupported_factorial_shape
    ; Profile == sum_to_nat ->
        Base = 0, Op = (+), Refusal = unsupported_sum_to_shape
    ; throw(refused(unknown_profile))
    ).

profile_members(factorial_nat,
        "{\"name\":\"uwfactorial\",\"src\":\"src\",\"mounts\":{\"std\":\"../std\"}}\n",
        Model, Consumer) :-
    model_text(Model),
    consumer_text(Consumer).
profile_members(sum_to_nat,
        "{\"name\":\"uwsumto\",\"src\":\"src\",\"mounts\":{\"std\":\"../std\"}}\n",
        Model, Consumer) :-
    sum_model_text(Model),
    sum_consumer_text(Consumer).

classify_recursion(Text, Name, BaseValue, Op, ShapeRefusal) :-
    require(string(Text), source_must_be_string),
    string_length(Text, Length),
    require(Length =< 16384, source_too_large),
    catch(setup_call_cleanup(open_string(Text, S), read_two(S, Base, Rec), close(S)),
          error(syntax_error(_), _), throw(refused(syntax_error))),
    require((compound(Base), compound_name_arity(Base, Name, 2)), base_fact_required),
    require(safe_name(Name), unsafe_predicate_name),
    require(\+ current_predicate(system:Name/2), system_predicate_collision),
    % Match the complete ordered AST modulo alpha-renaming.  =@= never
    % fills in a missing source term or changes variable aliasing.
    BasePattern =.. [Name, 0, BaseValue],
    RecHead =.. [Name, N, F],
    Call =.. [Name, N1, F1],
    Combine =.. [Op, N, F1],
    RecPattern = (RecHead :- N > 0, N1 is N - 1, Call, F is Combine),
    require([Base, Rec] =@= [BasePattern, RecPattern], ShapeRefusal).

read_two(S, Base, Rec) :-
    read_plain(S, Base),
    require(Base \== end_of_file, missing_base),
    read_plain(S, Rec),
    require(Rec \== end_of_file, missing_recursive_clause),
    read_plain(S, Third),
    require(Third == end_of_file, extra_term),
    % A literal end_of_file. read from the string is not physical EOF.
    stream_property(S, end_of_stream(Eof)),
    require(memberchk(Eof, [at, past]), literal_eof_term).

read_plain(S, Term) :-
    read_term(S, Term, [syntax_errors(error), module(antt_sidecars),
                        quasi_quotations(Quasi), cycles(false)]),
    require(Quasi == [], quasi_quotation).

safe_name(Name) :-
    atom(Name),
    atom_codes(Name, [C|Cs]),
    ascii_lower(C),
    length(Cs, N), N =< 63,
    maplist(name_char, Cs).
ascii_lower(C) :- C >= 0'a, C =< 0'z.
name_char(C) :- ascii_lower(C), !.
name_char(C) :- C >= 0'A, C =< 0'Z, !.
name_char(C) :- C >= 0'0, C =< 0'9, !.
name_char(0'_).

% Names are fixed rather than interpolated from Prolog. Each package has one
% source predicate, carried in the package metadata, and one mathematical model.
% std.Nat is the inductive Nat library; this is not RattleIntegers/int64.
model_text("from std.Nat use zero, suc, ℕ, ◌*◌
from std.Path use refl, ◌≡◌

pub factorial : ℕ → ℕ
factorial zero = suc zero
factorial (suc n) = suc n * factorial n

pub factorial_base : factorial zero ≡ suc zero
unfolding factorial
factorial_base = refl

pub factorial_suc : (n : ℕ) → factorial (suc n) ≡ suc n * factorial n
unfolding factorial
factorial_suc n = refl
").

consumer_text("from std.Nat use zero, suc, ℕ, ◌*◌
from std.Path use ◌≡◌
from uwfactorial.Model use factorial, factorial_base, factorial_suc

base_again : factorial zero ≡ suc zero
base_again = factorial_base

suc_again : (n : ℕ) → factorial (suc n) ≡ suc n * factorial n
suc_again n = factorial_suc n
").

% Exact mathematical sum of n, n-1, ..., 0. The source pattern preserves
% operand order deliberately; no algebraic rewriting or inference is used.
sum_model_text("from std.Nat use zero, suc, ℕ, ◌+◌
from std.Path use refl, ◌≡◌

pub sum_to : ℕ → ℕ
sum_to zero = zero
sum_to (suc n) = suc n + sum_to n

pub sum_to_base : sum_to zero ≡ zero
unfolding sum_to
sum_to_base = refl

pub sum_to_suc : (n : ℕ) → sum_to (suc n) ≡ suc n + sum_to n
unfolding sum_to
sum_to_suc n = refl
").

sum_consumer_text("from std.Nat use zero, suc, ℕ, ◌+◌
from std.Path use ◌≡◌
from uwsumto.Model use sum_to, sum_to_base, sum_to_suc

base_again : sum_to zero ≡ zero
base_again = sum_to_base

suc_again : (n : ℕ) → sum_to (suc n) ≡ suc n + sum_to n
suc_again n = sum_to_suc n
").
