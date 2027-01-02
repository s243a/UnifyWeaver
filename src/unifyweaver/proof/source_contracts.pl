:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Testable, standalone source-contract pilot. No default compiler integration.
:- module(source_contracts, [
    validate_source_contract/5,
    sample_contract_model/6
]).
:- use_module(library(apply), [maplist/2]).
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).

% Only trusted internal validation goals are passed to require/2.
require(Goal, Reason) :-
    ( once(Goal) -> true ; throw(refused(Reason)) ).

fresh_plain(Var) :- var(Var), \+ attvar(Var).

%% validate_source_contract(+Module, +PI, +SourceBytes, +MetadataBytes, -Record)
% Module is an explicit *logical* identity, not a loaded Prolog module.
% Both byte lists are bounded ASCII data, never consulted or executed.
% The two closed cases accept only the exact sum_to/2 and
% sum_squares_to/2 recurrences and their typed mathematical identities.
% A fresh plain output is bound only last.
% The candidate record is not a theorem, capability, or trusted certificate.
validate_source_contract(Module, PI, SourceBytes, MetadataBytes, Record) :-
    require(fresh_plain(Record), output_must_be_fresh_plain),
    require(contract_identity(Module, ExpectedPI, Model), unsupported_logical_module),
    require(PI == ExpectedPI, unsupported_predicate),
    data_text(source, SourceBytes, Source),
    data_text(metadata, MetadataBytes, Metadata),
    parse_terms(metadata, Metadata, 1, [Term]),
    require((ground(Term), acyclic_term(Term)), metadata_must_be_ground),
    require(Term = proof_contract(v1,
                   source(logical_module(MetaModule), MetaPI, sha256(DeclaredHash)),
                   mode(Mode), scope(Scope), ensures(Prop)),
            unsupported_metadata_schema),
    require(MetaModule == Module, metadata_module_mismatch),
    require(MetaPI == PI, metadata_predicate_mismatch),
    require(valid_sha256(DeclaredHash), malformed_source_hash),
    sha_hash(SourceBytes, Digest, [algorithm(sha256), encoding(octet)]),
    hash_atom(Digest, Hash),
    require(Hash == DeclaredHash, source_hash_mismatch),
    require(Mode == [in(ground,nat),out(fresh,nat)], unsupported_mode),
    require(Scope == one_answer, unsupported_requested_scope),
    require(typed_proposition(Prop), unsupported_proposition),
    require(contract_proposition(Model, Prop), unsupported_postcondition),
    parse_terms(source, Source, 2, [Base, Rec]),
    validate_shape(Model, Base, Rec),
    Record = contract_candidate(v1,
        source(logical_module(Module), PI, sha256(Hash)),
        mode(Mode), requested_scope(Scope), ensures(Prop),
        model(Model),
        evidence(exact_clause_shape),
        status(source_proof(not_proved), lowering_proof(not_proved),
               target_safety(not_checked), admission(not_admitted))).

% Identity is selected by strict comparison, never by binding a caller term.
contract_identity(Module, sum_to/2, sum_to_nat_v1) :-
    Module == sum_to_pilot.
contract_identity(Module, sum_squares_to/2, sum_squares_to_nat_v1) :-
    Module == sum_squares_to_pilot.

validate_shape(sum_to_nat_v1, Base, Rec) :-
    require(exact_sum_to(Base, Rec), unsupported_sum_to_shape).
validate_shape(sum_squares_to_nat_v1, Base, Rec) :-
    require(exact_sum_squares_to(Base, Rec), unsupported_sum_squares_to_shape).

% This API accepts bytes rather than file paths or arbitrary Prolog terms.
% The ASCII-only pilot fixes the exact encoding (no newline or Unicode
% normalization). A future version may explicitly admit UTF-8.
data_text(Kind, Bytes, Text) :-
    bounded_bytes(Kind, Bytes, 16384),
    string_codes(Text, Bytes).

% Walk at most the budgeted number of list cells, without instantiating
% an open tail, reading nested terms, or traversing an arbitrary/cyclic
% caller term with length/2. A cycle of byte cells hits the same budget
% as an oversized list; neither reaches conversion or parsing.
bounded_bytes(Kind, Bytes, Remaining) :-
    ( Bytes == [] -> true
    ; require(Remaining > 0, bytes_too_large_or_cyclic(Kind)),
      require((nonvar(Bytes), Bytes = [Byte|Tail], nonvar(Byte)),
              bytes_must_be_ground_list(Kind)),
      require(ascii_text_byte(Byte), unsupported_text_byte(Kind)),
      Next is Remaining - 1,
      bounded_bytes(Kind, Tail, Next)
    ).

ascii_text_byte(B) :-
    integer(B),
    ( B == 9 ; B == 10 ; B == 13 ; B >= 32, B =< 126 ), !.

valid_sha256(Hash) :-
    atom(Hash), atom_codes(Hash, Codes), length(Codes, 64),
    maplist(hex_lower, Codes).
hex_lower(C) :- C >= 0'0, C =< 0'9, !.
hex_lower(C) :- C >= 0'a, C =< 0'f.

% A fixed parser module, ordinary SWI operator context, no consult or
% expansion. Collecting quasi quotations prevents their handlers running.
% Reject cyclic-term syntax and require physical, parser-synthesized EOF,
% not a literal end_of_file term, even if its read exhausts the stream.
parse_terms(Kind, Text, Count, Terms) :-
    string_length(Text, Length),
    catch(setup_call_cleanup(open_string(Text, Stream),
                             read_exact(Kind, Stream, Length, Count, Terms),
                             close(Stream)),
          error(syntax_error(_), _), throw(refused(syntax_error(Kind)))).

read_exact(Kind, Stream, Length, 0, []) :- !,
    read_plain(Kind, Stream, End, Position),
    require(End == end_of_file, extra_term(Kind)),
    stream_property(Stream, end_of_stream(Eof)),
    require((memberchk(Eof, [at,past]),
             synthetic_eof_position(Position, Length)),
            literal_eof_term(Kind)).
read_exact(Kind, Stream, Length, Count, [Term|Terms]) :-
    read_plain(Kind, Stream, Term, _),
    require(Term \== end_of_file, missing_term(Kind)),
    Remaining is Count - 1,
    read_exact(Kind, Stream, Length, Remaining, Terms).

% On pinned SWI 9.2.9, read_term/3 reports a synthesized EOF atom
% with a fictional span starting at the text boundary (one character
% before or at its length) and ending beyond it. A literal token has
% an in-text span, even with trailing layout. State alone is not a
% safe discriminator. Reject ambiguous or changed parser behavior
% rather than treating an arbitrary/positionless EOF atom as physical.
synthetic_eof_position(Position, Length) :-
    nonvar(Position),
    Position = Start-End,
    integer(Length), Length > 0,
    integer(Start), integer(End),
    Start >= 0, Start >= Length - 1, Start =< Length,
    End =:= Start + 11, End > Length.

read_plain(Kind, Stream, Term, Position) :-
    read_term(Stream, Term,
        [syntax_errors(error), module(source_contracts),
         quasi_quotations(Quasi), cycles(false),
         subterm_positions(Position)]),
    require(Quasi == [], quasi_quotation(Kind)).

% Use the same whole-AST variant check as antt_sidecars, deliberately
% duplicating only this tiny fixed matcher while the target drafts are
% separate. Neither emitter is a dependency; later adapters can share it.
exact_sum_to(Base, Rec) :-
    [Base, Rec] =@=
        [sum_to(0, 0),
         (sum_to(N, S) :- N > 0, N1 is N - 1, sum_to(N1, S1), S is N + S1)].

exact_sum_squares_to(Base, Rec) :-
    [Base, Rec] =@=
        [sum_squares_to(0, 0),
         (sum_squares_to(N, S) :- N > 0, N1 is N - 1, sum_squares_to(N1, S1), S is N * N + S1)].

% eq is a mathematical proposition, never a Prolog goal. Its expression
% children have Nat type; references must match the fixed mode positions.
% Only nonnegative literals, addition and multiplication are admitted.
% Depth is independently bounded even though the exact formula is smaller.
typed_proposition(eq(L, R)) :-
    nat_expr(L, 8),
    nat_expr(R, 8).

nat_expr(E, Depth) :-
    Depth > 0,
    ( integer(E) -> E >= 0
    ; E == input(1) -> true
    ; E == output(2) -> true
    ; compound(E),
      compound_name_arguments(E, Op, [L,R]),
      memberchk(Op, [add,mul]),
      Next is Depth - 1,
      nat_expr(L, Next), nat_expr(R, Next)
    ).

contract_proposition(sum_to_nat_v1, Prop) :-
    triangular_proposition(Prop).
contract_proposition(sum_squares_to_nat_v1, Prop) :-
    Prop == eq(mul(6,output(2)),
               mul(mul(input(1),add(input(1),1)),add(mul(2,input(1)),1))).

triangular_proposition(Prop) :-
    Prop == eq(mul(2,output(2)),mul(input(1),add(input(1),1))).

%% sample_contract_model(+Module, +PI, +SourceBytes, +MetadataBytes,
%%                       +Args, -Sample)
% Revalidate the bytes (do not trust a caller-supplied candidate record).
% Args describes the supported call mode: [ground Nat, fresh plain output].
% The output slot is never bound or invoked. Model evaluation is pure,
% finite and restricted to 0..256; this bound is only a sample budget.
% Sample is model evidence, not a proof of source semantics or termination.
sample_contract_model(Module, PI, SourceBytes, MetadataBytes, Args, Sample) :-
    require(fresh_plain(Sample), output_must_be_fresh_plain),
    require((nonvar(Args), Args = [N|Tail], nonvar(Tail),
             Tail = [ResultSlot|End], End == []), unsupported_call_arity),
    require((integer(N), N >= 0), unsupported_call_input),
    require((fresh_plain(ResultSlot), ResultSlot \== Sample),
            unsupported_call_output),
    require(N =< 256, model_sample_budget),
    validate_source_contract(Module, PI, SourceBytes, MetadataBytes, Record),
    Record = contract_candidate(v1, source(_,_,sha256(Hash)), _, _,
                                ensures(Prop), model(Model), _, _),
    sample_model(Model, N, S),
    require(model_holds(Prop, N, S), model_postcondition_failed),
    Sample = contract_model_sample(source_hash(sha256(Hash)),
            input(N), model_output(S), proposition_holds(true),
            evidence(finite_model_only), source_proof(not_proved)).

% This is the pilot's mathematical recurrence, not an invocation of
% the supplied source predicate or any caller/module procedure.
sample_model(sum_to_nat_v1, N, S) :- sum_model(N, S).
sample_model(sum_squares_to_nat_v1, N, S) :- square_sum_model(N, S).

square_sum_model(0, 0) :- !.
square_sum_model(N, S) :-
    N > 0,
    Prev is N - 1,
    square_sum_model(Prev, T),
    S is N * N + T.

sum_model(0, 0) :- !.
sum_model(N, S) :-
    N > 0,
    Prev is N - 1,
    sum_model(Prev, T),
    S is N + T.

% No eval of arbitrary operator terms. Each supported AST node is explicit;
% the proposition is checked after evaluating the two unbounded integers.
model_holds(eq(L,R), N, S) :-
    model_nat(L, N, S, LV),
    model_nat(R, N, S, RV),
    LV =:= RV.
model_nat(E, _, _, E) :- integer(E), E >= 0, !.
model_nat(input(1), N, _, N) :- !.
model_nat(output(2), _, S, S) :- !.
model_nat(add(L,R), N, S, V) :-
    model_nat(L,N,S,LV), model_nat(R,N,S,RV), V is LV+RV.
model_nat(mul(L,R), N, S, V) :-
    model_nat(L,N,S,LV), model_nat(R,N,S,RV), V is LV*RV.
