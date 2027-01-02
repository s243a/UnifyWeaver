:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
:- module(test_antt_sidecar, []).
:- use_module('../../src/unifyweaver/targets/antt_sidecars').
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(lists), [member/2, append/3, nth0/3]).
:- use_module(library(apply), [maplist/2]).
:- initialization(main, main).

% Only fixed trusted repository fixtures are executed in this test oracle.
% No supplied source is consulted in the emitter.
:- consult('inputs/factorial.pl').
:- consult('inputs/alias.pl').

main :-
    current_prolog_flag(argv, Args),
    catch(run(Args), Error, (print_message(error, Error), halt(1))),
    !, halt(0).
main :- halt(1).

run([Parser]) :-
    source_file(test_antt_sidecar:run(_), This),
    file_directory_name(This, Dir),
    current_prolog_flag(version_data, Version), writeln(Version),
    file_text(Dir, 'inputs/factorial.pl', Source),
    file_text(Dir, 'inputs/alias.pl', Alias),
    antt_sidecar_package(factorial_nat, Source, MainPackage),
    must(ground(MainPackage), ground_package),
    must(MainPackage = package(factorial/2, factorial_nat, Files), canonical_package),
    expect_paths(Files),
    forall(member(file(Rel, Text), Files), golden(Dir, Rel, Text)),
    antt_sidecar_package(factorial_nat, Alias, AliasPackage),
    must(AliasPackage = package(factAlias/2, factorial_nat, AliasFiles), alias_package),
    must(Files == AliasFiles, alias_model_bytes),
    string_concat("% comment\n", Source, Commented0),
    string_concat(Commented0, "\n% end comment", Commented),
    antt_sidecar_package(factorial_nat, Commented, C),
    must(C == package(factorial/2, factorial_nat, Files), whitespace_model_bytes),
    findall(P, antt_sidecar_package(factorial_nat, Source, P), All),
    must(All == [package(factorial/2, factorial_nat, Files)], deterministic),
    % Boundary name, exactly 64 ASCII characters.
    length(Codes, 64), maplist(=(0'a), Codes), atom_codes(LongName, Codes),
    format(string(LongSource),
           '~w(0,1). ~w(N,F):-N>0,N1 is N-1,~w(N1,F1),F is N*F1.',
           [LongName, LongName, LongName]),
    antt_sidecar_package(factorial_nat, LongSource, LongPackage),
    must(LongPackage = package(LongName/2, factorial_nat, LongFiles), long_package),
    must(LongFiles == Files, boundary_name_model_bytes),
    writeln('EMISSION: 5 positive/determinism cases; 4 golden members; alias bytes identical'),
    findall(Label-Bad, bad_source(Label, Bad), Negatives),
    forall(member(Label-Bad, Negatives),
           refused(Label, antt_sidecar_package(factorial_nat, Bad, _))),
    length(Negatives, Count),
    format('SOURCE: ~d refusal fixtures~n', [Count]),
    extra_refusals(Source),
    oracle_rows(Rows),
    format('FINITE SWI ORACLE: ~d exact rows (not AnTT evaluation)~n', [Rows]),
    % A pinned external Maraca parser must be supplied; missing is failure.
    use_module(Parser, []),
    forall((member(file(Rel, Text), Files), sub_atom(Rel, _, 5, 0, '.antt')),
           syntax_ok(Rel, Text)),
    member(file('src/Model.antt', Model), Files),
    file_text(Dir, 'controls/false_theorem.antt', False),
    file_text(Dir, 'controls/wrong_base.antt', Wrong),
    file_text(Dir, 'controls/broken_syntax.antt', Broken),
    replace_once(Model, "pub factorial_base : factorial zero ≡ suc zero",
                        "pub factorial_base : factorial zero ≡ zero", False),
    replace_once(Model, "factorial zero = suc zero\n",
                        "factorial zero = suc (suc zero)\n", Wrong),
    syntax_ok(false_theorem, False),
    syntax_ok(wrong_base, Wrong),
    antt_syntax:antt_check_text(Broken, BrokenResult),
    must((BrokenResult = refused(_,_) ; BrokenResult = lex_error(_,_,_) ;
          BrokenResult = layout_error(_,_,_)), broken_syntax),
    format('MARACA: syntax rejection for broken control: ~q~n', [BrokenResult]),
    writeln('MARACA: 3 emitted files + 2 false proof controls syntax-ok; 1 syntax-broken control rejected'),
    writeln('NO ANTT CHECKER RUN. No theorem acceptance or theorem-stage rejection established.').
run(_) :- throw(error(test_usage('Supply exact pinned maraca-pl/prolog/antt_syntax.pl'), _)).

must(Goal, Label) :- (once(Goal) -> true ; throw(error(test_failed(Label), _))).

file_text(Dir, Rel, Text) :-
    atomic_list_concat([Dir, '/', Rel], Path),
    read_file_to_string(Path, Text, [encoding(utf8)]).

expect_paths(Files) :-
    findall(Rel, member(file(Rel,_),Files), Names),
    must(Names == ['antt-project.json','src/Lib.antt','src/Model.antt','src/Consumer.antt'],
         relative_members).
golden(Dir, Rel, Text) :-
    atom_concat('golden/', Rel, Golden),
    file_text(Dir, Golden, Expected),
    must(Text == Expected, golden(Rel)).

refused(Label, Goal) :-
    catch((Goal -> Outcome = success ; Outcome = failure),
          refused(Reason), Outcome = refused(Reason)),
    must(Outcome = refused(_), refusal(Label, Outcome)).

check_unbound(Var) :- var(Var), \+ attvar(Var).
extra_refusals(Source) :-
    refused(unknown_profile, antt_sidecar_package(factorial_i64, Source, A)),
    must(check_unbound(A), no_partial_package),
    refused(variable_profile, antt_sidecar_package(_, Source, _)),
    refused(non_string, antt_sidecar_package(factorial_nat, 123, _)),
    length(Codes, 16385), maplist(=(0'a), Codes), string_codes(Big, Codes),
    refused(oversize, antt_sidecar_package(factorial_nat, Big, _)),
    refused(bound_output, antt_sidecar_package(factorial_nat, Source, nonsense)),
    nb_setval(antt_callback, false),
    put_attr(Out, test_antt_sidecar, marker),
    refused(attributed_output, antt_sidecar_package(factorial_nat, Source, Out)),
    must((get_attr(Out,test_antt_sidecar,marker), nb_getval(antt_callback,false)),
         attributed_output_preserved),
    del_attr(Out,test_antt_sidecar),
    nb_setval(antt_directive, false),
    refused(directive_execution, antt_sidecar_package(factorial_nat,
        ":- nb_setval(antt_directive,true). f(0,1). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1.", _)),
    must(nb_getval(antt_directive,false), no_directive_execution),
    writeln('API: 7 refusal cases; attributed-output callback not run; directive not run').
attr_unify_hook(_, _) :- nb_setval(antt_callback, true).

bad_source(empty, "").
bad_source(one_clause, "f(0,1).").
bad_source(wrong_zero, "f(1,1). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1.").
bad_source(wrong_base, "f(0,2). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1.").
bad_source(float_base, "f(0,1.0). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1.").
bad_source(variable_base, "f(0,X). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1.").
bad_source(rule_base, "f(0,1):-true. f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1.").
bad_source(wrong_guard, "f(0,1). f(N,F):-N>=0,N1 is N-1,f(N1,F1),F is N*F1.").
bad_source(no_guard, "f(0,1). f(N,F):-N1 is N-1,f(N1,F1),F is N*F1.").
bad_source(guard_reversed, "f(0,1). f(N,F):-0<N,N1 is N-1,f(N1,F1),F is N*F1.").
bad_source(wrong_decrement, "f(0,1). f(N,F):-N>0,N1 is N-2,f(N1,F1),F is N*F1.").
bad_source(float_decrement, "f(0,1). f(N,F):-N>0,N1 is N-1.0,f(N1,F1),F is N*F1.").
bad_source(decrement_alias, "f(0,1). f(N,F):-N>0,N is N-1,f(N,F1),F is N*F1.").
bad_source(recursive_name, "f(0,1). f(N,F):-N>0,N1 is N-1,g(N1,F1),F is N*F1.").
bad_source(wrong_recursive_arg, "f(0,1). f(N,F):-N>0,N1 is N-1,f(N,F1),F is N*F1.").
bad_source(head_alias, "f(0,1). f(N,N):-N>0,N1 is N-1,f(N1,F1),N is N*F1.").
bad_source(recursive_alias, "f(0,1). f(N,F):-N>0,N1 is N-1,f(N1,F),F is N*F.").
bad_source(wrong_combine, "f(0,1). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N+F1.").
bad_source(reversed_combine, "f(0,1). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is F1*N.").
bad_source(wrong_result, "f(0,1). f(N,F):-N>0,N1 is N-1,f(N1,F1),F1 is N*F1.").
bad_source(extra_goal, "f(0,1). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1,! .").
bad_source(metacall, "f(0,1). f(N,F):-N>0,N1 is N-1,call(f(N1,F1)),F is N*F1.").
bad_source(qualified_call, "f(0,1). f(N,F):-N>0,N1 is N-1,user:f(N1,F1),F is N*F1.").
bad_source(reordered_clauses, "f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1. f(0,1).").
bad_source(extra_clause, "f(0,1). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1. f(-1,0).").
bad_source(unsafe_name, "'f/evil'(0,1). 'f/evil'(N,F):-N>0,N1 is N-1,'f/evil'(N1,F1),F is N*F1.").
bad_source(uppercase_name, "'Bad'(0,1). 'Bad'(N,F):-N>0,N1 is N-1,'Bad'(N1,F1),F is N*F1.").
bad_source(non_ascii_name, "'fλ'(0,1). 'fλ'(N,F):-N>0,N1 is N-1,'fλ'(N1,F1),F is N*F1.").
bad_source(system_collision, "is(0,1). is(N,F):-N>0,N1 is N-1,is(N1,F1),F is N*F1.").
bad_source(quasi, "f(0,{|unknown||1|}). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1.").
bad_source(extra_eof, "f(0,1). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1. end_of_file. f(-1,0).").
bad_source(literal_eof_last, "f(0,1). f(N,F):-N>0,N1 is N-1,f(N1,F1),F is N*F1. end_of_file.").
bad_source(syntax_error, "f(0,1). f(N,F :- N > 0.").
bad_source(long_name, Source) :-
    length(Codes, 65), maplist(=(0'a), Codes), atom_codes(Name, Codes),
    format(string(Source), '~w(0,1). ~w(N,F):-N>0,N1 is N-1,~w(N1,F1),F is N*F1.',
           [Name,Name,Name]).

oracle_rows(52) :-
    % Explicit exact-integer values, including naturals beyond i64.
    Expected = [1,1,2,6,24,120,720,5040,40320,362880,3628800,
        39916800,479001600,6227020800,87178291200,1307674368000,
        20922789888000,355687428096000,6402373705728000,121645100408832000,
        2432902008176640000,51090942171709440000],
    findall(N-X, nth0(N,Expected,X), Rows0),
    append(Rows0,[25-15511210043330985984000000,30-265252859812191058636308480000000], Rows),
    forall(member(N-X, Rows),
        (findall(F,factorial(N,F),A), must(A == [X], oracle(factorial,N)),
         findall(F,factAlias(N,F),B), must(B == [X], oracle(factAlias,N)))),
    forall(member(N,[-2,-1]),
        (must(\+ factorial(N,_), negative(factorial,N)),
         must(\+ factAlias(N,_), negative(factAlias,N)))).

syntax_ok(Name, Text) :-
    antt_syntax:antt_check_text(Text, Result),
    must(Result == ok, syntax(Name,Result)),
    format('MARACA syntax ok: ~w~n',[Name]).

replace_once(Text, From, To, Result) :-
    string_length(From, L),
    findall(B-A, sub_string(Text,B,L,A,From), Matches),
    must(Matches = [Before-After], single_mutation(From)),
    sub_string(Text,0,Before,_,Prefix),
    sub_string(Text,_,After,0,Suffix),
    string_concat(Prefix,To,Tmp), string_concat(Tmp,Suffix,Mutated),
    must(Result == Mutated, exact_mutation(From)).
