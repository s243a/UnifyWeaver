:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
:- module(test_antt_sum_to, []).
:- use_module('../../src/unifyweaver/targets/antt_sidecars').
:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(apply), [maplist/2]).
:- use_module(library(lists), [member/2, append/3]).
:- initialization(main, main).

% Execute only these fixed, trusted repository fixtures as finite SWI oracles.
:- consult('inputs/sum_to.pl').
:- consult('inputs/sum_alias.pl').

main :-
    current_prolog_flag(argv, Args),
    catch(run(Args), Error, (print_message(error, Error), halt(1))),
    !, halt(0).
main :- halt(1).

run([Parser]) :-
    source_file(test_antt_sum_to:run(_), This),
    file_directory_name(This, Dir),
    current_prolog_flag(version_data, Version), writeln(Version),
    file_text(Dir, 'inputs/sum_to.pl', Source),
    file_text(Dir, 'inputs/sum_alias.pl', Alias),
    file_text(Dir, 'inputs/factorial.pl', Factorial),
    antt_sidecar_package(sum_to_nat, Source, Package),
    must(ground(Package), ground_package),
    must(Package = package(sum_to/2, sum_to_nat, Files), canonical_package),
    findall(Rel, member(file(Rel,_), Files), Paths),
    must(Paths == ['antt-project.json','src/Lib.antt','src/Model.antt','src/Consumer.antt'],
         exact_members),
    forall(member(file(Rel, Text), Files), golden(Dir, Rel, Text)),
    antt_sidecar_package(sum_to_nat, Alias, AliasPackage),
    must(AliasPackage = package(sumAlias/2, sum_to_nat, AliasFiles), alias_package),
    must(AliasFiles == Files, alias_model_bytes),
    string_concat("% comment\n", Source, Commented0),
    string_concat(Commented0, "\n% end comment", Commented),
    antt_sidecar_package(sum_to_nat, Commented, C),
    must(C == Package, whitespace_model_bytes),
    findall(P, antt_sidecar_package(sum_to_nat, Source, P), All),
    must(All == [Package], deterministic),
    length(Codes,64), maplist(=(0'a),Codes), atom_codes(LongName,Codes),
    format(string(LongSource),
           '~w(0,0). ~w(N,S):-N>0,N1 is N-1,~w(N1,S1),S is N+S1.',
           [LongName,LongName,LongName]),
    antt_sidecar_package(sum_to_nat, LongSource, LongPackage),
    must(LongPackage == package(LongName/2, sum_to_nat, Files), boundary_name),
    writeln('SUM EMISSION: 5 positive/determinism cases; 4 golden members; alias bytes identical'),
    % Cross-profile input discrimination and preservation of existing bytes.
    refused(sum_as_factorial, antt_sidecar_package(factorial_nat, Source, NoFact),
            unsupported_factorial_shape, NoFact),
    refused(fact_as_sum, antt_sidecar_package(sum_to_nat, Factorial, NoSum),
            unsupported_sum_to_shape, NoSum),
    antt_sidecar_package(factorial_nat, Factorial, FPackage),
    must(FPackage = package(factorial/2, factorial_nat, FFiles), factorial_package),
    forall(member(file(FRel,FText), FFiles),
           (atom_concat('golden/', FRel, FGolden), file_text(Dir, FGolden, FExpected),
            must(FText == FExpected, original_factorial_golden(FRel)))),
    writeln('CROSS PROFILE: 2 refusals; 4 original factorial golden bytes unchanged'),
    findall(Label-Reason-Bad, bad_source(Label, Reason, Bad), Negatives),
    forall(member(Label-Reason-Bad, Negatives),
           refused(Label, antt_sidecar_package(sum_to_nat, Bad, Out), Reason, Out)),
    length(Negatives, Count),
    format('SUM SOURCE: ~d exact refusal fixtures~n',[Count]),
    extra_refusals(Source),
    oracle_rows(Rows),
    format('FINITE SWI ORACLE: ~d exact rows (not AnTT evaluation)~n',[Rows]),
    use_module(Parser, []),
    forall((member(file(Rel, Text),Files),sub_atom(Rel,_,5,0,'.antt')),syntax_ok(Rel,Text)),
    member(file('src/Model.antt',Model),Files),
    member(file('src/Consumer.antt',Consumer),Files),
    file_text(Dir,'sum_to/controls/false_theorem.antt',False),
    file_text(Dir,'sum_to/controls/wrong_base.antt',Wrong),
    file_text(Dir,'sum_to/controls/consumer_opaque.antt',Opaque),
    replace_once(Model, "pub sum_to_base : sum_to zero ≡ zero",
                 "pub sum_to_base : sum_to zero ≡ suc zero",False),
    replace_once(Model,"sum_to zero = zero\n","sum_to zero = suc zero\n",Wrong),
    mutate_once(Consumer,"from std.Path use ◌≡◌","from std.Path use refl, ◌≡◌",C1),
    replace_once(C1,"base_again = sum_to_base","base_again = refl",Opaque),
    syntax_ok(false_theorem,False), syntax_ok(wrong_base,Wrong), syntax_ok(opaque,Opaque),
    writeln('MARACA: 3 emitted files + 3 proof controls syntax-ok; grammar only'),
    writeln('NO ANTT CHECKER RUN. No mathematical proof acceptance or theorem-stage rejection established.').
run(_) :- throw(error(test_usage('Supply exact pinned maraca-pl/prolog/antt_syntax.pl'), _)).

must(Goal,Label) :- (once(Goal) -> true ; throw(error(test_failed(Label),_))).
file_text(Dir,Rel,Text) :-
    atomic_list_concat([Dir,'/',Rel],Path),
    read_file_to_string(Path,Text,[encoding(utf8)]).
golden(Dir,Rel,Text) :-
    atom_concat('sum_to/golden/',Rel,Golden),
    file_text(Dir,Golden,Expected),
    must(Text == Expected,golden(Rel)).
refused(Label,Goal,Reason,Out) :-
    catch((Goal -> Outcome = success ; Outcome = failure),
          refused(Observed), Outcome = refused(Observed)),
    must(Outcome == refused(Reason),refusal(Label,Outcome)),
    must((var(Out),\+ attvar(Out)),unbound_after_refusal(Label)).

extra_refusals(Source) :-
    refused(unknown_profile, antt_sidecar_package(sum_i64,Source,A),unknown_profile,A),
    refused(variable_profile, antt_sidecar_package(P,Source,B),unknown_profile,B),
    must(var(P),profile_unbound),
    refused(nonstring, antt_sidecar_package(sum_to_nat,123,C),source_must_be_string,C),
    length(Codes,16385), maplist(=(0'a),Codes), string_codes(Big,Codes),
    refused(oversize, antt_sidecar_package(sum_to_nat,Big,D),source_too_large,D),
    catch((antt_sidecar_package(sum_to_nat,Source,nonsense) -> R = success ; R = failure),
          refused(RO), R = refused(RO)),
    must(R == refused(output_must_be_variable), bound_output),
    nb_setval(sum_to_callback,false),
    put_attr(Out,test_antt_sum_to,marker),
    catch((antt_sidecar_package(sum_to_nat,Source,Out) -> AOut = success ; AOut = failure),
          refused(OR), AOut = refused(OR)),
    must(AOut == refused(output_must_be_variable), attributed_output),
    must((get_attr(Out,test_antt_sum_to,marker), nb_getval(sum_to_callback,false)),
         attributed_output_preserved),
    del_attr(Out,test_antt_sum_to),
    put_attr(AP,test_antt_sum_to,marker),
    refused(attributed_profile, antt_sidecar_package(AP,Source,APOut),unknown_profile,APOut),
    must((get_attr(AP,test_antt_sum_to,marker), nb_getval(sum_to_callback,false)),
         attributed_profile_preserved),
    del_attr(AP,test_antt_sum_to),
    nb_setval(sum_to_directive,false),
    refused(directive, antt_sidecar_package(sum_to_nat,
        ":- nb_setval(sum_to_directive,true). f(0,0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1.",E),
        extra_term,E),
    must(nb_getval(sum_to_directive,false),directive_not_executed),
    writeln('SUM API: 8 refusal cases; attributed-output/profile callbacks and directive not run').
attr_unify_hook(_,_) :- nb_setval(sum_to_callback,true).

bad_source(empty,missing_base,"").
bad_source(one_clause,missing_recursive_clause,"f(0,0).").
bad_source(wrong_zero,unsupported_sum_to_shape,"f(1,0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1.").
bad_source(wrong_base,unsupported_sum_to_shape,"f(0,1). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1.").
bad_source(float_base,unsupported_sum_to_shape,"f(0,0.0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1.").
bad_source(variable_base,unsupported_sum_to_shape,"f(0,S). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1.").
bad_source(rule_base,unsafe_predicate_name,"f(0,0):-true. f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1.").
bad_source(wrong_guard,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>=0,N1 is N-1,f(N1,S1),S is N+S1.").
bad_source(no_guard,unsupported_sum_to_shape,"f(0,0). f(N,S):-N1 is N-1,f(N1,S1),S is N+S1.").
bad_source(reversed_guard,unsupported_sum_to_shape,"f(0,0). f(N,S):-0<N,N1 is N-1,f(N1,S1),S is N+S1.").
bad_source(wrong_decrement,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-2,f(N1,S1),S is N+S1.").
bad_source(float_decrement,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1.0,f(N1,S1),S is N+S1.").
bad_source(decrement_alias,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N is N-1,f(N,S1),S is N+S1.").
bad_source(wrong_recursion,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1,g(N1,S1),S is N+S1.").
bad_source(wrong_recursive_arg,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1,f(N,S1),S is N+S1.").
bad_source(head_alias,unsupported_sum_to_shape,"f(0,0). f(N,N):-N>0,N1 is N-1,f(N1,S1),N is N+S1.").
bad_source(recursive_alias,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1,f(N1,S),S is N+S.").
bad_source(wrong_op,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N*S1.").
bad_source(reversed_op,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is S1+N.").
bad_source(extra_arithmetic,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1+0.").
bad_source(wrong_result,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S1 is N+S1.").
bad_source(extra_goal,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1,! .").
bad_source(reordered_goals,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,f(N1,S1),N1 is N-1,S is N+S1.").
bad_source(metacall,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1,call(f(N1,S1)),S is N+S1.").
bad_source(qualified_call,unsupported_sum_to_shape,"f(0,0). f(N,S):-N>0,N1 is N-1,user:f(N1,S1),S is N+S1.").
bad_source(reordered_clauses,unsafe_predicate_name,"f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1. f(0,0).").
bad_source(extra_clause,extra_term,"f(0,0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1. f(-1,0).").
bad_source(unsafe_name,unsafe_predicate_name,"'f/evil'(0,0). 'f/evil'(N,S):-N>0,N1 is N-1,'f/evil'(N1,S1),S is N+S1.").
bad_source(system_collision,system_predicate_collision,"is(0,0). is(N,S):-N>0,N1 is N-1,is(N1,S1),S is N+S1.").
bad_source(quasi,quasi_quotation,"f(0,{|unknown||0|}). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1.").
bad_source(literal_eof,literal_eof_term,"f(0,0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1. end_of_file.").
bad_source(extra_eof,literal_eof_term,"f(0,0). f(N,S):-N>0,N1 is N-1,f(N1,S1),S is N+S1. end_of_file. f(-1,0).").
bad_source(syntax_error,syntax_error,"f(0,0). f(N,S :- N > 0.").
bad_source(long_name,unsafe_predicate_name,Source) :-
    length(Codes,65), maplist(=(0'a),Codes), atom_codes(Name,Codes),
    format(string(Source),'~w(0,0). ~w(N,S):-N>0,N1 is N-1,~w(N1,S1),S is N+S1.',
           [Name,Name,Name]).

oracle_rows(134) :-
    findall(N,between(0,64,N),Ns0),
    append(Ns0,[128,1000],Ns),
    forall(member(N,Ns),
        (Expected is N*(N+1)//2,
         findall(S,sum_to(N,S),A),must(A == [Expected],oracle(sum_to,N)),
         findall(S,sumAlias(N,S),B),must(B == [Expected],oracle(sumAlias,N)))),
    forall(member(N,[-2,-1]),
        (must(\+ sum_to(N,_),negative(sum_to,N)),
         must(\+ sumAlias(N,_),negative(sumAlias,N)))).

syntax_ok(Name,Text) :-
    antt_syntax:antt_check_text(Text,Result),
    must(Result == ok,syntax(Name,Result)),
    format('MARACA syntax ok: ~w~n',[Name]).

replace_once(Text,From,To,Result) :-
    mutate_once(Text,From,To,Mutated),
    must(Result == Mutated,exact_mutation(From)).

mutate_once(Text,From,To,Mutated) :-
    string_length(From,L),
    findall(B-A,sub_string(Text,B,L,A,From),Matches),
    must(Matches = [Before-After],single_mutation(From)),
    sub_string(Text,0,Before,_,Prefix),
    sub_string(Text,_,After,0,Suffix),
    string_concat(Prefix,To,Tmp),
    string_concat(Tmp,Suffix,Mutated).
