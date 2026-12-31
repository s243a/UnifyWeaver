:- encoding(utf8).
:- use_module(library(http/json)).
:- use_module(library(readutil)).

% Load this after tests/test_rattle_fold_sidecars.pl from the repository root.
% BUNDLE must be the fresh output of emit.py. A missing/broken tool is a failure.
candidate_case(sq_candidate).
candidate_case(sq_wrong_projection).
candidate_case(sq_drop_square).
candidate_case(sq_wrong_op).
candidate_case(sq_wrong_group).
candidate_case(sq_wrong_seed).
candidate_case(sq_goals).

square_read(D, Rel, Text) :-
    directory_file_path(D, Rel, P),
    read_file_to_string(P, Text, [encoding(utf8)]).

square_candidate_replay :-
    getenv('BUNDLE', D),
    nb_getval(rattle_maraca, true),
    plain_pair(sum_squares/3, C, S),
    square_read(D, 'sq_candidate/src/lib.rt', C),
    square_read(D, 'minimal/sq_candidate.antt', S),
    \+ rattle_fold_package(sum_squares/3, C, S, _),
    writeln('Registry bytes match; existing proof emitter still refuses sum_squares'),
    directory_file_path(D, 'cases.json', Input),
    setup_call_cleanup(open(Input, read, Stream, [encoding(utf8)]),
                       json_read_dict(Stream, Cases),
                       close(Stream)),
    forall(candidate_case(Case),
           ( square_check_syntax(D, Case),
             square_classify(D, Case, Cases, minimal),
             square_classify(D, Case, Cases, full) )).

square_check_syntax(D, Case) :-
    forall(member(Rel, ['src/lib.rt', 'specs/Lib.antt', 'specs/Fold.antt',
                         'proofs/Invariants.antt','proofs/Lib.antt']),
           ( directory_file_path(Case, Rel, Path), square_read(D, Path, T),
             ( Rel == 'src/lib.rt' -> maraca_syntax:rt_check_text(T,R)
             ; antt_syntax:antt_check_text(T,R) ),
             format('syntax|~w|~w|~q~n', [Case,Rel,R]),
             R == ok )).

square_classify(D, Case, Inputs, View) :-
    directory_file_path(Case, 'src/lib.rt', CodePath),
    square_read(D, CodePath, Code),
    ( View == minimal -> format(atom(SpecPath), 'minimal/~w.antt', [Case])
    ; directory_file_path(Case, 'specs/Lib.antt', SpecPath) ),
    square_read(D, SpecPath, Specs),
    forall(member(Input, Inputs),
           ( get_dict(id, Input, Id), get_dict(items, Input, Items), get_dict(seed, Input, Seed),
             classify_input(Code, Specs, step_source(sum_squares), [Items,Seed], R),
             format('~w|~w|~s|~q~n', [View,Case,Id,R]) )).
