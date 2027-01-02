% A deliberately tiny, inert source recognizer. The source is read, never consulted.
% Variables must have the same identity in the head and its use in the body.
:- initialization(main, main).

main([File]) :-
    catch((setup_call_cleanup(open(File, read, S, [encoding(utf8)]),
              read_source(S, Kind), close(S)), writeln(Kind)), E,
          (print_message(error, E), halt(2))), !.
main(_) :- writeln(user_error, 'unsupported source contract fragment'), halt(2).

read_source(S, Kind) :-
    read_term(S, A, [syntax_errors(error), quasi_quotations(QA)]), QA == [],
    read_term(S, B, [syntax_errors(error), quasi_quotations(QB)]), QB == [],
    read_term(S, End, [syntax_errors(error), quasi_quotations(QE)]), QE == [],
    End == end_of_file, at_end_of_stream(S),
    A =@= (supported(Q) :- evidence(positive, Q)),
    ( B =@= (contradicted(Q) :- evidence(negative, Q)) -> Kind = explicit
    ; B =@= (contradicted(Q) :- \+ supported(Q)) -> Kind = closed_world
    ; B =@= (contradicted(Q) :- evidence(negative, Q), \+ supported(Q)) -> Kind = masks_conflict
    ).
