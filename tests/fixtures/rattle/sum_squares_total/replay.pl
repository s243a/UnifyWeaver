:- encoding(utf8).
:- use_module(library(readutil)).
% Load after tests/test_rattle_fold_sidecars.pl. BUNDLE names an emitted
% isolated research package set. This is syntax/fragment evidence only.
total_square_package(sqtot_length_20261230).
total_square_package(sqtot_const_20261230).
total_square_package(sqtot_goals_20261230).
total_square_package(sqtot_partial_anchor_20261230).

total_square_read(Bundle, Package, Relative, Text) :-
    directory_file_path(Bundle, Package, Dir),
    directory_file_path(Dir, Relative, Path),
    read_file_to_string(Path, Text, [encoding(utf8)]).

total_square_replay :-
    getenv('BUNDLE', Dir),
    nb_getval(rattle_maraca, true),
    plain_pair(sum_squares/3, Partial, Specs),
    rattle_fold_package(sum_squares/3, Partial, Specs, Files),
    total_square_read(Dir, sqtot_partial_anchor_20261230, 'src/lib.rt', Partial),
    forall(member(Path-Text, Files),
           total_square_read(Dir, sqtot_partial_anchor_20261230, Path, Text)),
    total_square_read(Dir, sqtot_length_20261230, 'src/lib.rt', Total),
    \+ rattle_fold_package(sum_squares/3, Total, Specs, _),
    writeln('Partial API bytes equal anchor; total source refused by production sidecar API'),
    forall(total_square_package(Pkg),
           ( forall(member(Rel, ['src/lib.rt', 'specs/Lib.antt', 'specs/Fold.antt',
                                 'proofs/Invariants.antt','proofs/Lib.antt']),
                    (total_square_read(Dir, Pkg, Rel, Text),
                     (Rel == 'src/lib.rt' -> maraca_syntax:rt_check_text(Text, Result)
                     ; antt_syntax:antt_check_text(Text, Result)),
                     format('syntax|~w|~w|~q~n',[Pkg,Rel,Result]),
                     Result == ok)),
             total_square_classify(Dir, Pkg, Specs))).

total_square_example("empty", [], 7, held(ok)).
total_square_example("negative_and_positive", [-2,3], 7, held(ok)).
total_square_example("maximum_zero", [0], 9223372036854775807, held(ok)).
total_square_example("square_near_max", [-3037000499], 0, held(ok)).
total_square_example("square_overflow_final_fits", [3037000500], -9223372036854775808, refused(panics)).
total_square_example("add_overflow", [1], 9223372036854775807, refused(panics)).
total_square_example("second_add_overflow", [1,1], 9223372036854775806, refused(panics)).

total_square_classify(Dir, Pkg, Specs) :-
    total_square_read(Dir, Pkg, 'src/lib.rt', Code),
    total_square_read(Dir, Pkg, 'specs/Lib.antt', Full),
    forall(total_square_example(Id,Items,Seed,PartialVerdict),
           (classify_input(Code, Specs, step_source(sum_squares), [Items,Seed], Result),
            format('minimal|~w|~s|~q~n',[Pkg,Id,Result]),
            (Pkg == sqtot_partial_anchor_20261230 -> Result == PartialVerdict
            ; Result == not_in_fragment(attribute(total))),
            classify_input(Code, Full, step_source(sum_squares), [Items,Seed], FullResult),
            format('extended|~w|~s|~q~n',[Pkg,Id,FullResult]),
            (Pkg == sqtot_partial_anchor_20261230
            -> FullResult == not_in_fragment(specs_declaration)
            ; FullResult == not_in_fragment(attribute(total))))).
