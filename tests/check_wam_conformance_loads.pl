:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Fresh-process all-compiler syntax/directive/import check, independent of
% selected target toolchains. No workflow invokes a new command in this pilot.
% swipl -q -f init.pl -s tests/check_wam_conformance_loads.pl
:- use_module('helpers/wam_conformance_loader').
main :-
    catch(( ct_load_all_compilers -> halt(0)
          ; throw(error(conformance_compiler_load_failed, _)) ),
          Error, (print_message(error, Error), halt(1))).
:- initialization(main, main).
