% Isolated case transport, only synthetic ground terms, no evaluation of data.
:- module(run_exact_unit_cases, [run_cases/0, entry_controls/0]).
:- use_module(library(lists), [member/2]).

run_cases :-
    read_term(user_input, Term, [syntax_errors(error)]),
    ( Term == end_of_file
    -> true
    ; Term = case(Id, Observations, Query), integer(Id),
      catch(( findall(R,exact_units:exact_evidence(Observations,Query,R),Answers),
              ( Answers = [Answer] -> true ; Answer = wrong_answers(Answers) ) ),
            Error, error_answer(Error,Answer)),
      write_canonical(result(Id,Answer)), nl,
      run_cases
    ).

error_answer(error(domain_error(Kind,_),_), error(Kind)) :- !.
error_answer(error(type_error(Kind,_),_), error(type(Kind))) :- !.
error_answer(error(instantiation_error,_), error(instantiation)) :- !.
error_answer(Error, _) :- throw(Error).

% Direct entry-point checks independent of the transport's success convention.
entry_controls :-
    Obs = [interval(q(36,1),closed,q(36,1),closed,km_h)],
    Q = query(gt,q(10,1),m_s),
    findall(R,exact_units:exact_evidence(Obs,Q,R),[signs(0,1)]),
    exact_units:exact_evidence(Obs,Q,signs(0,1)),
    forall(member(Wrong,[signs(0,0),signs(1,0),signs(1,1)]),
           \+ exact_units:exact_evidence(Obs,Q,Wrong)),
    catch((exact_units:exact_evidence([],query(gt,q(_X,1),m),_) -> A=unexpected ; A=failed),
          error(instantiation_error,_), A=refused),
    A == refused,
    Cyclic = [Cyclic],
    catch((exact_units:exact_evidence(Cyclic,Q,_) -> B=unexpected ; B=failed),
          error(domain_error(acyclic_term,_),_), B=refused),
    B == refused,
    writeln(entry_controls_ok).
