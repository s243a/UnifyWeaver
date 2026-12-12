% codec_spec.pl - the declared number representation for the first codec
% demo (docs/proposals/DECLARATIVE_NUMBER_REPRESENTATION_PROPOSAL.md, section 2).
%
% Tree distance is a teacher value only: the student never receives the
% distance to the true home folder.

% number_class(Class, grid(Lo, Hi)): the declared range of the class.
number_class(dist, grid(0, 999)).

% number_repr(Class, phase(Options)): number_encoding/1's options.
% check_moduli(N) is a count, not a choice of moduli.
number_repr(dist, phase([layout(residue), moduli([7, 11, 13]),
                         check_moduli(1), overflow(trap)])).

% pinned_layout(Class, Layout): the concrete layout for this demo. It is
% checked against the declared options, never chosen from them.
pinned_layout(dist, residue([7, 11, 13], [17])).

% decode_policy(Class, Policy): what the decoder refuses.
decode_policy(dist, [snap_margin(0.125), min_radius(0.5)]).
