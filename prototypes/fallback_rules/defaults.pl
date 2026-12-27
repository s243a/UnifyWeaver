% Default rules, John's idea from Cyc: what is usually true when a sentence doesn't say.
% usually(Action, Thing, Kind): the unnamed other side is usually of this kind.
% unless(Action, Thing, Word): this word in the thing's phrase takes the default away.
% A named other side always wins over a default. Two examples, not a knowledge base.
:- discontiguous usually/3, unless/3.
usually(sell, car, automaker).       unless(sell, car, used).       unless(sell, car, secondhand).
usually(sell, model, automaker).     unless(sell, model, used).     unless(sell, model, secondhand).
