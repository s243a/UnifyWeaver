#!/usr/bin/env python3
"""Offline test runner, deliberately never executes refusal inputs."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

if not __debug__:
    raise SystemExit("Run without Python optimization: assertions are the test gates")

TOTAL_START=time.monotonic()
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
ASSETS=REPO/'src/unifyweaver/targets/lean_sidecar_assets'
assert len(sys.argv)==3 and sys.argv[1] in ('--emit-only','--prove'), 'Usage: test_sidecars.py (--emit-only|--prove) NEW_LOG_DIR'
PROVE=sys.argv[1]=='--prove'
OUT=Path(sys.argv[2]).resolve()
if OUT.exists():
    raise SystemExit(f'Output directory exists: {OUT}')
OUT.mkdir(parents=True)
for d in ('logs','generated','refused'):
    (OUT/d).mkdir()
SWI=shutil.which(os.environ.get('SWIPL','swipl'))
LEAN=shutil.which(os.environ.get('LEAN','lean'))
assert SWI and (not PROVE or LEAN), 'SWI is required; --prove also requires Lean (set SWIPL and LEAN)'
SWI_VERSION=subprocess.check_output([SWI,'--version'],text=True).strip()
LEAN_VERSION=subprocess.check_output([LEAN,'--version'],text=True).strip() if PROVE else 'NOT EXECUTED (--emit-only)'
assert SWI_VERSION.startswith('SWI-Prolog version 9.'),SWI_VERSION
assert not PROVE or LEAN_VERSION=='Lean (version 4.19.0, x86_64-unknown-linux-gnu, commit 6caaee842e94, Release)',LEAN_VERSION
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(p,b): (OUT/p).write_bytes(b)
def txt(p,s): save(p,s.encode())
txt('logs/toolchains.txt',
    f'{SWI_VERSION}\nSWI binary SHA-256 {sha(Path(SWI).read_bytes())}\n'
    f'{LEAN_VERSION}\n'+(f'Lean invoked executable SHA-256 (may be a wrapper) {sha(Path(LEAN).read_bytes())}\n' if PROVE else ''))
assert sha((ASSETS/'Pilot.lean').read_bytes())=='06cca51310428070dd43101de92df887d2ef4e4ed9a195ec8d2a2563e5b258fd', 'Reviewed Pilot source changed'
asset_hashes={'lean-toolchain': '55e97be96000b5e9e290c9e74482e5e317861499a5540353ce845471bded8cea', 'fold.lean.in': '22b42c7355a1e1716e4d7e964dcac88f266fcae874b4f879a7c5e54faf581983', 'Pilot.lean': '06cca51310428070dd43101de92df887d2ef4e4ed9a195ec8d2a2563e5b258fd', 'factorial.lean.in': 'dfe74cd9c20fd9e02d71e5a0d056d2c02d01332ec2c39ca697db5f94d2a7f21e', 'sumsq.lean.in': 'a19757725d71d50d178e0e138aed83d002122a187dcedc1612f6ee3016913109', 'sum_to.lean.in': '1852da0a8024d7750816a3f8ad311ee1a784c8facb15996b8784484316216bca', 'sum_squares_to.lean.in': 'd85c810dc91473e5b6f3a8813c51ce65cfa31eab4d62b9ece70970f717486e18'}
for file,digest in asset_hashes.items():
    assert sha((ASSETS/file).read_bytes())==digest, f'Reviewed Lean asset changed: {file}'
pins={}
for line in (ROOT/'accepted_inputs.sha256').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert sha((ROOT/name).read_bytes())==digest,name
    pins[name]=digest
cases=[
 ('UW_factorial','factorial','factorial_i64','factorial'),
 ('UW_fact_alias','fact_alias','factorial_i64','factorial'),
 ('UW_test_sum','test_sum','fold_add_i64','add'),
 ('UW_sum_alias','sum_alias','fold_add_i64','add'),
 ('UW_sub_fold','sub_fold','fold_sub_i64','sub'),
 ('UW_sub_alias','sub_alias','fold_sub_i64','sub'),
 ('UW_mul_fold','mul_fold','fold_mul_i64','mul'),
 ('UW_mul_alias','mul_alias','fold_mul_i64','mul'),
 ('UW_sum_squares','sum_squares','fold_sumsq_i64','sumsq'),
 ('UW_sumsq_alias','sumsq_alias','fold_sumsq_i64','sumsq'),
 ('UW_sum_to','sum_to','sum_to_nat','sum_to'),
 ('UW_sum_to_alias','sum_to_alias','sum_to_nat','sum_to'),
 ('UW_sum_squares_to','sum_squares_to','sum_squares_to_nat','sum_squares_to'),
 ('UW_sum_squares_to_alias','sum_squares_to_alias','sum_squares_to_nat','sum_squares_to'),
]
results={}
def emit(path,profile,part='model'):
    return subprocess.run([SWI,'-q','-f','none','-s',str(ROOT/'emit_cli.pl'),'--','--profile',profile,'--source',str(path),'--part',part],
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=15)
def positive(module,name,profile,op,wd):
    p=ROOT/'inputs'/f'{name}.pl'
    assert str(p.relative_to(ROOT)) in pins
    r=emit(p,profile)
    txt(f'logs/{module}.emit.exit',str(r.returncode)+'\n')
    save(f'logs/{module}.emit.stderr',r.stderr)
    assert r.returncode==0 and not r.stderr,(module,r.returncode,r.stderr.decode())
    s=r.stdout.decode()
    assert module==f'UW_{name}'
    assert f'namespace UW_{name}\n' in s and f'end UW_{name}\n' in s
    if op=='factorial':
        assert '(n + 1) * model n' in s and '0 ≤ n ∧ n ≤ 20' in s
    elif op=='sum_to':
        assert '| 0 => 0' in s and '| n + 1 => (n + 1) + model n' in s
        assert 'theorem model_base : model 0 = 0' in s
        assert 'theorem model_step (n : Nat) : model (n + 1) = (n + 1) + model n' in s
        assert 'theorem twice_model (n : Nat) : 2 * model n = n * (n + 1)' in s
    elif op=='sum_squares_to':
        assert '| 0 => 0' in s and '| n + 1 => (n + 1) * (n + 1) + model n' in s
        assert 'theorem model_base : model 0 = 0' in s
        assert 'theorem model_step (n : Nat) : model (n + 1) = (n + 1) * (n + 1) + model n' in s
        assert 'theorem polynomial_step (n : Nat)' in s
        assert 'theorem six_model (n : Nat) : 6 * model n = n * (n + 1) * (2 * n + 1)' in s
    elif op=='sumsq':
        assert 'def step (a x : Int) : Int := a + (x * x)' in s
        assert 'step a x = a + (x * x) := rfl' in s
        assert 'Pilot.PrefixFits step seed xs' in s and 'Pilot.ItemsFit xs' in s
        assert 'def squaresFit (xs : List Int) : Prop := ∀ x ∈ xs, Pilot.Fits64 (x * x)' in s
        assert 'square_agree : actualSquare = x * x' in s and 'sum_agree : actualSum = a + actualSquare' in s
        assert 'if checksBool xs then Pilot.checkedFold step seed xs else none' in s
    else:
        sign={'add':'+','sub':'-','mul':'*'}[op]
        spec={'add':'PrefixSumsFit','sub':'PrefixDifferencesFit','mul':'PrefixProductsFit'}[op]
        assert f'def step (a x : Int) : Int := a {sign} x' in s
        assert f'Pilot.{op}Step a x := rfl' in s and f'AnTT counterpart: {spec}' in s
        assert 'Pilot.PrefixFits step seed xs' in s and 'Pilot.ItemsFit xs' in s
    assert not re.search(r'\b(?:sorry|admit|axiom|unsafe|partial|native_decide|bv_decide)\b',re.sub(r'--[^\n]*','',s)),module
    save(f'generated/{module}.lean',r.stdout)
    (wd/f'{module}.lean').write_bytes(r.stdout)
    results[module]={'name':name,'profile':profile,'shape':op,'source_sha256':sha(p.read_bytes()),'emitted_sha256':sha(r.stdout)}
    lib=emit(p,profile,'library')
    assert lib.returncode==0 and not lib.stderr and lib.stdout==(ASSETS/'Pilot.lean').read_bytes(),module
    tc=emit(p,profile,'toolchain')
    assert tc.returncode==0 and not tc.stderr and tc.stdout==(ASSETS/'lean-toolchain').read_bytes(),module
    # Re-emit from the exact same inputs and verify deterministic output.
    r2=emit(p,profile)
    assert r2.returncode==0 and r2.stdout==r.stdout and not r2.stderr,module

fact=(ROOT/'inputs/factorial.pl').read_text()
add=(ROOT/'inputs/test_sum.pl').read_text()
sub=(ROOT/'inputs/sub_fold.pl').read_text()
mul=(ROOT/'inputs/mul_fold.pl').read_text()
sq=(ROOT/'inputs/sum_squares.pl').read_text()
tri=(ROOT/'inputs/sum_to.pl').read_text()
nsq=(ROOT/'inputs/sum_squares_to.pl').read_text()
refusals=[
 ('wrong_factorial_base',fact.replace('(0, 1)','(0, 2)'),'factorial_i64','wrong_factorial_base'),
 ('base_not_zero',fact.replace('(0, 1)','(1, 1)'),'factorial_i64','wrong_factorial_base'),
 ('base_float',fact.replace('(0, 1)','(0, 1.0)'),'factorial_i64','wrong_factorial_base'),
 ('fact_guard',fact.replace('N > 0','N >= 0'),'factorial_i64','factorial_guard'),
 ('fact_step',fact.replace('N - 1','N - 2'),'factorial_i64','factorial_decrement'),
 ('fact_normalized_spelling',fact.replace('N - 1','N + -1'),'factorial_i64','factorial_decrement'),
 ('reverse_fact',fact.replace('N * F1','F1 * N'),'factorial_i64','factorial_combine_order'),
 ('fact_wrong_combine',fact.replace('N * F1','N + F1'),'factorial_i64','factorial_combine_order'),
 ('fact_other_call',fact.replace('factorial(N1, F1)','other(N1, F1)'),'factorial_i64','factorial_recursive_name'),
 ('fact_wrong_arg',fact.replace('factorial(N1, F1)','factorial(N, F1)'),'factorial_i64','factorial_recursive_args'),
 ('fact_alias_var',fact.replace('factorial(N1, F1)','factorial(N1, F)'),'factorial_i64','factorial_alias'),
 ('fact_extra_guard',fact.replace('N > 0,','N > 0, N < 100,'),'factorial_i64','factorial_decrement'),
 ('wrong_fold_init',add.replace('([], Acc, Acc)','([], Acc, 0)'),'fold_add_i64','wrong_fold_base'),
 ('reverse_add',add.replace('Acc + H','H + Acc'),'fold_add_i64','fold_operand_order'),
 ('reverse_sub',sub.replace('Acc - H','H - Acc'),'fold_sub_i64','fold_operand_order'),
 ('multiply_fold',add.replace('Acc + H','Acc * H'),'fold_add_i64','profile_step_mismatch'),
 ('reverse_mul',mul.replace('Acc * H','H * Acc'),'fold_mul_i64','fold_operand_order'),
 ('mul_as_sub',mul,'fold_sub_i64','profile_step_mismatch'),
 ('add_as_mul',add,'fold_mul_i64','profile_step_mismatch'),
 ('sub_as_mul',sub,'fold_mul_i64','profile_step_mismatch'),
 ('div_as_mul',mul.replace('Acc * H','Acc // H'),'fold_mul_i64','unsupported_step'),
 ('mul_wrong_init',mul.replace('([], Acc, Acc)','([], Acc, 1)'),'fold_mul_i64','wrong_fold_base'),
 ('mul_step_alias',mul.replace('Acc1 is','Acc is'),'fold_mul_i64','fold_alias'),
 ('mul_wrong_acc',mul.replace('mul_fold(T, Acc1, S)','mul_fold(T, Acc, S)'),'fold_mul_i64','fold_recursive_args'),
 ('mul_nested_step',mul.replace('Acc * H','Acc * (H+1)'),'fold_mul_i64','fold_operand_order'),
 ('mul_extra_clause',mul+'mul_fold([],1,1).\n','fold_mul_i64','extra_term'),
 ('sq_as_add',sq,'fold_add_i64','fold_operand_order'),
 ('sq_as_sub',sq,'fold_sub_i64','fold_operand_order'),
 ('sq_as_mul',sq,'fold_mul_i64','fold_operand_order'),
 ('add_as_sq',add,'fold_sumsq_i64','sumsq_operand_shape'),
 ('sub_as_sq',sub,'fold_sumsq_i64','sumsq_operand_shape'),
 ('mul_as_sq',mul,'fold_sumsq_i64','sumsq_operand_shape'),
 ('sq_reverse_sum',sq.replace('Acc + H * H','H * H + Acc'),'fold_sumsq_i64','sumsq_operand_shape'),
 ('sq_wrong_square_left',sq.replace('H * H','Acc * H'),'fold_sumsq_i64','sumsq_operand_shape'),
 ('sq_wrong_square_right',sq.replace('H * H','H * Acc'),'fold_sumsq_i64','sumsq_operand_shape'),
 ('sq_fresh_square_var',sq.replace('H * H','H * Other'),'fold_sumsq_i64','sumsq_operand_shape'),
 ('sq_literal_operand',sq.replace('H * H','H * 2'),'fold_sumsq_i64','sumsq_operand_shape'),
 ('sq_exponent',sq.replace('H * H','H ^ 2'),'fold_sumsq_i64','sumsq_operand_shape'),
 ('sq_extra_mult',sq.replace('H * H','(H * H) * H'),'fold_sumsq_i64','sumsq_operand_shape'),
 ('sq_wrong_init',sq.replace('([], Acc, Acc)','([], Acc, 0)'),'fold_sumsq_i64','wrong_fold_base'),
 ('sq_step_alias',sq.replace('Acc1 is','Acc is'),'fold_sumsq_i64','fold_alias'),
 ('sq_head_alias',sq.replace('[H|T], Acc, S','[H|T], Acc, Acc'),'fold_sumsq_i64','fold_head_vars'),
 ('sq_wrong_recur',sq.replace('sum_squares(T, Acc1, S)','sum_squares(T, Acc, S)'),'fold_sumsq_i64','fold_recursive_args'),
 ('sq_extra_clause',sq+'sum_squares([],1,1).\n','fold_sumsq_i64','extra_term'),
 ('sq_extra_goal',sq.replace(' :- ',' :- true, '),'fold_sumsq_i64','fold_step_shape'),
 ('count_fold',add.replace('Acc + H','Acc + 1'),'fold_add_i64','fold_operand_order'),
 ('nested_step',add.replace('Acc + H','Acc + H * H'),'fold_add_i64','fold_operand_order'),
 ('other_fold_call',add.replace('test_sum(T, Acc1, S)','other(T, Acc1, S)'),'fold_add_i64','fold_recursive_name'),
 ('wrong_fold_pass',add.replace('test_sum(T, Acc1, S)','test_sum(T, Acc, S)'),'fold_add_i64','fold_recursive_args'),
 ('fold_head_alias',add.replace('[H|T], Acc, S','[H|T], Acc, Acc'),'fold_add_i64','fold_head_vars'),
 ('fold_step_alias',add.replace('Acc1 is','Acc is'),'fold_add_i64','fold_alias'),
 ('fold_item_not_var',add.replace('[H|T]','[1|T]'),'fold_add_i64','fold_head_vars'),
 ('fold_extra_goal',add.replace(' :- ',' :- true, '),'fold_add_i64','fold_step_shape'),
 ('fold_nonvar_output',add.replace('test_sum(T, Acc1, S)','test_sum(T, Acc1, 99)'),'fold_add_i64','fold_recursive_args'),
 ('unknown_profile',add,'arbitrary_i128','unknown_profile'),
 ('wrong_profile',add,'factorial_i64','factorial_arity'),
 ('fact_as_fold',fact,'fold_add_i64','fold_arity'),
 ('extra_clause',fact+'factorial(2,2).\n','factorial_i64','extra_term'),
 ('directive_after',add+':- writeln(should_never_run).\n','fold_add_i64','extra_term'),
 ('module_call',add.replace('test_sum(T, Acc1, S)','user:test_sum(T, Acc1, S)'),'fold_add_i64','fold_recursive_name'),
 ('module_head',add.replace('test_sum([H|T], Acc, S)','m:test_sum([H|T], Acc, S)'),'fold_add_i64','recursive_predicate_mismatch'),
 ('name_not_ascii',add.replace('test_sum',"'not:lean'"),'fold_add_i64','unsafe_predicate_name'),
 ('literal_eof',add+'end_of_file.','fold_add_i64','literal_eof_term'),
 ('literal_eof_hidden',add+'end_of_file.\n:- writeln(should_never_run).\n','fold_add_i64','literal_eof_term'),
 ('literal_eof_quoted',add+"'end_of_file'.\n",'fold_add_i64','literal_eof_term'),
 ('quasi_quotation',add+'{|never_called||data|}.\n','fold_add_i64','quasi_quotation'),
 ('directive_first',':- writeln(should_never_run).\n'+add,'fold_add_i64','extra_term'),
 ('directive_base',':- writeln(should_never_run).\n'+add.splitlines()[1]+'\n','fold_add_i64','unsafe_predicate_name'),
 ('syntax_error',add.replace('Acc + H','Acc + )'),'fold_add_i64','syntax_error'),
 ('oversized',add+'%'+'x'*16384,'fold_add_i64','source_too_large'),
 ('only_one_clause','factorial(0,1).\n','factorial_i64','missing_recursive_clause'),

 ('tri_wrong_base',tri.replace('(0, 0)','(0, 1)'),'sum_to_nat','wrong_sum_to_base'),
 ('tri_nonzero_base',tri.replace('(0, 0)','(1, 0)'),'sum_to_nat','wrong_sum_to_base'),
 ('tri_float_base',tri.replace('(0, 0)','(0, 0.0)'),'sum_to_nat','wrong_sum_to_base'),
 ('tri_fact_profile',tri,'factorial_i64','wrong_factorial_base'),
 ('fact_tri_profile',fact,'sum_to_nat','wrong_sum_to_base'),
 ('fold_tri_profile',add,'sum_to_nat','sum_to_arity'),
 ('tri_fold_profile',tri,'fold_add_i64','fold_arity'),
 ('tri_guard',tri.replace('N > 0','N >= 0'),'sum_to_nat','sum_to_guard'),
 ('tri_reversed_guard',tri.replace('N > 0','0 < N'),'sum_to_nat','sum_to_guard'),
 ('tri_extra_guard',tri.replace('N > 0,','N > 0, N < 100,'),'sum_to_nat','sum_to_decrement'),
 ('tri_decrement_two',tri.replace('N - 1','N - 2'),'sum_to_nat','sum_to_decrement'),
 ('tri_decrement_alt',tri.replace('N - 1','N + -1'),'sum_to_nat','sum_to_decrement'),
 ('tri_head_constant',tri.replace('sum_to(N, S) :-','sum_to(N, 0) :-'),'sum_to_nat','sum_to_head_vars'),
 ('tri_head_alias',tri.replace('sum_to(N, S) :-','sum_to(N, N) :-'),'sum_to_nat','sum_to_head_vars'),
 ('tri_decrement_alias',tri.replace('N1 is N - 1','N is N - 1').replace('sum_to(N1, S1)','sum_to(N, S1)'),'sum_to_nat','sum_to_alias'),
 ('tri_recursive_alias',tri.replace('sum_to(N1, S1)','sum_to(N1, S)'),'sum_to_nat','sum_to_alias'),
 ('tri_recursive_name',tri.replace('sum_to(N1, S1)','other(N1, S1)'),'sum_to_nat','sum_to_recursive_name'),
 ('tri_recursive_module',tri.replace('sum_to(N1, S1)','user:sum_to(N1, S1)'),'sum_to_nat','sum_to_recursive_name'),
 ('tri_recursive_argument',tri.replace('sum_to(N1, S1)','sum_to(N, S1)'),'sum_to_nat','sum_to_recursive_args'),
 ('tri_recursive_constant',tri.replace('sum_to(N1, S1)','sum_to(N1, 0)'),'sum_to_nat','sum_to_recursive_args'),
 ('tri_combine_order',tri.replace('N + S1','S1 + N'),'sum_to_nat','sum_to_combine_order'),
 ('tri_combine_op',tri.replace('N + S1','N * S1'),'sum_to_nat','sum_to_combine_order'),
 ('tri_combine_alias',tri.replace('S is N + S1','S1 is N + S1'),'sum_to_nat','sum_to_combine_order'),
 ('tri_extra_clause',tri+'sum_to(1,1).\n','sum_to_nat','extra_term'),
 ('tri_extra_goal',tri.replace(' :- ',' :- true, '),'sum_to_nat','sum_to_guard'),
 ('tri_extra_terminal_goal',tri.replace('S is N + S1.','S is N + S1, true.'),'sum_to_nat','sum_to_combine_order'),
 ('tri_builtin_collision',tri.replace('sum_to','is'),'sum_to_nat','system_predicate_collision'),
 ('tri_literal_eof',tri+'end_of_file.\n:- writeln(should_never_run).\n','sum_to_nat','literal_eof_term'),
 ('nsq_wrong_base',nsq.replace('(0, 0)','(0, 1)'),'sum_squares_to_nat','wrong_sum_squares_to_base'),
 ('nsq_nonzero_base',nsq.replace('(0, 0)','(1, 0)'),'sum_squares_to_nat','wrong_sum_squares_to_base'),
 ('nsq_float_base',nsq.replace('(0, 0)','(0, 0.0)'),'sum_squares_to_nat','wrong_sum_squares_to_base'),
 ('nsq_tri_profile',nsq,'sum_to_nat','sum_to_combine_order'),
 ('tri_nsq_profile',tri,'sum_squares_to_nat','sum_squares_to_combine_order'),
 ('nsq_fact_profile',nsq,'factorial_i64','wrong_factorial_base'),
 ('fact_nsq_profile',fact,'sum_squares_to_nat','wrong_sum_squares_to_base'),
 ('fold_nsq_profile',sq,'sum_squares_to_nat','sum_squares_to_arity'),
 ('nsq_fold_profile',nsq,'fold_sumsq_i64','fold_arity'),
 ('nsq_guard',nsq.replace('N > 0','N >= 0'),'sum_squares_to_nat','sum_squares_to_guard'),
 ('nsq_guard_reverse',nsq.replace('N > 0','0 < N'),'sum_squares_to_nat','sum_squares_to_guard'),
 ('nsq_extra_guard',nsq.replace('N > 0,','N > 0, N < 100,'),'sum_squares_to_nat','sum_squares_to_decrement'),
 ('nsq_decrement',nsq.replace('N - 1','N - 2'),'sum_squares_to_nat','sum_squares_to_decrement'),
 ('nsq_head_constant',nsq.replace('sum_squares_to(N, S) :-','sum_squares_to(N, 0) :-'),'sum_squares_to_nat','sum_squares_to_head_vars'),
 ('nsq_head_alias',nsq.replace('sum_squares_to(N, S) :-','sum_squares_to(N, N) :-'),'sum_squares_to_nat','sum_squares_to_head_vars'),
 ('nsq_decrement_alias',nsq.replace('N1 is N - 1','N is N - 1').replace('sum_squares_to(N1, S1)','sum_squares_to(N, S1)'),'sum_squares_to_nat','sum_squares_to_alias'),
 ('nsq_recursive_alias',nsq.replace('sum_squares_to(N1, S1)','sum_squares_to(N1, S)'),'sum_squares_to_nat','sum_squares_to_alias'),
 ('nsq_recursive_name',nsq.replace('sum_squares_to(N1, S1)','other(N1, S1)'),'sum_squares_to_nat','sum_squares_to_recursive_name'),
 ('nsq_recursive_module',nsq.replace('sum_squares_to(N1, S1)','user:sum_squares_to(N1, S1)'),'sum_squares_to_nat','sum_squares_to_recursive_name'),
 ('nsq_recursive_argument',nsq.replace('sum_squares_to(N1, S1)','sum_squares_to(N, S1)'),'sum_squares_to_nat','sum_squares_to_recursive_args'),
 ('nsq_recursive_constant',nsq.replace('sum_squares_to(N1, S1)','sum_squares_to(N1, 0)'),'sum_squares_to_nat','sum_squares_to_recursive_args'),
 ('nsq_reverse_sum',nsq.replace('N * N + S1','S1 + N * N'),'sum_squares_to_nat','sum_squares_to_combine_order'),
 ('nsq_wrong_square_left',nsq.replace('N * N','N1 * N'),'sum_squares_to_nat','sum_squares_to_combine_order'),
 ('nsq_wrong_square_right',nsq.replace('N * N','N * N1'),'sum_squares_to_nat','sum_squares_to_combine_order'),
 ('nsq_fresh_square_var',nsq.replace('N * N','N * Other'),'sum_squares_to_nat','sum_squares_to_combine_order'),
 ('nsq_literal_square_operand',nsq.replace('N * N','N * 2'),'sum_squares_to_nat','sum_squares_to_combine_order'),
 ('nsq_exponent',nsq.replace('N * N','N ^ 2'),'sum_squares_to_nat','sum_squares_to_combine_order'),
 ('nsq_extra_square',nsq.replace('N * N','N * N * N'),'sum_squares_to_nat','sum_squares_to_combine_order'),
 ('nsq_combine_alias',nsq.replace('S is N * N + S1','S1 is N * N + S1'),'sum_squares_to_nat','sum_squares_to_combine_order'),
 ('nsq_extra_clause',nsq+'sum_squares_to(1,1).\n','sum_squares_to_nat','extra_term'),
 ('nsq_extra_goal',nsq.replace(' :- ',' :- true, '),'sum_squares_to_nat','sum_squares_to_guard'),
 ('nsq_extra_terminal_goal',nsq.replace('S is N * N + S1.','S is N * N + S1, true.'),'sum_squares_to_nat','sum_squares_to_combine_order'),
 ('nsq_builtin_collision',nsq.replace('sum_squares_to','is'),'sum_squares_to_nat','system_predicate_collision'),
 ('nsq_literal_eof',nsq+'end_of_file.\n:- writeln(should_never_run).\n','sum_squares_to_nat','literal_eof_term'),
 ('add_as_sub',add,'fold_sub_i64','profile_step_mismatch'),
 ('sub_as_add',sub,'fold_add_i64','profile_step_mismatch'),
 ('old_fold_profile',add,'fold_i64','unknown_profile'),
 ('base_directive_only',':- true.\n','fold_add_i64','missing_recursive_clause'),
 ('empty','% empty\n','factorial_i64','missing_base'),
 ('clause_reordered','\n'.join(reversed(fact.splitlines()))+'\n','factorial_i64','unsafe_predicate_name'),
 ('fact_head_constant',fact.replace('factorial(N, F) :-','factorial(N, 7) :-'),'factorial_i64','factorial_head_vars'),
 ('fact_head_alias',fact.replace('factorial(N, F) :-','factorial(N, N) :-'),'factorial_i64','factorial_head_vars'),
 ('fact_dec_alias',fact.replace('N1 is N - 1','N is N - 1').replace('factorial(N1, F1)','factorial(N, F1)'),'factorial_i64','factorial_alias'),
 ('fact_guard_swapped',fact.replace('N > 0','0 < N'),'factorial_i64','factorial_guard'),
 ('fact_combined_alias',fact.replace('F is N * F1','F1 is N * F1'),'factorial_i64','factorial_combine_order'),
 ('fold_nonempty_base',add.replace('([], Acc, Acc)','([0], Acc, Acc)'),'fold_add_i64','wrong_fold_base'),
 ('fold_tail_constant',add.replace('[H|T]','[H|[]]'),'fold_add_i64','fold_head_vars'),
 ('fold_tail_alias',add.replace('[H|T]','[H|H]'),'fold_add_i64','fold_head_vars'),
 ('fold_wrong_tail',add.replace('test_sum(T, Acc1, S)','test_sum(H, Acc1, S)'),'fold_add_i64','fold_recursive_args'),
 ('fold_float_expression',add.replace('Acc + H','Acc + 1.0'),'fold_add_i64','fold_operand_order'),
 ('fold_wrong_base_alias',add.replace('([], Acc, Acc)','([], Acc, B)'),'fold_add_i64','wrong_fold_base'),
 ('builtin_collision',add.replace('test_sum','call'),'fold_add_i64','system_predicate_collision'),
 ('long_name',add.replace('test_sum','x'*65),'fold_add_i64','unsafe_predicate_name'),
 ('traversal_name',add.replace('test_sum',"'../evil'"),'fold_add_i64','unsafe_predicate_name'),
 ('literal_eof_then_quasi',add+'end_of_file.\n{|never_called||data|}.\n','fold_add_i64','literal_eof_term'),
]
for case,source,profile,want in refusals:
    p=OUT/'refused'/f'{case}.pl';p.write_text(source,encoding='utf8')
    r=emit(p,profile)
    save(f'logs/refused-{case}.stdout',r.stdout)
    save(f'logs/refused-{case}.stderr',r.stderr)
    txt(f'logs/refused-{case}.exit',str(r.returncode)+'\n')
    assert (r.returncode,r.stdout,r.stderr)==(2,b'',f'REFUSED {want}\n'.encode()),(case,want,r.returncode,r.stdout,r.stderr)

# Known reviewed input fixtures alone may be consulted for finite SWI oracle
# comparisons. Verify their bytes before execution. No unknown/user/refusal file
# is ever consulted or asserted by the emitter or this harness.
MIN=-9223372036854775808
MAX=9223372036854775807
fold_cases=[([],7),([2,3],7),([1,-1],MAX),([-1,1],MAX),([0],MIN),
            ([],MAX+1),([MAX+1],-1),([MAX+1],MAX),
            ([-3,0,5],-10)]
# Multiplication-specific boundary cases: final zero does not repair an
# overflowing earlier product, and zero must not hide an out-of-range item
# or seed. All expected arithmetic uses unbounded integers.
mul_cases=[([],7),([2,3],7),([-2,3],7),([-3,-2],7),([2,0],MAX),
           ([-1,0],MIN),([0,2],MAX),([1],MIN),([1],MAX),([-1],MIN),
           ([-1],MAX),([0],MIN),([],MAX+1),([0],MAX+1),([MAX+1],0),
           ([MAX+1],-1),([MIN-1],0),([MIN],1),([MAX],1),([MIN],-1)]
# Separate square and prefix-sum tests. An oversized square may be
# cancelled by a negative seed, so checking only prefix sums is insufficient.
sq_cases=[([],7),([2,-3],7),([-2,3],-10),([0],MIN),([],MAX+1),([],MIN-1),
          ([3037000499],0),([-3037000499],0),([3037000500],MIN),([-3037000500],MIN),
          ([3037000500,0],MIN),([1],MAX),([3037000499],MAX),([0,1],MAX),
          ([MAX+1],MIN),([MIN-1],MIN),([MIN],MIN),([MAX],MIN),
          ([1,2,3],-20),([0,-1,2],-10)]
def cases_for_fold(op): return {'mul':mul_cases,'sumsq':sq_cases}.get(op,fold_cases)
def list_lit(xs): return '['+','.join(str(x) for x in xs)+']'
def fold_eval(op,xs,seed):
    a=seed;ok=MIN<=a<=MAX and all(MIN<=x<=MAX for x in xs)
    for x in xs:
        if op=='add': a=a+x
        elif op=='sub': a=a-x
        elif op=='mul': a=a*x
        elif op=='sumsq':
            square=x*x
            ok=ok and MIN<=square<=MAX
            a=a+square
        else: raise AssertionError(op)
        ok=ok and MIN<=a<=MAX
    return a,ok
def oracle(module,name,op):
    p=ROOT/'inputs'/f'{name}.pl'
    assert sha(p.read_bytes())==pins[str(p.relative_to(ROOT))]
    calls=[];expect=[]
    if op=='factorial':
        for n in range(22):
            calls.append(f'findall(R,{name}({n},R),[V{n}]),writeln(V{n})')
            expect.append(str(math.factorial(n)))
        calls.append(f'(\\+ {name}(-1,_)),writeln(none)')
        expect.append('none')
    elif op in ('sum_to','sum_squares_to'):
        for n in range(66):
            calls.append(f'findall(R,{name}({n},R),[V{n}]),writeln(V{n})')
            expect.append(str(n*(n+1)//2 if op=='sum_to' else n*(n+1)*(2*n+1)//6))
        calls.append(f'(\\+ {name}(-1,_)),writeln(none)')
        expect.append('none')
    else:
        for i,(xs,seed) in enumerate(cases_for_fold(op)):
            calls.append(f'findall(R,{name}({list_lit(xs)},{seed},R),[V{i}]),writeln(V{i})')
            expect.append(str(fold_eval(op,xs,seed)[0]))
    r=subprocess.run([SWI,'-q','-f','none','-s',str(p),'-g',','.join(calls),'-t','halt'],
                     capture_output=True,timeout=15)
    save(f'logs/{module}.oracle.stdout',r.stdout);save(f'logs/{module}.oracle.stderr',r.stderr)
    assert r.returncode==0 and not r.stderr and r.stdout.decode().splitlines()==expect,(module,r)
    return expect
def lean_int(x):
    return f'({x} : Int)' if x<0 else str(x)

api_run=subprocess.run([SWI,'-q','-f','none','-s',str(ROOT/'test_api.pl')],capture_output=True,timeout=15)
save('logs/direct_api.stdout',api_run.stdout);save('logs/direct_api.stderr',api_run.stderr)
assert api_run.returncode==0 and api_run.stdout==b'API checks passed\n' and not api_run.stderr,api_run

with tempfile.TemporaryDirectory(prefix='lean-sidecar-') as w:
    wd=Path(w)
    shutil.copyfile(ASSETS/'Pilot.lean',wd/'Pilot.lean')
    def compile(name,expect_exit=0):
        env={**os.environ,'LEAN_PATH':str(wd),'LC_ALL':'C'}
        # The timing wrapper is imported from the earlier reviewed pilot.
        r=subprocess.run([sys.executable,str(ROOT/'run_timed.py'),'20',str(OUT/'logs'/f'{name}.lean.time'),
                          LEAN,'-o',f'{name}.olean',f'{name}.lean'],
                          cwd=wd,env=env,capture_output=True,timeout=24)
        save(f'logs/{name}.lean.stdout',r.stdout);save(f'logs/{name}.lean.stderr',r.stderr)
        txt(f'logs/{name}.lean.exit',str(r.returncode)+'\n')
        assert r.returncode==expect_exit,(name,expect_exit,r.returncode,r.stdout.decode(),r.stderr.decode())
        o=wd/f'{name}.olean'
        if expect_exit==0:
            assert o.exists() and o.stat().st_size>0
            txt(f'logs/{name}.olean.sha256',sha(o.read_bytes())+'\n')
        else:
            assert not o.exists(),name
        return r
    if PROVE:
        # Library obtained from the proposed API, not an unrelated private copy.
        library=emit(ROOT/'inputs/factorial.pl','factorial_i64','library')
        assert library.returncode==0 and not library.stderr and library.stdout==(ASSETS/'Pilot.lean').read_bytes()
        (wd/'Pilot.lean').write_bytes(library.stdout)
        compile('Pilot')
    consumer=['import '+'\nimport '.join(x[0] for x in cases),
              'set_option warningAsError true','set_option autoImplicit false','']
    n_oracle=0
    for module,name,profile,op in cases:
        positive(module,name,profile,op,wd)
        if PROVE: compile(module)
        ns=f'UW_{name}'
        observed=oracle(module,name,op);n_oracle+=len(observed)
        if op=='factorial':
            consumer += [
                f'theorem reuse_{name} (n : Nat) : {ns}.iterate n = {ns}.model n := {ns}.iteration_agrees n',
                f'theorem reuse_checked_{name} (n : Int) (h : 0 ≤ n ∧ n ≤ 20) : {ns}.checked n = some ({ns}.spec n) ∧ Pilot.Fits64 ({ns}.spec n) := {ns}.checked_contract n h',
            ]
            for n,val in enumerate(observed[:-1]):
                consumer.append(f'example : {ns}.model {n} = {val} := by decide')
                ret=f'some {val}' if n<=20 else 'none'
                consumer.append(f'example : {ns}.checked {n} = {ret} := by decide')
            consumer.append(f'example : {ns}.checked (-1) = none := by decide')
        elif op=='sum_to':
            consumer += [
                f'theorem reuse_base_{name} : {ns}.model 0 = 0 := {ns}.model_base',
                f'theorem reuse_step_{name} (n : Nat) : {ns}.model (n + 1) = (n + 1) + {ns}.model n := {ns}.model_step n',
                f'theorem reuse_closed_form_{name} (n : Nat) : 2 * {ns}.model n = n * (n + 1) := {ns}.twice_model n',
            ]
            # The final SWI row is negative-input rejection; the Lean Nat
            # model has no negative inhabitants, not a signed-input wrapper.
            for n,val in enumerate(observed[:-1]):
                consumer.append(f'example : {ns}.model {n} = {val} := by decide')
        elif op=='sum_squares_to':
            consumer += [
                f'theorem reuse_base_{name} : {ns}.model 0 = 0 := {ns}.model_base',
                f'theorem reuse_step_{name} (n : Nat) : {ns}.model (n + 1) = (n + 1) * (n + 1) + {ns}.model n := {ns}.model_step n',
                f'theorem reuse_closed_form_{name} (n : Nat) : 6 * {ns}.model n = n * (n + 1) * (2 * n + 1) := {ns}.six_model n',
            ]
            for n,val in enumerate(observed[:-1]):
                # Oracle is unbounded SWI integers; no signed machine claim.
                assert int(val)==sum(i*i for i in range(1,n+1))
                consumer.append(f'example : {ns}.model {n} = {val} := by decide')
        else:
            squares_arg=f' (squares : {ns}.squaresFit xs)' if op=='sumsq' else ''
            squares_value=' squares' if op=='sumsq' else ''
            consumer.append(f'theorem reuse_{name} (xs : List Int) (seed : Int) (items : {ns}.itemsFit xs){squares_arg} (safe : {ns}.prefixFits seed xs) : {ns}.checked xs seed = some ({ns}.model xs seed) ∧ Pilot.Fits64 ({ns}.model xs seed) := {ns}.checked_contract xs seed items{squares_value} safe')
            for (xs,seed),val in zip(cases_for_fold(op),observed):
                actual,ok=fold_eval(op,xs,seed)
                assert str(actual)==val
                lit=list_lit(xs);seedlit=lean_int(seed);value=lean_int(actual)
                consumer.append(f'example : {ns}.model {lit} {seedlit} = {value} := by decide')
                ret=f'some {value}' if ok else 'none'
                consumer.append(f'example : {ns}.checked {lit} {seedlit} = {ret} := by decide')
    # Alpha-renaming changes the generated name alone, not behavior or proof.
    for base,alias,base_name,alias_name in [('UW_factorial','UW_fact_alias','factorial','fact_alias'),('UW_test_sum','UW_sum_alias','test_sum','sum_alias'),('UW_sub_fold','UW_sub_alias','sub_fold','sub_alias'),('UW_mul_fold','UW_mul_alias','mul_fold','mul_alias'),('UW_sum_squares','UW_sumsq_alias','sum_squares','sumsq_alias'),('UW_sum_to','UW_sum_to_alias','sum_to','sum_to_alias'),('UW_sum_squares_to','UW_sum_squares_to_alias','sum_squares_to','sum_squares_to_alias')]:
        assert (wd/f'{base}.lean').read_text().replace('UW_'+base_name,'UW_'+alias_name)==(wd/f'{alias}.lean').read_text()
    if not PROVE:
        summary={'source_cases':results,'refusal_count':len(refusals),'oracle_rows':n_oracle,
                 'proof_check_status':'NOT EXECUTED (--emit-only)',
                 'total_harness_secs':round(time.monotonic()-TOTAL_START,4)}
        txt('summary.json',json.dumps(summary,indent=2,sort_keys=True)+'\n')
        print(json.dumps(summary,indent=2,sort_keys=True))
        sys.exit(0)
    # Explicit imported controls separate final representability, prefix safety
    # and individually representable items. A final zero is not enough.
    consumer += [
        'theorem mul_max_final_fits : Pilot.Fits64 (UW_mul_fold.model [2,0] Pilot.maxI64) := by decide',
        'theorem mul_max_prefix_bad : ¬ Pilot.PrefixFits UW_mul_fold.step Pilot.maxI64 [2,0] := by decide',
        'theorem mul_min_final_fits : Pilot.Fits64 (UW_mul_fold.model [-1,0] Pilot.minI64) := by decide',
        'theorem mul_min_prefix_bad : ¬ Pilot.PrefixFits UW_mul_fold.step Pilot.minI64 [-1,0] := by decide',
        'theorem mul_item_bad_even_with_zero : UW_mul_fold.itemsFitBool [Pilot.maxI64 + 1] = false := by decide',
        'theorem mul_zero_before_large_is_safe : UW_mul_fold.checked [0,2] Pilot.maxI64 = some 0 := by decide',
        'theorem sq_offset_prefix_fits : Pilot.PrefixFits UW_sum_squares.step Pilot.minI64 [3037000500] := by decide',
        'theorem sq_offset_final_fits : Pilot.Fits64 (UW_sum_squares.model [3037000500] Pilot.minI64) := by decide',
        'theorem sq_offset_item_fits : UW_sum_squares.itemsFitBool [3037000500] = true := by decide',
        'theorem sq_offset_square_bad : UW_sum_squares.squaresFitBool [3037000500] = false := by decide',
        'theorem sq_offset_refused : UW_sum_squares.checked [3037000500] Pilot.minI64 = none := by decide',
        'theorem sq_boundary_fits : UW_sum_squares.squaresFitBool [3037000499,-3037000499] = true := by decide',
        'theorem sq_small_square_fits : UW_sum_squares.squaresFitBool [1] = true := by decide',
        'theorem sq_small_square_sum_bad : UW_sum_squares.checked [1] Pilot.maxI64 = none := by decide',
        'theorem reuse_sumsq_state (seed a x sq total : Int) (input xs : List Int) (hsq : sq = x * x) (hsum : total = a + sq) (state : Pilot.FoldState UW_sum_squares.step UW_sum_squares.safeSuffix seed input a (x :: xs)) : Pilot.Fits64 sq ∧ Pilot.Fits64 total ∧ Pilot.FoldState UW_sum_squares.step UW_sum_squares.safeSuffix seed input total xs := UW_sum_squares.state_advance seed a x sq total input xs hsq hsum state',
    ]
    consumer='\n'.join(consumer)+'\n';(wd/'Consumer.lean').write_text(consumer)
    save('generated/Consumer.lean',consumer.encode());compile('Consumer')
    # Pair the exact generated model theorem with a false imported consumer.
    ok='import UW_factorial\ntheorem base_control : UW_factorial.model 0 = Pilot.fact 0 := UW_factorial.model_eq 0\n'
    bad=ok.replace('Pilot.fact 0 :=','2 :=')
    (wd/'ControlOK.lean').write_text(ok);save('generated/ControlOK.lean',ok.encode());compile('ControlOK')
    (wd/'ControlBad.lean').write_text(bad);save('generated/ControlBad.lean',bad.encode());r=compile('ControlBad',1)
    diag=(r.stdout+r.stderr).decode()
    assert diag.count('error:')==1 and 'type mismatch' in diag and 'UW_factorial.model 0 = Pilot.fact 0 : Prop' in diag and 'UW_factorial.model 0 = 2 : Prop' in diag,diag
    # Same true proposition as ControlOK, but no exported proof witness.
    # Merely naming the positive statement must not supply an absent proof.
    missing=ok.replace('UW_factorial.model_eq 0','UW_factorial.proof_not_supplied 0')
    assert missing!=ok
    (wd/'MissingProof.lean').write_text(missing)
    save('generated/MissingProof.lean',missing.encode())
    r=compile('MissingProof',1)
    diag=(r.stdout+r.stderr).decode()
    assert diag.count('error:')==1 and 'unknown identifier' in diag and 'UW_factorial.proof_not_supplied' in diag,diag
    # A false safety claim with an in-range final zero must still be rejected.
    bad_mul='import UW_mul_fold\nset_option warningAsError true\ntheorem bad_mul_prefix : UW_mul_fold.checked [2,0] Pilot.maxI64 = some 0 := by decide\n'
    (wd/'BadMulPrefix.lean').write_text(bad_mul)
    save('generated/BadMulPrefix.lean',bad_mul.encode())
    r=compile('BadMulPrefix',1)
    diag=(r.stdout+r.stderr).decode()
    assert diag.count('error:')==1 and 'decide' in diag and 'false' in diag,diag
    # Final representability and prefix-sum safety alone cannot justify a
    # sum-of-squares result when the independent square is out of range.
    bad_sq_tests=[
        ('BadSqOffset','UW_sum_squares.checked [3037000500] Pilot.minI64 = some 145474192'),
        ('BadSqPrefix','UW_sum_squares.checked [1] Pilot.maxI64 = some 9223372036854775808'),
    ]
    for bad_name,claim in bad_sq_tests:
        bad_sq=f'import UW_sum_squares\nset_option warningAsError true\ntheorem bad_sq : {claim} := by decide\n'
        (wd/f'{bad_name}.lean').write_text(bad_sq)
        save(f'generated/{bad_name}.lean',bad_sq.encode())
        r=compile(bad_name,1)
        diag=(r.stdout+r.stderr).decode()
        assert diag.count('error:')==1 and 'decide' in diag and 'false' in diag,diag
    # Audit all named definitions and theorems in each generated module plus
    # the independently compiled consumers; use the prior audited Pilot.
    names=['Pilot.mulStep']
    for module,name,profile,op in cases:
        names += [f'UW_{name}.{x}' for x in re.findall(r'^(?:theorem|def) ([A-Za-z][A-Za-z0-9_]*)',(wd/f'{module}.lean').read_text(),re.M)]
    names+=re.findall(r'^theorem ([A-Za-z][A-Za-z0-9_]*)',consumer,re.M)+['base_control']
    audit='import Consumer\nimport ControlOK\nset_option warningAsError true\n'+'\n'.join('#print axioms '+x for x in names)+'\n'
    (wd/'Audit.lean').write_text(audit);save('generated/Audit.lean',audit.encode())
    a=compile('Audit')
    seen={}
    for line in a.stdout.decode().splitlines():
        m=re.fullmatch(r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[(.*?)\])",line)
        assert m,line
        axioms={x.strip() for x in (m.group(2) or '').split(',') if x.strip()}
        assert axioms<={'propext','Classical.choice','Quot.sound'},(m.group(1),axioms)
        assert m.group(1) not in seen;seen[m.group(1)]=sorted(axioms)
    assert set(seen)==set(names)
    # All newly generated Nat declarations and importing proof declarations
    # must be axiom-free, stronger than the pilot's usual approved axiom set.
    tri_names = [f'UW_{name}.{decl}' for name in ('sum_to','sum_to_alias')
                 for decl in ('model','model_base','model_step','twice_model')]
    tri_names += [f'reuse_{decl}_{name}' for name in ('sum_to','sum_to_alias')
                  for decl in ('base','step','closed_form')]
    assert len(tri_names)==14 and all(name in seen and not seen[name] for name in tri_names)
    nsq_names = [f'UW_{name}.{decl}' for name in ('sum_squares_to','sum_squares_to_alias')
                 for decl in ('model','model_base','model_step','polynomial_step','six_model')]
    nsq_names += [f'reuse_{decl}_{name}' for name in ('sum_squares_to','sum_squares_to_alias')
                  for decl in ('base','step','closed_form')]
    assert len(nsq_names)==16 and all(name in seen and not seen[name] for name in nsq_names)
    # Mutate emitted arithmetic only, not the theorem asserting its mapping.
    wrong=(wd/'UW_sub_fold.lean').read_text().replace(':= a - x',':= x - a')
    assert wrong!=(wd/'UW_sub_fold.lean').read_text()
    wrong=wrong.replace('UW_sub_fold','UW_wrong_order');(wd/'WrongOrder.lean').write_text(wrong)
    save('generated/WrongOrder.lean',wrong.encode())
    r=compile('WrongOrder',1)
    assert b'step_matches_library' in wrong.encode()
    diag=(r.stdout+r.stderr).decode()
    assert diag.count('error:')==1 and 'type mismatch' in diag and 'step a x = Pilot.subStep a x : Prop' in diag,diag
    # Multiplication's actual source mapping is independently checked. A wrong
    # operation must fail even though generic fold safety lemmas remain valid.
    wrong_mul=(wd/'UW_mul_fold.lean').read_text().replace(':= a * x',':= a + x')
    assert wrong_mul!=(wd/'UW_mul_fold.lean').read_text()
    wrong_mul=wrong_mul.replace('UW_mul_fold','UW_wrong_mul');(wd/'WrongMul.lean').write_text(wrong_mul)
    save('generated/WrongMul.lean',wrong_mul.encode())
    r=compile('WrongMul',1)
    diag=(r.stdout+r.stderr).decode()
    assert diag.count('error:')==1 and 'type mismatch' in diag and 'step a x = Pilot.mulStep a x : Prop' in diag,diag
    # A syntactically well-formed mutant suppressing the second operation
    # must not pass the fixed step-mapping theorem.
    original_sq=(wd/'UW_sum_squares.lean').read_text()
    wrong_sq=original_sq.replace(':= a + (x * x)',':= a + x',1)
    assert wrong_sq!=original_sq
    wrong_sq=wrong_sq.replace('UW_sum_squares','UW_wrong_sq')
    (wd/'WrongSqStep.lean').write_text(wrong_sq)
    save('generated/WrongSqStep.lean',wrong_sq.encode())
    r=compile('WrongSqStep',1)
    diag=(r.stdout+r.stderr).decode()
    assert 'type mismatch' in diag and 'step a x =' in diag,diag
    # Independent closed-form consumer can use only an exported proof, and
    # a well-formed but false closed equality must fail kernel reduction.
    bad_tri = 'import UW_sum_to\nset_option warningAsError true\ntheorem bad_tri : 2 * UW_sum_to.model 5 = 29 := by decide\n'
    (wd/'BadTriClosedForm.lean').write_text(bad_tri)
    save('generated/BadTriClosedForm.lean',bad_tri.encode())
    r=compile('BadTriClosedForm',1)
    diag=(r.stdout+r.stderr).decode()
    assert diag.count('error:')==1 and 'decide' in diag and 'false' in diag,diag
    # Mutate the generated recurrence itself; retain the original model-step
    # claim and closed-form theorem, so a different operation cannot pass.
    original_tri=(wd/'UW_sum_to.lean').read_text()
    wrong_tri=original_tri.replace('=> (n + 1) + model n','=> (n + 1) * model n',1)
    assert wrong_tri!=original_tri
    wrong_tri=wrong_tri.replace('UW_sum_to','UW_wrong_tri')
    (wd/'WrongTriStep.lean').write_text(wrong_tri)
    save('generated/WrongTriStep.lean',wrong_tri.encode())
    r=compile('WrongTriStep',1)
    diag=(r.stdout+r.stderr).decode()
    assert 'type mismatch' in diag and 'model (n + 1)' in diag,diag
    wrong_base=original_tri.replace('| 0 => 0','| 0 => 1',1).replace('UW_sum_to','UW_wrong_tri_base')
    assert wrong_base!=original_tri
    (wd/'WrongTriBase.lean').write_text(wrong_base)
    save('generated/WrongTriBase.lean',wrong_base.encode())
    r=compile('WrongTriBase',1)
    diag=(r.stdout+r.stderr).decode()
    assert 'type mismatch' in diag and 'model 0 = 0' in diag,diag
    # False square-prefix formula and altered model source must not compile.
    bad_nsq = 'import UW_sum_squares_to\nset_option warningAsError true\ntheorem bad_nsq : 6 * UW_sum_squares_to.model 5 = 329 := by decide\n'
    (wd/'BadNatSqClosedForm.lean').write_text(bad_nsq)
    save('generated/BadNatSqClosedForm.lean',bad_nsq.encode())
    r=compile('BadNatSqClosedForm',1)
    diag=(r.stdout+r.stderr).decode()
    assert diag.count('error:')==1 and 'decide' in diag and 'false' in diag,diag
    original_nsq=(wd/'UW_sum_squares_to.lean').read_text()
    wrong_nsq=original_nsq.replace('=> (n + 1) * (n + 1) + model n','=> (n + 1) + model n',1)
    assert wrong_nsq!=original_nsq
    wrong_nsq=wrong_nsq.replace('UW_sum_squares_to','UW_wrong_nsq')
    (wd/'WrongNatSqStep.lean').write_text(wrong_nsq)
    save('generated/WrongNatSqStep.lean',wrong_nsq.encode())
    r=compile('WrongNatSqStep',1)
    diag=(r.stdout+r.stderr).decode()
    assert 'type mismatch' in diag and 'model (n + 1)' in diag,diag
    wrong_nsq_base=original_nsq.replace('| 0 => 0','| 0 => 1',1).replace('UW_sum_squares_to','UW_wrong_nsq_base')
    assert wrong_nsq_base!=original_nsq
    (wd/'WrongNatSqBase.lean').write_text(wrong_nsq_base)
    save('generated/WrongNatSqBase.lean',wrong_nsq_base.encode())
    r=compile('WrongNatSqBase',1)
    diag=(r.stdout+r.stderr).decode()
    assert 'type mismatch' in diag and 'model 0 = 0' in diag,diag
    txt('logs/axioms.json',json.dumps(seen,indent=2,sort_keys=True)+'\n')
    timings={}
    for p in (OUT/'logs').glob('*.lean.time'):
        m=re.fullmatch(r'elapsed_s=(\d+(?:\.\d+)?) maxrss_kib=(\d+) exit=(\d+)\n',p.read_text())
        timings[p.name.removesuffix('.lean.time')]={'elapsed_s':float(m[1]),'maxrss_kib':int(m[2]),'exit':int(m[3])}
    assert len(timings)==32 and sum(v['exit']==0 for v in timings.values())==18 and sum(v['exit']==1 for v in timings.values())==14
    summary={'source_cases':results,'refusal_count':len(refusals),'oracle_rows':n_oracle,
             'proof_check_status':'EXECUTED', 'compiled_positive_modules':18,'generated_proof_rejections':13, 'missing_proof_rejections':1,
             'audited_constants':len(seen),'axiom_free':sum(not x for x in seen.values()),
             'total_harness_secs':round(time.monotonic()-TOTAL_START,4),
             'checker_summed_secs':round(sum(v['elapsed_s'] for v in timings.values()),4),
             'peak_checker_rss_kib':max(v['maxrss_kib'] for v in timings.values()),
             'checker_timings':timings,
             'scope':'mathematical models, not machine i64 or formal source equivalence'}
    txt('summary.json',json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,indent=2,sort_keys=True))
