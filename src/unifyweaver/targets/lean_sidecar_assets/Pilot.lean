import Std

set_option autoImplicit false
set_option warningAsError true
set_option maxRecDepth 1024

namespace Pilot

def minI64 : Int := -9223372036854775808
def maxI64 : Int := 9223372036854775807

def Fits64 (n : Int) : Prop := minI64 ≤ n ∧ n ≤ maxI64
instance (n : Int) : Decidable (Fits64 n) :=
  inferInstanceAs (Decidable (minI64 ≤ n ∧ n ≤ maxI64))

-- Natural recursion matching the generated FactorialNat definition.
def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

theorem fact_base : fact 0 = 1 := rfl

theorem fact_step (n : Nat) : fact (n + 1) = (n + 1) * fact n := rfl

theorem fact_positive (n : Nat) : 0 < fact n := by
  induction n with
  | zero => decide
  | succ n ih => exact Nat.mul_pos (Nat.succ_pos n) ih

theorem fact_step_le (n : Nat) : fact n ≤ fact (n + 1) := by
  calc
    fact n = 1 * fact n := by simp
    _ ≤ (n + 1) * fact n :=
      Nat.mul_le_mul_right (fact n) (Nat.succ_le_succ (Nat.zero_le n))
    _ = fact (n + 1) := rfl

theorem fact_mono (a b : Nat) (h : a ≤ b) : fact a ≤ fact b := by
  induction h with
  | refl => exact Nat.le_refl _
  | step h ih => exact Nat.le_trans ih (fact_step_le _)

theorem fact20_value : fact 20 = 2432902008176640000 := by decide
theorem fact21_value : fact 21 = 51090942171709440000 := by decide
theorem fact20_fits : fact 20 ≤ 9223372036854775807 := by decide
theorem fact21_exceeds : 9223372036854775807 < fact 21 := by decide

-- Match the Rattle specification's total integer filler for negative input.
def factorialSpec : Int → Int
  | .ofNat n => Int.ofNat (fact n)
  | .negSucc _ => 0

theorem factorial_bounded (n : Nat) (h : n ≤ 20) :
    Fits64 (Int.ofNat (fact n)) := by
  have h' := Nat.le_trans (fact_mono n 20 h) fact20_fits
  change -9223372036854775808 ≤ (fact n : Int) ∧ (fact n : Int) ≤ 9223372036854775807
  omega

theorem factorial_spec_bounded (n : Int) (lo : 0 ≤ n) (hi : n ≤ 20) :
    Fits64 (factorialSpec n) := by
  cases n with
  | ofNat k =>
    change (k : Int) ≤ 20 at hi
    have hk : k ≤ 20 := by omega
    exact factorial_bounded k hk
  | negSucc k => omega

-- Forward iteration corresponding to the mathematical 1..=n loop.
-- This is a structurally terminating Nat model; no claim about machine execution.
def factIter (acc k : Nat) : Nat → Nat
  | 0 => acc
  | remaining + 1 => factIter (acc * (k + 1)) (k + 1) remaining

theorem factIter_invariant (k remaining : Nat) :
    factIter (fact k) k remaining = fact (k + remaining) := by
  induction remaining generalizing k with
  | zero => simp [factIter]
  | succ remaining ih =>
    change factIter (fact k * (k + 1)) (k + 1) remaining = fact (k + (remaining + 1))
    rw [Nat.mul_comm (fact k) (k + 1)]
    change factIter (fact (k + 1)) (k + 1) remaining = _
    rw [ih]
    congr 1
    omega

def factTrace (acc k : Nat) : Nat → List Nat
  | 0 => [acc]
  | remaining + 1 => acc :: factTrace (acc * (k + 1)) (k + 1) remaining

theorem factTrace_fits (k remaining : Nat) (h : k + remaining ≤ 20) :
    ∀ z ∈ factTrace (fact k) k remaining, Fits64 (z : Int) := by
  induction remaining generalizing k with
  | zero =>
    intro z hz
    have hz' : z = fact k := by simpa [factTrace] using hz
    rw [hz']
    exact factorial_bounded k (by omega)
  | succ remaining ih =>
    intro z hz
    change z ∈ fact k :: factTrace (fact k * (k + 1)) (k + 1) remaining at hz
    rw [List.mem_cons] at hz
    cases hz with
    | inl e =>
      rw [e]
      exact factorial_bounded k (by omega)
    | inr hmem =>
      rw [Nat.mul_comm (fact k) (k + 1)] at hmem
      change z ∈ factTrace (fact (k + 1)) (k + 1) remaining at hmem
      exact ih (k + 1) (by omega) z hmem

theorem fact_iteration (n : Nat) : factIter 1 0 n = fact n := by
  have h := factIter_invariant 0 n
  simpa [fact] using h

theorem fact_iteration_fits (n : Nat) (h : n ≤ 20) :
    ∀ z ∈ factTrace 1 0 n, Fits64 (z : Int) := by
  exact factTrace_fits 0 n (by omega)

theorem fact21_not_fits : ¬ Fits64 (Int.ofNat (fact 21)) := by decide

-- A separate mathematical checked wrapper, NOT a machine i64 or ABI proof.
def factorialChecked (n : Int) : Option Int :=
  if 0 ≤ n ∧ n ≤ 20 then some (factorialSpec n) else none

theorem factorial_checked_ok (n : Int) (h : 0 ≤ n ∧ n ≤ 20) :
    factorialChecked n = some (factorialSpec n) ∧ Fits64 (factorialSpec n) := by
  exact ⟨by simp [factorialChecked, h], factorial_spec_bounded n h.1 h.2⟩

theorem factorial_checked_bad (n : Int) (h : ¬ (0 ≤ n ∧ n ≤ 20)) :
    factorialChecked n = none := by
  simp [factorialChecked, h]

-- Generic ordered left fold. No commutativity or associativity premise.
def runFold (f : Int → Int → Int) (a : Int) : List Int → Int
  | [] => a
  | x :: xs => runFold f (f a x) xs

-- Seed and each intermediate accumulator must fit, including final result.
def PrefixFits (f : Int → Int → Int) (a : Int) : List Int → Prop
  | [] => Fits64 a
  | x :: xs => Fits64 a ∧ PrefixFits f (f a x) xs

def prefixDecidable (f : Int → Int → Int) (a : Int) (xs : List Int) :
    Decidable (PrefixFits f a xs) :=
  match xs with
  | [] => inferInstanceAs (Decidable (Fits64 a))
  | x :: xs =>
    letI : Decidable (PrefixFits f (f a x) xs) := prefixDecidable f (f a x) xs
    inferInstanceAs (Decidable (Fits64 a ∧ PrefixFits f (f a x) xs))

instance (f : Int → Int → Int) (a : Int) (xs : List Int) : Decidable (PrefixFits f a xs) :=
  prefixDecidable f a xs

theorem runFold_eq_foldl (f : Int → Int → Int) (a : Int) (xs : List Int) :
    runFold f a xs = xs.foldl f a := by
  induction xs generalizing a with
  | nil => rfl
  | cons x xs ih => simpa [runFold] using ih (f a x)

theorem runFold_append (f : Int → Int → Int) (a : Int) (xs ys : List Int) :
    runFold f a (xs ++ ys) = runFold f (runFold f a xs) ys := by
  induction xs generalizing a with
  | nil => rfl
  | cons x xs ih => simpa [runFold] using ih (f a x)

theorem prefix_seed (f : Int → Int → Int) (a : Int) (xs : List Int)
    (h : PrefixFits f a xs) : Fits64 a := by
  cases xs with
  | nil => exact h
  | cons x xs => exact h.1

theorem prefix_result (f : Int → Int → Int) (a : Int) (xs : List Int)
    (h : PrefixFits f a xs) : Fits64 (runFold f a xs) := by
  induction xs generalizing a with
  | nil => exact h
  | cons x xs ih => exact ih (f a x) h.2

theorem prefix_append (f : Int → Int → Int) (a : Int) (xs ys : List Int) :
    PrefixFits f a (xs ++ ys) ↔
      PrefixFits f a xs ∧ PrefixFits f (runFold f a xs) ys := by
  induction xs generalizing a with
  | nil =>
    constructor
    · intro h
      exact ⟨prefix_seed f a ys h, h⟩
    · intro h
      exact h.2
  | cons x xs ih =>
    change (Fits64 a ∧ PrefixFits f (f a x) (xs ++ ys)) ↔
      (Fits64 a ∧ PrefixFits f (f a x) xs) ∧
        PrefixFits f (runFold f (f a x) xs) ys
    rw [ih (f a x)]
    constructor
    · intro h
      exact ⟨⟨h.1, h.2.1⟩, h.2.2⟩
    · intro h
      exact ⟨h.1.1, h.1.2, h.2⟩

-- The list-prefix predicate is also exactly the all-prefix result condition.
theorem prefix_all (f : Int → Int → Int) (a : Int) (xs : List Int) :
    PrefixFits f a xs ↔
      ∀ pre post : List Int, pre ++ post = xs → Fits64 (runFold f a pre) := by
  constructor
  · intro h pre post e
    have hp : PrefixFits f a (pre ++ post) := e.symm ▸ h
    exact prefix_result f a pre ((prefix_append f a pre post).1 hp).1
  · intro h
    induction xs generalizing a with
    | nil => exact h [] [] rfl
    | cons x xs ih =>
      change Fits64 a ∧ PrefixFits f (f a x) xs
      constructor
      · exact h [] (x :: xs) rfl
      · apply ih (f a x)
        intro pre post e
        have hp := h (x :: pre) post (congrArg (List.cons x) e)
        exact hp

-- Direct analogue of the AnTT shared-fold State/Law module.
-- R and Safe may be arbitrary propositions; the law must actually be proved.
def FoldState (f : Int → Int → Int) (R : Int → List Int → Prop)
    (seed : Int) (input : List Int) (a : Int) (rest : List Int) : Prop :=
  ∃ front : List Int, input = front ++ rest ∧
    a = runFold f seed front ∧ R a rest

def StepLaw (f : Int → Int → Int) (R : Int → List Int → Prop)
    (Safe : Int → Int → Prop) : Prop :=
  ∀ a x xs, R a (x :: xs) → Safe a x ∧ R (f a x) xs

theorem fold_start (f : Int → Int → Int) (R : Int → List Int → Prop)
    (seed : Int) (input : List Int) (h : R seed input) :
    FoldState f R seed input seed input :=
  ⟨[], rfl, rfl, h⟩

theorem fold_advance (f : Int → Int → Int) (R : Int → List Int → Prop)
    (Safe : Int → Int → Prop) (law : StepLaw f R Safe)
    (seed a x : Int) (input xs : List Int)
    (state : FoldState f R seed input a (x :: xs)) :
    Safe a x ∧ FoldState f R seed input (f a x) xs := by
  obtain ⟨front, hshape, hacc, hr⟩ := state
  obtain ⟨hsafe, hr'⟩ := law a x xs hr
  refine ⟨hsafe, front ++ [x], ?_, ?_, hr'⟩
  · rw [hshape, List.append_assoc]
    rfl
  · rw [runFold_append, ← hacc]
    rfl

theorem fold_finish (f : Int → Int → Int) (R : Int → List Int → Prop)
    (seed a : Int) (input : List Int)
    (state : FoldState f R seed input a []) :
    a = runFold f seed input ∧ R a [] := by
  obtain ⟨front, hshape, hacc, hr⟩ := state
  have e : input = front := by simpa using hshape
  rw [e]
  exact ⟨hacc, hr⟩

theorem fold_prefix_law (f : Int → Int → Int) :
    StepLaw f (PrefixFits f) (fun a x => Fits64 (f a x)) := by
  intro a x xs h
  change Fits64 a ∧ PrefixFits f (f a x) xs at h
  exact ⟨prefix_seed f (f a x) xs h.2, h.2⟩

-- An independent equality connecting a proposed actual update to f is required.
-- This models the proof interface, not a proof of any machine arithmetic operation.
theorem fold_advance_actual (f : Int → Int → Int) (seed a x actual : Int)
    (input xs : List Int) (agree : actual = f a x)
    (state : FoldState f (PrefixFits f) seed input a (x :: xs)) :
    Fits64 actual ∧ FoldState f (PrefixFits f) seed input actual xs := by
  subst actual
  exact fold_advance f (PrefixFits f) (fun a x => Fits64 (f a x))
    (fold_prefix_law f) seed a x input xs state

theorem fold_measure_decreases (x : Int) (xs : List Int) :
    xs.length < (x :: xs).length := Nat.lt_succ_self _

-- Checked mathematical execution: validates seed, then each accumulator before returning.
def checkedFold (f : Int → Int → Int) (a : Int) : List Int → Option Int
  | [] => if Fits64 a then some a else none
  | x :: xs => if Fits64 a then checkedFold f (f a x) xs else none

theorem checked_some_iff (f : Int → Int → Int) (a : Int) (xs : List Int) (v : Int) :
    checkedFold f a xs = some v ↔ PrefixFits f a xs ∧ runFold f a xs = v := by
  induction xs generalizing a with
  | nil =>
    by_cases h : Fits64 a <;> simp [checkedFold, PrefixFits, runFold, h]
  | cons x xs ih =>
    by_cases h : Fits64 a <;> simp [checkedFold, PrefixFits, runFold, h, ih]

theorem checked_safe (f : Int → Int → Int) (a : Int) (xs : List Int)
    (h : PrefixFits f a xs) :
    checkedFold f a xs = some (runFold f a xs) := by
  exact (checked_some_iff f a xs _).2 ⟨h, rfl⟩

theorem checked_none_iff (f : Int → Int → Int) (a : Int) (xs : List Int) :
    checkedFold f a xs = none ↔ ¬ PrefixFits f a xs := by
  cases e : checkedFold f a xs with
  | none =>
    constructor
    · intro _ h
      have p := checked_safe f a xs h
      rw [e] at p
      contradiction
    · intro _
      rfl
  | some v =>
    have h := ((checked_some_iff f a xs v).1 e).1
    simp [h]

def addStep (a x : Int) : Int := a + x
def subStep (a x : Int) : Int := a - x
def mulStep (a x : Int) : Int := a * x
def reverseSubStep (a x : Int) : Int := x - a

-- Precondition of the Rattle slice: source element values are i64 too.
def ItemsFit (xs : List Int) : Prop := ∀ x ∈ xs, Fits64 x

-- A refinement of the mathematical result, not a machine-word encoding.
def Bounded64 := { n : Int // Fits64 n }

def boundedFold (f : Int → Int → Int) (a : Int) (xs : List Int)
    (h : PrefixFits f a xs) : Bounded64 :=
  ⟨runFold f a xs, prefix_result f a xs h⟩

theorem bounded_add_contract (seed : Int) (xs : List Int)
    (safe : PrefixFits addStep seed xs) :
    (boundedFold addStep seed xs safe).val = xs.foldl addStep seed :=
  runFold_eq_foldl addStep seed xs

theorem bounded_sub_contract (seed : Int) (xs : List Int)
    (safe : PrefixFits subStep seed xs) :
    (boundedFold subStep seed xs safe).val = xs.foldl subStep seed :=
  runFold_eq_foldl subStep seed xs

-- Explicit mathematical representation of &[i64] inputs as individually in-range Ints.
theorem slice_contract (f : Int → Int → Int) (seed : Int) (xs : List Int)
    (items : ItemsFit xs) (safe : PrefixFits f seed xs) :
    ItemsFit xs ∧
    checkedFold f seed xs = some (xs.foldl f seed) ∧
    Fits64 (xs.foldl f seed) := by
  have e := runFold_eq_foldl f seed xs
  exact ⟨items, e ▸ checked_safe f seed xs safe, e ▸ prefix_result f seed xs safe⟩

-- Closed controls use kernel reduction, not native_decide.
theorem add_7_2_3 : checkedFold addStep 7 [2,3] = some 12 := by decide
theorem sub_7_2_3 : checkedFold subStep 7 [2,3] = some 2 := by decide
theorem reverse_sub_7_2_3 : checkedFold reverseSubStep 7 [2,3] = some 8 := by decide
theorem add_max_final : Fits64 (runFold addStep maxI64 [1,-1]) := by decide
theorem add_max_prefix_bad : ¬ PrefixFits addStep maxI64 [1,-1] := by decide
theorem add_max_checked_bad : checkedFold addStep maxI64 [1,-1] = none := by decide
theorem sub_max_final : Fits64 (runFold subStep maxI64 [-1,1]) := by decide
theorem sub_max_prefix_bad : ¬ PrefixFits subStep maxI64 [-1,1] := by decide
theorem sub_max_checked_bad : checkedFold subStep maxI64 [-1,1] = none := by decide
theorem sub_min_zero : checkedFold subStep minI64 [0] = some minI64 := by decide
theorem reverse_sub_min_bad : checkedFold reverseSubStep minI64 [0] = none := by decide
theorem empty_bad_seed : checkedFold addStep (maxI64 + 1) [] = none := by decide
theorem factorial_20_ok : factorialChecked 20 = some 2432902008176640000 := by decide
theorem factorial_21_bad : factorialChecked 21 = none := by decide
theorem factorial_negative_bad : factorialChecked (-1) = none := by decide
theorem wrong_init_empty_witness : runFold addStep 0 [] ≠ runFold addStep 7 [] := by decide
theorem bad_post_bound : ¬ Fits64 (addStep maxI64 1) := by decide
theorem constant_measure_bad : ¬ ((0 : Nat) < 0) := by decide
theorem wrong_init_witness : runFold addStep 0 [2,3] ≠ runFold addStep 7 [2,3] := by decide
theorem wrong_op_witness : runFold addStep 7 [2,3] ≠ runFold subStep 7 [2,3] := by decide
theorem reverse_sub_witness : runFold reverseSubStep 7 [2,3] ≠ runFold subStep 7 [2,3] := by decide

end Pilot
