-- Standalone mathematical model. Fractions need not be reduced.
-- This does not lower Prolog or certify the grammar that supplies premises.
namespace ExactUnits

structure Q where
  num : Int
  den : Int
  denPos : 0 < den

structure Scale where
  num : Int
  den : Int
  numPos : 0 < num
  denPos : 0 < den

def lt (x y : Q) : Prop := x.num * y.den < y.num * x.den
def le (x y : Q) : Prop := x.num * y.den ≤ y.num * x.den
def eqv (x y : Q) : Prop := x.num * y.den = y.num * x.den

def scale (s : Scale) (x : Q) : Q :=
  ⟨x.num * s.num, x.den * s.den, Int.mul_pos x.denPos s.denPos⟩

private theorem cross (s : Scale) (x y : Q) :
    (scale s x).num * (scale s y).den =
      (x.num * y.den) * (s.num * s.den) := by
  unfold scale
  dsimp
  ac_rfl

theorem lt_scale_iff (s : Scale) (x y : Q) :
    lt (scale s x) (scale s y) ↔ lt x y := by
  unfold lt
  rw [cross s x y, cross s y x]
  have h := Int.mul_pos s.numPos s.denPos
  exact ⟨fun t => Int.lt_of_mul_lt_mul_right t (Int.le_of_lt h),
    fun t => Int.mul_lt_mul_of_pos_right t h⟩

theorem le_scale_iff (s : Scale) (x y : Q) :
    le (scale s x) (scale s y) ↔ le x y := by
  unfold le
  rw [cross s x y, cross s y x]
  have h := Int.mul_pos s.numPos s.denPos
  exact ⟨fun t => Int.le_of_mul_le_mul_right t h,
    fun t => Int.mul_le_mul_of_nonneg_right t (Int.le_of_lt h)⟩

theorem eq_scale_iff (s : Scale) (x y : Q) :
    eqv (scale s x) (scale s y) ↔ eqv x y := by
  unfold eqv
  rw [cross s x y, cross s y x]
  exact Int.mul_eq_mul_right_iff (Int.ne_of_gt (Int.mul_pos s.numPos s.denPos))

-- > and ≥ are reversed < and ≤, so the same two proofs cover them.
inductive Op where | lt | le | gt | ge

def compare (op : Op) (x y : Q) : Prop :=
  match op with
  | .lt => lt x y
  | .le => le x y
  | .gt => lt y x
  | .ge => le y x

theorem compare_scale_iff (s : Scale) (op : Op) (x y : Q) :
    compare op (scale s x) (scale s y) ↔ compare op x y := by
  cases op <;> simp [compare, lt_scale_iff, le_scale_iff]

structure Interval where
  lo : Q
  hi : Q
  loClosed : Bool
  hiClosed : Bool

def valid (i : Interval) : Prop :=
  lt i.lo i.hi ∨ (eqv i.lo i.hi ∧ i.loClosed = true ∧ i.hiClosed = true)

def scaleInterval (s : Scale) (i : Interval) : Interval :=
  ⟨scale s i.lo, scale s i.hi, i.loClosed, i.hiClosed⟩

theorem valid_scale_iff (s : Scale) (i : Interval) :
    valid (scaleInterval s i) ↔ valid i := by
  simp [valid, scaleInterval, lt_scale_iff, eq_scale_iff]

def contains (i : Interval) (x : Q) : Prop :=
  (lt i.lo x ∨ (eqv i.lo x ∧ i.loClosed = true)) ∧
  (lt x i.hi ∨ (eqv x i.hi ∧ i.hiClosed = true))

theorem contains_scale_iff (s : Scale) (i : Interval) (x : Q) :
    contains (scaleInterval s i) (scale s x) ↔ contains i x := by
  simp [contains, scaleInterval, lt_scale_iff, eq_scale_iff]

-- Endpoint conditions for universal entailment of one comparison.
def supports (i : Interval) (op : Op) (t : Q) : Prop :=
  match op with
  | .lt => lt i.hi t ∨ (eqv i.hi t ∧ i.hiClosed = false)
  | .le => le i.hi t
  | .gt => lt t i.lo ∨ (eqv i.lo t ∧ i.loClosed = false)
  | .ge => le t i.lo

def complement : Op → Op
  | .lt => .ge
  | .le => .gt
  | .gt => .le
  | .ge => .lt

def refutes (i : Interval) (op : Op) (t : Q) : Prop :=
  supports i (complement op) t

theorem supports_scale_iff (s : Scale) (i : Interval) (op : Op) (t : Q) :
    supports (scaleInterval s i) op (scale s t) ↔ supports i op t := by
  cases op <;> simp [supports, scaleInterval, lt_scale_iff, le_scale_iff, eq_scale_iff]

theorem refutes_scale_iff (s : Scale) (i : Interval) (op : Op) (t : Q) :
    refutes (scaleInterval s i) op (scale s t) ↔ refutes i op t :=
  supports_scale_iff s i (complement op) t

inductive Dim where | length | speed deriving DecidableEq

structure Measurement where
  interval : Interval
  dim : Dim

structure Query where
  op : Op
  threshold : Q
  dim : Dim

def applicable (m : Measurement) (q : Query) : Prop :=
  valid m.interval ∧ m.dim = q.dim

def positive (m : Measurement) (q : Query) : Prop :=
  applicable m q ∧ supports m.interval q.op q.threshold

def negative (m : Measurement) (q : Query) : Prop :=
  applicable m q ∧ refutes m.interval q.op q.threshold

theorem invalid_no_sign (m : Measurement) (q : Query) (h : ¬ applicable m q) :
    ¬ positive m q ∧ ¬ negative m q :=
  ⟨fun p => h p.1, fun n => h n.1⟩

def scaleMeasurement (s : Scale) (m : Measurement) : Measurement :=
  ⟨scaleInterval s m.interval, m.dim⟩
def scaleQuery (s : Scale) (q : Query) : Query :=
  ⟨q.op, scale s q.threshold, q.dim⟩

theorem applicable_scale_iff (s : Scale) (m : Measurement) (q : Query) :
    applicable (scaleMeasurement s m) (scaleQuery s q) ↔ applicable m q := by
  simp [applicable, scaleMeasurement, scaleQuery, valid_scale_iff]

theorem positive_scale_iff (s : Scale) (m : Measurement) (q : Query) :
    positive (scaleMeasurement s m) (scaleQuery s q) ↔ positive m q := by
  unfold positive
  rw [applicable_scale_iff]
  simp [scaleMeasurement, scaleQuery, supports_scale_iff]

theorem negative_scale_iff (s : Scale) (m : Measurement) (q : Query) :
    negative (scaleMeasurement s m) (scaleQuery s q) ↔ negative m q := by
  unfold negative
  rw [applicable_scale_iff]
  simp [scaleMeasurement, scaleQuery, refutes_scale_iff]

-- An extensional sign set is unaffected by reordering or duplication.
def allApplicable (ms : List Measurement) (q : Query) : Prop :=
  ∀ m, m ∈ ms → applicable m q

theorem applicability_membership_iff (ms ns : List Measurement) (q : Query)
    (h : ∀ m, m ∈ ms ↔ m ∈ ns) :
    allApplicable ms q ↔ allApplicable ns q := by
  constructor
  · intro hm m hn
    exact hm m ((h m).2 hn)
  · intro hn m hm
    exact hn m ((h m).1 hm)

def hasPositive (ms : List Measurement) (q : Query) : Prop :=
  ∃ m, m ∈ ms ∧ positive m q
def hasNegative (ms : List Measurement) (q : Query) : Prop :=
  ∃ m, m ∈ ms ∧ negative m q

theorem aggregate_membership_iff (ms ns : List Measurement) (q : Query)
    (h : ∀ m, m ∈ ms ↔ m ∈ ns) :
    (hasPositive ms q ↔ hasPositive ns q) ∧
    (hasNegative ms q ↔ hasNegative ns q) := by
  constructor
  · constructor
    · rintro ⟨m, hm, p⟩
      exact ⟨m, (h m).1 hm, p⟩
    · rintro ⟨m, hm, p⟩
      exact ⟨m, (h m).2 hm, p⟩
  · constructor
    · rintro ⟨m, hm, n⟩
      exact ⟨m, (h m).1 hm, n⟩
    · rintro ⟨m, hm, n⟩
      exact ⟨m, (h m).2 hm, n⟩

-- Independently stated exact values (the runtime also tests these).
theorem speed_exact : eqv (scale ⟨5,18,by decide,by decide⟩ ⟨36,1,by decide⟩)
    ⟨10,1,by decide⟩ := by unfold eqv; decide
theorem foot_exact : eqv (scale ⟨381,1250,by decide,by decide⟩ ⟨3,1,by decide⟩)
    ⟨9144,10000,by decide⟩ := by unfold eqv; decide
theorem centimetre_exact : eqv (scale ⟨1,100,by decide,by decide⟩ ⟨35,1,by decide⟩)
    ⟨35,100,by decide⟩ := by unfold eqv; decide

-- A positive-but-incorrect conversion factor still preserves order. It
-- cannot satisfy this independently declared physical conversion equality.
theorem rounded_speed_wrong : ¬ eqv (scale ⟨2777778,10000000,by decide,by decide⟩
    ⟨36,1,by decide⟩) ⟨10,1,by decide⟩ := by unfold eqv; decide

#print axioms lt_scale_iff
#print axioms le_scale_iff
#print axioms compare_scale_iff
#print axioms eq_scale_iff
#print axioms valid_scale_iff
#print axioms contains_scale_iff
#print axioms supports_scale_iff
#print axioms refutes_scale_iff
#print axioms invalid_no_sign
#print axioms applicable_scale_iff
#print axioms positive_scale_iff
#print axioms negative_scale_iff
#print axioms aggregate_membership_iff
#print axioms applicability_membership_iff
#print axioms speed_exact
#print axioms foot_exact
#print axioms centimetre_exact
#print axioms rounded_speed_wrong

end ExactUnits
