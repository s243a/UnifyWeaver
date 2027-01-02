-- Abstract finite signed-evidence model. Context and provenance are opaque IDs.
namespace Provenance
inductive Qual where | hard | assumed | default | likely | probably
  deriving DecidableEq
inductive State where | pos | neg | straddle | blocked
  deriving DecidableEq
structure Row where
  context : Nat
  qual : Qual
  state : State
  source : Nat
  premise : Nat
  deriving DecidableEq

def witness (rs : List Row) (c : Nat) (s : State) : Prop :=
  ∃ r, r ∈ rs ∧ r.context = c ∧ r.qual = .hard ∧ r.state = s
def relevant (rs : List Row) (c : Nat) : Prop :=
  ∃ r, r ∈ rs ∧ r.context = c ∧ r.qual ≠ .default
def eligible (rs : List Row) (c : Nat) : Prop := ¬ relevant rs c

theorem append_qualified (rs qs : List Row) (c : Nat) (s : State)
    (h : ∀ r, r ∈ qs → r.qual ≠ .hard) :
    witness (rs ++ qs) c s ↔ witness rs c s := by
  constructor
  · rintro ⟨r, hm, hc, hq, hs⟩
    rcases List.mem_append.mp hm with hm | hm
    · exact ⟨r, hm, hc, hq, hs⟩
    · exact False.elim (h r hm hq)
  · rintro ⟨r, hm, hc, hq, hs⟩
    exact ⟨r, List.mem_append.mpr (Or.inl hm), hc, hq, hs⟩

-- Applies independently to positive and negative signs, so conflict persists.
theorem signs_qualified (rs qs : List Row) (c : Nat)
    (h : ∀ r, r ∈ qs → r.qual ≠ .hard) :
    (witness (rs ++ qs) c .pos ↔ witness rs c .pos) ∧
    (witness (rs ++ qs) c .neg ↔ witness rs c .neg) :=
  ⟨append_qualified rs qs c .pos h, append_qualified rs qs c .neg h⟩

theorem membership_preserves (rs qs : List Row) (c : Nat) (s : State)
    (h : ∀ r, r ∈ rs ↔ r ∈ qs) : witness rs c s ↔ witness qs c s := by
  constructor
  · rintro ⟨r, hm,hc,hq,hs⟩
    exact ⟨r,(h r).1 hm,hc,hq,hs⟩
  · rintro ⟨r, hm,hc,hq,hs⟩
    exact ⟨r,(h r).2 hm,hc,hq,hs⟩

theorem default_membership_preserves (rs qs : List Row) (c : Nat)
    (h : ∀ r, r ∈ rs ↔ r ∈ qs) : eligible rs c ↔ eligible qs c := by
  constructor
  · intro e
    rintro ⟨r,hm,hc,hq⟩
    exact e ⟨r,(h r).2 hm,hc,hq⟩
  · intro e
    rintro ⟨r,hm,hc,hq⟩
    exact e ⟨r,(h r).1 hm,hc,hq⟩

theorem relevant_blocks_default (rs : List Row) (c : Nat) (r : Row)
    (hm : r ∈ rs) (hc : r.context = c) (hq : r.qual ≠ .default) :
    ¬ eligible rs c := fun e => e ⟨r,hm,hc,hq⟩

theorem hard_witness_blocks_default (rs : List Row) (c : Nat) (s : State)
    (h : witness rs c s) : ¬ eligible rs c := by
  obtain ⟨r,hm,hc,hq,_⟩ := h
  apply relevant_blocks_default rs c r hm hc
  rw [hq]
  decide

theorem hard_straddle_blocks_default (rs : List Row) (c : Nat)
    (h : witness rs c .straddle) : ¬ eligible rs c :=
  hard_witness_blocks_default rs c .straddle h

theorem hard_blocked_blocks_default (rs : List Row) (c : Nat)
    (h : witness rs c .blocked) : ¬ eligible rs c :=
  hard_witness_blocks_default rs c .blocked h

theorem missing_has_no_hard_sign (rs : List Row) (c : Nat) (h : eligible rs c) :
    ¬ witness rs c .pos ∧ ¬ witness rs c .neg :=
  ⟨fun p => hard_witness_blocks_default rs c .pos p h,
   fun n => hard_witness_blocks_default rs c .neg n h⟩

theorem straddle_is_not_missing :
    ¬ witness [⟨0,.hard,.straddle,1,1⟩] 0 .pos ∧
    ¬ witness [⟨0,.hard,.straddle,1,1⟩] 0 .neg ∧
    ¬ eligible [⟨0,.hard,.straddle,1,1⟩] 0 := by
  simp [witness,eligible,relevant]

-- Concrete premises are already interpreted: no parser or tolerance assumed.
def hard250 : Row := ⟨0,.hard,.neg,1,250⟩
def assumed310 : Row := ⟨0,.assumed,.pos,2,310⟩
def hard400 : Row := ⟨0,.hard,.pos,3,400⟩

theorem assumed_does_not_conflict :
    witness [hard250,assumed310] 0 .neg ∧
      ¬ witness [hard250,assumed310] 0 .pos := by
  simp [witness,hard250,assumed310]

theorem hard_addition_conflicts :
    witness [hard250,assumed310,hard400] 0 .neg ∧
      witness [hard250,assumed310,hard400] 0 .pos := by
  simp [witness,hard250,assumed310,hard400]

-- A wrong projection strips qualifiers, admitting a positive assumption.
def promoted (rs : List Row) (c : Nat) (s : State) : Prop :=
  ∃ r, r ∈ rs ∧ r.context = c ∧ r.state = s

theorem promotion_wrong :
    promoted [hard250,assumed310] 0 .pos ∧
      ¬ witness [hard250,assumed310] 0 .pos := by
  simp [promoted,witness,hard250,assumed310]

#print axioms signs_qualified
#print axioms membership_preserves
#print axioms default_membership_preserves
#print axioms relevant_blocks_default
#print axioms hard_straddle_blocks_default
#print axioms hard_blocked_blocks_default
#print axioms missing_has_no_hard_sign
#print axioms straddle_is_not_missing
#print axioms assumed_does_not_conflict
#print axioms hard_addition_conflicts
#print axioms promotion_wrong
end Provenance
