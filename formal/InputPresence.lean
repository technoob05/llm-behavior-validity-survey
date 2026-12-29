import Init
/- Model of the presence-only roster gate in analysis/test_public_core.py.
   Indexes stand for expected names. Does not prove filesystem contents or results. -/
namespace InputPresence
inductive Slot where
  | missing | empty | directory | nonempty
  deriving DecidableEq, Repr
def usable : Slot → Bool
  | .nonempty => true
  | _ => false
theorem usable_iff (s : Slot) : usable s = true ↔ s = .nonempty := by
  cases s <;> decide
def gate (slots : Nat → Slot) : List Nat → Bool
  | [] => true
  | i :: rest => usable (slots i) && gate slots rest
theorem gate_iff (slots : Nat → Slot) (roster : List Nat) :
    gate slots roster = true ↔ ∀ i ∈ roster, slots i = .nonempty := by
  induction roster with
  | nil => simp [gate]
  | cons i tail ih => simp [gate, usable_iff, ih, List.mem_cons]
theorem single_fault_rejected (slots : Nat → Slot) (roster : List Nat)
    (i : Nat) (member : i ∈ roster) (bad : slots i ≠ .nonempty) :
    gate slots roster = false := by
  cases outcome : gate slots roster with
  | false => rfl
  | true => exact False.elim (bad ((gate_iff slots roster).mp outcome i member))
theorem unaffected_by_extra_slots (a b : Nat → Slot) (roster : List Nat)
    (same : ∀ i ∈ roster, a i = b i) : gate a roster = gate b roster := by
  induction roster with
  | nil => rfl
  | cons i tail ih =>
    have hi := same i (List.mem_cons_self)
    have ht : ∀ j ∈ tail, a j = b j := fun j hj => same j (List.mem_cons_of_mem i hj)
    simp [gate, hi, ih ht]
def roster : List Nat := List.range (24 + 84 + 1)
theorem roster_count : roster.length = 109 := by decide
#print axioms gate_iff
#print axioms single_fault_rejected
#print axioms unaffected_by_extra_slots
end InputPresence
