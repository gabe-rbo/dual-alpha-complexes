import Synthetic.Proofs.Record
import Synthetic.Proofs.Chain
import Synthetic.Proofs.Scale

/-!
# Axiom audit of the verified alpha module

Every theorem below depends only on `propext`, `Classical.choice`, `Quot.sound` (Lean's standard
axioms) — no `sorry`, no `native_decide` (`Lean.ofReduceBool`), no new axioms.
-/

#print axioms Synthetic.checkAccept_sound
#print axioms Synthetic.checkReject_sound
#print axioms Synthetic.decideWith_sound
-- the machine-integer filters (Int64, proved exact)
#print axioms Synthetic.sum64_toInt
#print axioms Synthetic.nearF_eq
#print axioms Synthetic.ballF_eq
#print axioms Synthetic.slackGe0_iff
-- the fast decider
#print axioms Synthetic.checkAcceptW_sound
#print axioms Synthetic.normOK_sound
#print axioms Synthetic.dotE_wit
#print axioms Synthetic.checkRejectQ_eq
#print axioms Synthetic.checkRejectF_sound
#print axioms Synthetic.rej_math
#print axioms Synthetic.qp_lift
#print axioms Synthetic.decideFast_sound
#print axioms Synthetic.decideFastH_sound
#print axioms Synthetic.decideEdge_sound
#print axioms Synthetic.decideHi_sound
#print axioms Synthetic.clique_sound
#print axioms Synthetic.topDown_sound
#print axioms Synthetic.decideAccH_sound
#print axioms Synthetic.decideKnown_sound
-- the levels and the delta step
#print axioms Synthetic.build_rep
#print axioms Synthetic.build_exact
#print axioms Synthetic.build_sorted
#print axioms Synthetic.record_spec
#print axioms Synthetic.deltaStep_spec
#print axioms Synthetic.alphaMem_smul
#print axioms Synthetic.accept_of
#print axioms Synthetic.pseudo_ok_from
#print axioms Synthetic.up_def
-- the chain with the builds in parallel
#print axioms Synthetic.chainPar_eq
-- merge walks instead of hashing / all-N scans (session 2, 10 Dec 2026)
#print axioms Synthetic.mem_upCands
#print axioms Synthetic.upCands_sorted
#print axioms Synthetic.edge_near
#print axioms Synthetic.anbArr_getD
#print axioms Synthetic.filterB_eq
-- the Int64 filters cannot overflow (integration, 10 Dec 2026)
#print axioms Synthetic.bitBound_spec
