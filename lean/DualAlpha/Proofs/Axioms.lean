import DualAlpha.Proofs.Record
import DualAlpha.Proofs.Chain
import DualAlpha.Proofs.Scale

/-!
# Axiom audit of the verified alpha module

Every theorem below depends only on `propext`, `Classical.choice`, `Quot.sound` (Lean's standard
axioms) — no `sorry`, no `native_decide` (`Lean.ofReduceBool`), no new axioms.
-/

#print axioms DualAlpha.checkAccept_sound
#print axioms DualAlpha.checkReject_sound
#print axioms DualAlpha.decideWith_sound
-- the machine-integer filters (Int64, proved exact)
#print axioms DualAlpha.sum64_toInt
#print axioms DualAlpha.nearF_eq
#print axioms DualAlpha.ballF_eq
#print axioms DualAlpha.slackGe0_iff
-- the fast decider
#print axioms DualAlpha.checkAcceptW_sound
#print axioms DualAlpha.normOK_sound
#print axioms DualAlpha.dotE_wit
#print axioms DualAlpha.checkRejectQ_eq
#print axioms DualAlpha.checkRejectF_sound
#print axioms DualAlpha.rej_math
#print axioms DualAlpha.qp_lift
#print axioms DualAlpha.decideFast_sound
#print axioms DualAlpha.decideFastH_sound
#print axioms DualAlpha.decideEdge_sound
#print axioms DualAlpha.decideHi_sound
#print axioms DualAlpha.clique_sound
#print axioms DualAlpha.topDown_sound
#print axioms DualAlpha.decideAccH_sound
#print axioms DualAlpha.decideKnown_sound
-- the levels and the delta step
#print axioms DualAlpha.build_rep
#print axioms DualAlpha.build_exact
#print axioms DualAlpha.build_sorted
#print axioms DualAlpha.record_spec
#print axioms DualAlpha.deltaStep_spec
#print axioms DualAlpha.alphaMem_smul
#print axioms DualAlpha.accept_of
#print axioms DualAlpha.pseudo_ok_from
#print axioms DualAlpha.up_def
-- the chain with the builds in parallel
#print axioms DualAlpha.chainPar_eq
-- merge walks instead of hashing / all-N scans (session 2, 10 Dec 2026)
#print axioms DualAlpha.mem_upCands
#print axioms DualAlpha.upCands_sorted
#print axioms DualAlpha.edge_near
#print axioms DualAlpha.anbArr_getD
#print axioms DualAlpha.filterB_eq
-- the Int64 filters cannot overflow (integration, 10 Dec 2026)
#print axioms DualAlpha.bitBound_spec
