# Literature rationale: upper spin in candidate content only

The direction-specific upper-spin KAN-branch arm reached -0.63780022, while a
separate upper-spin map into all three ordinary main logits regressed. Earlier
KAN-to-candidate coupling was strongly beneficial, so the supported open question
is narrower: should the causal upper spin propose main cell content without also
changing input/forget gating?

This arm adds one zero-initialized `2 -> H` map only to the ordinary candidate
logit. It keeps the successful branch maps, input/forget gates, signed KAN write,
and all heads unchanged. The initial wavefunction is exact. It adds 256 parameters
for 60,686 total, 342 above Moss.

The 2D RNN-NQS literature motivates explicit upper-spin context, but not this
gate-specific equation. This is a result-driven TKAN-NQS ablation.
