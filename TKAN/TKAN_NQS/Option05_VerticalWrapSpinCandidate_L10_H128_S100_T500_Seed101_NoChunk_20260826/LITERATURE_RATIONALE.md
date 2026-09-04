# Rationale: periodic-wrap spin in candidate content

The causal first-row spin improves periodic-boundary energy when routed through
KAN branches. Ordinary upper-spin maps into main gates were harmful, but that test
acted at 90 sites. This arm asks the narrower question at only the ten final-row
closure sites: add a zero-initialized `2 -> H` wrap-spin map to candidate content.
It preserves the vertical-wrap-spin winner and totals 60,726 parameters. The 2D
RNN literature motivates the causal periodic neighbor, not this gate placement.
