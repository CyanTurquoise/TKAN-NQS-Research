# Rank-1 main vertical-hidden correction

Moss and multidimensional RNNs use direction-specific hidden transformations. The
best TKAN still sends `h_chain+h_upper` through one main recurrent matrix. This
arm adds a zero-delta rank-1 vertical correction to all three main logits. It
preserves the complete 0.12x winner initially, adds 512 parameters (60,987 total),
and leaves branch, periodic, phase, and training paths unchanged.
