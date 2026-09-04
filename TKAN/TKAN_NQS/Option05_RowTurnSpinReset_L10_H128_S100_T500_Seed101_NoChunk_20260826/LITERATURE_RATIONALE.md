# Literature rationale: zero horizontal spin at row turns

In 2D recurrent NQS constructions, unavailable horizontal boundary inputs are
zero while the causal upper neighbor is supplied through its vertical slot. The
snake TKAN instead carries the previous row's endpoint as its next chain spin.
At every later-row start that site is also the upper neighbor, so the successful
upper-spin branch winner presents the same one-hot spin through both roles.

This parameter-neutral arm zeroes only the previous-spin input at those nine row
turns and retains the explicit upper-spin branch map. All weights and other state
paths are unchanged. It is a boundary-semantics approximation to a 2D RNN, not a
published TKAN equation.
