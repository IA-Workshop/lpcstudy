"""Describe a moment by the recent past of one measured signal.

* ``delay_vectors``: make delay vectors from one measured signal, and choose
  their spacing.
* ``context``: hold the measured record of one system, its units and its true
  states.

A *delay vector* stacks the present value and a few past values. By the
theorem of Takens, it can act as the hidden state of the system.
"""
