"""Hold the floor that keeps a division and a logarithm finite."""

TINY: float = 1e-300
"""Smallest value of a denominator, or of the argument of a logarithm.

It is near the smallest normal float64 number (about 2.2e-308). Thus it
changes only a value that is zero or underflows. It is not a setting: a larger
floor would change regular results.
"""
