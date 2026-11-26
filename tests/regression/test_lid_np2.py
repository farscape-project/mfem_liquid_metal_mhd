#!/usr/bin/env python3
"""Lid-driven cavity, 4x4x4, 3 steps, 2 ranks: simulation.log against gold."""

import sys

from regression import SMALL_LID, TIGHT, standalone_main

CASE = dict(
    input="lid_driven_cavity.in",
    np=2,
    params=SMALL_LID,
    size="small",
    check="gold",
    compare=TIGHT,
)

if __name__ == "__main__":
    sys.exit(standalone_main(__file__, CASE))
