#!/usr/bin/env python3
"""Shercliff duct flow (insulating walls), small mesh: centreline velocity against the
analytic solution.

Placeholder mesh, centreline_x and max_error: set them from a first run (see README)."""

import math
import sys

from regression import standalone_main

CASE = dict(
    input="shercliff.in",
    np=32,
    params={"nx": "16", "ny": "8", "nz": "8", "t_final": "100", "centreline_x": "4.0"},
    size="small",
    check="analytic",
    dB=0.0,
    max_error=0.01,
)

if __name__ == "__main__":
    sys.exit(standalone_main(__file__, CASE))
