#!/usr/bin/env python3
"""Hunt duct flow, large mesh (run with --size large): centreline velocity against the
analytic solution.

Placeholder mesh, centreline_x and max_error: set them from a first run (see README)."""

import math
import sys

from regression import standalone_main

CASE = dict(
    input="shercliff.in",
    np=32,
    params={"nx": "16", "ny": "20", "nz": "20",
            "clusterY": "2.5", "clusterZ": "2.5",
            "Re": "10", "kappa": "10",          # Ha = sqrt(kappa * Re) = 10
            "t_final": "100", "centreline_x": "4.0"},
    size="large",
    check="analytic",
    dB=0.0,
    max_error=0.01,
    time="1:00:00",
)

if __name__ == "__main__":
    sys.exit(standalone_main(__file__, CASE))
