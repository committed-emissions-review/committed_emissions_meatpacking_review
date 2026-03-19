"""
emissions_factors.py

U.S. cattle lifestime emissions factors by cattle type
and percent of total cattle slaughter by cattle type.

See Supplementary Information (Section 5) for details on how factors were calculated
and data/processed/cattle_emissions.xlsx

Method
------
- Define the composition of the U.S. slaughter herd
- Assign lifetime emissions to each cattle type
- Convert lifetime emissions -> emissions p/ kg of edible beef
- Calculate the average emissions per kg of edible beef

"""

from typing import Tuple
import pandas as pd

# =====================================================
# 1. Composition of the U.S. slaughter herd
# =====================================================

# Share of total cattle slaughter by animal type
BEEF_TYPE_SHARES = {
    "steer_stocker":   0.163,
    "steer_cf":        0.109,
    "steer_dairy":     0.257,
    "heifer_stocker":  0.163,
    "heifer_cf":       0.109,
    "dairy_cow":       0.094,
    "beef_cow":        0.088,
    "bull":            0.017,
}


# =====================================================
# 2. Lifetime emissions by cattle type (tCO2e / head)
# =====================================================

# Unmitigated production system
BEEF_TYPE_EF_UNMITIGATED = {
    "steer_stocker":   1.452,
    "steer_cf":        1.284,
    "steer_dairy":     1.933,
    "heifer_stocker":  1.405,
    "heifer_cf":       1.102,
    "dairy_cow":      26.098,
    "beef_cow":       14.821,
    "bull":            9.133,
}

# Mitigated production system
BEEF_TYPE_EF_MITIGATED = {
    "steer_stocker":   1.353,
    "steer_cf":        1.143,
    "steer_dairy":     1.730,
    "heifer_stocker":  1.297,
    "heifer_cf":       0.955,
    "dairy_cow":      18.927,
    "beef_cow":       14.821,
    "bull":            9.133,
}


# =====================================================
# 3. Edible beef yield by cattle type (kg / head)
# =====================================================

EDIBLE_KG_PER_HEAD = {
    "steer_stocker":   280.0,
    "steer_cf":        280.0,
    "steer_dairy":     260.0,
    "heifer_stocker":  260.0,
    "heifer_cf":       260.0,
    "dairy_cow":       195.0,
    "beef_cow":        195.0,
    "bull":            301.0,
}
