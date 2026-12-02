"""
How models are fit to the rats' choices:
    optimize.py      fit_from_starts (how every learner fits its parameters), bic, and fit_many (fit many learners at
                     once)
    hierarchical.py  fit_hierarchical (fit many sessions at once, hierarchically) and HierarchicalFit (its result)
    saving.py        save_hierarchical_fit and load_hierarchical_fit (save a hierarchical fit as plain CSV and JSON
                     files, and load it back)
"""

from .optimize import bic, fit_from_starts, fit_many
from .hierarchical import HierarchicalFit, fit_hierarchical
from .saving import load_hierarchical_fit, save_hierarchical_fit

__all__ = ["fit_from_starts", "bic", "fit_many", "fit_hierarchical", "HierarchicalFit", "save_hierarchical_fit",
           "load_hierarchical_fit"]
