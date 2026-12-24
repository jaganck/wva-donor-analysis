"""Predicting repeat donors for World Vision Australia.

The package is split into one module per pipeline stage:

* :mod:`wva_donors.clean` reads and cleans the six raw tables
* :mod:`wva_donors.features` builds the donor level modelling frame
* :mod:`wva_donors.eda` draws the descriptive charts
* :mod:`wva_donors.model` trains the logistic and XGBoost models
* :mod:`wva_donors.survival` runs the Kaplan-Meier analysis
* :mod:`wva_donors.pipeline` runs them all in order

:mod:`wva_donors.synthetic` makes a small made up dataset with the same
layout and quirks as the real extracts, for tests and demos.
"""

__version__ = "1.0.0"
