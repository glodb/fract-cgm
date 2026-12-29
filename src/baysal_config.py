"""NOTICE: not a faithful copy of the method of Baysal et al. (2014). Two settings are PLACEHOLDERS: the maximum length of a compression episode
T_PISA_MAX_MIN = 120 min and the gap length that ends one T_DROPOUT_MAX_MIN = 30 min (their rules d and e name these limits, but the paper gives no
values). The ramp and prior SD used to reset the Kalman state after a dropout are also our own choices (src/baysal_config.py). Results of this
code must not be described as results of their method. Its result files are not part of this release.

Baysal et al., J Diabetes Sci Technol 2014;8(6):1091-1096. Parameters from Table 3 (checked against the PDF
in related_papers/R06c_Baysal_PISA_2014.pdf) and the ranges of Table 1.
Units: rates in mg/dL per MINUTE, so the same rules run on 5- and 15-min series.
TPR/FPR below are the PUBLISHED values on the authors' own data (1125 nights, Enlite, 5-min, expert-marked PISA);
they are a reference, not something our data can reproduce."""
TABLE3 = {
    "aggressive": dict(g_in=-1.90, g_out=-2.80, g_ratio=1.20, band=0.10, published_tpr=88.34, published_fpr=6.96),
    "trial":      dict(g_in=-2.00, g_out=-3.10, g_ratio=1.50, band=0.30, published_tpr=82.25, published_fpr=5.00),
    "nominal":    dict(g_in=-2.50, g_out=-2.80, g_ratio=1.30, band=0.30, published_tpr=81.05, published_fpr=3.36),
    "cautious":   dict(g_in=-3.10, g_out=-2.80, g_ratio=1.30, band=0.30, published_tpr=63.64, published_fpr=1.70),
}
# Table 1 ranges (for the optional retune on the TRAINING split only)
GRID = dict(g_in=[-1.9, -2.2, -2.5, -2.8, -3.1], g_out=[-2.8, -2.9, -3.0, -3.1], g_ratio=[1.2, 1.3, 1.5, 1.7],
            band=[0.1, 0.2, 0.3])
# NOT given in the paper's text (rules d and e name them but no value appears). PLACEHOLDER - flagged in every result.
T_PISA_MAX_MIN = 120.0
T_DROPOUT_MAX_MIN = 30.0
# Cameron et al. 2012 (R14): "After 20 min of signal dropout, the predictions are gradually reset to a constant 140 mg/dl."
RESET_AFTER_MIN = 20.0
RESET_MGDL = 140.0
RESET_RAMP_MIN = 20.0      # "gradually": linear over the next 20 min - OUR CHOICE (not stated)
RESET_SD = 50.0            # prior SD (mg/dL) of the reset state - OUR CHOICE
