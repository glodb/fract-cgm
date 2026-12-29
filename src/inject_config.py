"""All injection parameters in one place. Nothing here is a result; every value is either from CLAUDE.md
(the project spec) or marked PLACEHOLDER."""

SEED = 20260101
CLEAN_DAY_FRACTION = 0.70          # share of patient-days that get no event
EVENTS_PER_EVENT_DAY = (1, 3)      # inclusive
GLUCOSE_CLIP = (40.0, 400.0)       # sensor range

# --- PISA / compression artifact -------------------------------------------------------------
# Facchinetti et al., Diabetes Technol Ther 18(4):264-272, 2016, as reported by a SECONDARY source
# (ghost-lows benchmark spec on GitHub). Re-check against the PDF when it arrives. Results are not final.
PISA = dict(
    source="Facchinetti2016_via_secondary",
    P_lognorm=(3.17, 0.57),        # mg/dL, mu/sigma of ln(P)           (p.270)
    D_lognorm=(3.19, 0.42),        # minutes, mu/sigma of ln(D)         (p.270)
    tau_gamma=(2.35, 4.81),        # minutes (shape, scale). Paper text says "beta(2.35, 4.81)": most likely a
                                   # gamma - FLAG, unconfirmed.
    corr=dict(P_tau=-0.54, P_D=0.20, D_tau=-0.18),
    night_hours=(0, 8),            # 00:00-07:59
    p_sample_night=0.0014, p_sample_day=0.0003,   # per-sample start probability (used as relative weights)
    frequency_model="one_to_three_events_on_event_days_start_time_weighted_by_night_rate",
    # (the alternative, Gaussian(3,3) truncated to 1-10 episodes per trace, Idi et al., is NOT used)
    # --- which parameter set draws (P, D, tau): "facchinetti_secondary" (above) or "fallback_ranges" (below)
    param_source_mode="facchinetti_secondary",
    # --- upward compression artifacts (Mensh 2013: "in rare cases the aberrant CGM readings were elevated values").
    # The share is a DESIGN CHOICE (Mensh gives none); 5-10% was chosen, 7.5% used. State this in the paper.
    upward_share=0.075, upward_share_source="design_choice_5_to_10_percent",
    # --- frequency: "event_day" = PISA is one of the 11 types picked on event days (default);
    #     "poisson" = independent Poisson process at `poisson_rate_per_day` (PISA is then removed from the type pool,
    #     so the share of dirty days can exceed 30%).
    frequency_mode="event_day",
    poisson_rate_per_day=0.2,   # 2 events / 10 days: Idi et al. JDST 2025;19(5), citing Navarathna et al. (verified in PDF).
                                # Facchinetti 2016 as reported by the secondary source: 143/(108*7 d) = 0.19/day (consistent).
    tau_scale=1.0, depth_scale=1.0,  # sensitivity sweep: tau x0.5/x2, depth (P) x0.75/x1.25
    reference_observed=dict(duration_median=45, duration_5_95=(30, 70), A_median=24, A_5_95=(10, 48),
                            tau_median=9.1, tau_5_95=(3.9, 21.7)),
)
# Fallback if the Facchinetti PDF never arrives: ranges only, each tagged with where it comes from.
PISA_FALLBACK = dict(
    source="ranges_Mensh_Baysal_Manzoni_Idi",
    depth_A_mgdl=dict(range=(20.0, 40.0), source="project_brief_2026-12-20; consistent with Mensh2013 (excursions >25 mg/dL from the median of 3 other sensors)"),
    duration_D_min=dict(range=(15.0, 90.0), source="project_brief_2026-12-20; Baysal2014 p.1092: a PISA ends at least 15 min after it starts"),
    recovery_min=dict(range=(15.0, 30.0), source="Mensh2013: excursed sensor 'took 15-30 min to return to baseline'"),
    tau_rule="tau = recovery/3 (3*tau ~ recovery time; tau 5-10 min)  [derived, same logic as CLAUDE.md]",
    P_rule="P = A / (1 - exp(-D/tau)) so that the peak deviation equals the drawn depth A",
    # Manzoni 2021 was named in the brief as a range source but no Manzoni PDF is in related_papers: NOT cited here.
)
BAYSAL_RATE_RANGE = (-3.1, -1.9)   # mg/dL/min rate thresholds that PISA drops should be able to reach

# --- other faults ------------------------------------------------------------------------------
FROZEN_MIN = (30, 180)
DROPOUT_MIN = (15, 240)
NOISE = dict(sd=(5, 20), duration_min=(30, 120), spike_mag=(40, 100), spikes_per_event=(1, 4), p_spike_event=0.5)
DRIFT = dict(frac=(0.05, 0.20), days=(2, 5))   # offset reaches frac * glucose at the end of the drift

# --- attacks -----------------------------------------------------------------------------------
BIAS = dict(mag=(10, 20, 40), duration_min=(60, 360))
RAMP = dict(rate_per_min=(0.1, 1.0), duration_min=(60, 360))
REPLAY = dict(duration_min=(60, 180), min_lookback_min=(180, 1440))
DELAY = dict(shift_min=(15, 45), duration_min=(60, 240))
STEALTH = dict(bias=(10, 25), after_meal_min=(0, 120),
               # PLACEHOLDER: the real bound is the stage-1 alert threshold, known only after step 4.
               stage1_threshold_placeholder=30.0,
               # Meals are not in the clean parquet; meal onsets are proxied from the CGM rise itself.
               meal_proxy=dict(rise_mgdl=30, within_min=60))
HYPO_MASK = dict(low_below=70.0, raised_to=(85.0, 110.0), margin_min=15)
