# Eco-Predict

Code and raw results for the paper *Eco-Predict: A Fairness-Aware Advisory Framework for Informal Street Vendors,
Benchmarked on Simulated and Real Footfall Data* (authors and venue to be added after review).

Everything in the paper's tables and figures can be regenerated from this repository. Results are stored per run in `res/`
(simulation) and `realdata/res/` (Melbourne pedestrian counts), including test-set predictions.

## Setup
Python 3.12 (tested), CPU only, no GPU needed.

    python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

Tested with numpy 2.5, scipy 1.18, scikit-learn 1.9, pandas 3.0, matplotlib 3.11, jax/jaxlib 0.12, optax 0.2, pyreadr 0.5, holidays 0.110.
Small numerical differences are expected across library versions and platforms.

## Simulation (paper Sections III-B, V-A to V-F)
All simulator constants are in `gen.py` (they match Table I and Eqs. 9-12).

    python gen.py                    # sanity check of the generator
    python runner.py tabular 250     # tree / linear baselines (resumable: rerun until "remaining 0")
    python runner.py main 262        # LSTM variants, GRU, TCN: 5 datasets x 2 seeds
    python runner.py transformer 265
    python runner.py robust 170      # constant-sensitivity runs and negative control
    python analyze.py                # Table II, paired tests, peak-position analysis, robustness, permutation importance
    python fairness.py               # Table IV, fairness-utility frontier, peak-aligned attention (attn_aligned.json)
    python analysis_v7.py            # Table V (congestion) and the conformal reliability audit; writes v7_results.json

## Real data: Melbourne Pedestrian Counting System (paper Sections IV-C, V-C to V-F)
Source: City of Melbourne open data. The 4-sensor 2015-2016 hourly sample is the `pedestrian` dataset of the R package `tsibble`.
It is not stored here: it is downloaded by the commands below. Check the City of Melbourne terms of use before redistributing the data.

    cd realdata
    curl -L -o ped.rda https://raw.githubusercontent.com/tidyverts/tsibble/master/data/pedestrian.rda
    python prep.py                   # hourly series, calendar and Victorian public-holiday features
    python real_data.py              # builds the samples and the chronological split; prints seasonal-baseline scores
    python real_run.py 255           # neural models, resumable
    python real_tab.py               # seasonal, tree and ridge baselines
    python real_tf.py                # Transformer, 12 epochs
    python real_analysis.py          # Table III, paired day-block bootstrap, attention weights by position
    python real_fair.py              # real-data fairness, congestion and conformal results
    cd .. && python make_fig_attention.py   # Fig. 1

The task: from the previous 24 hours (scaled log count, calendar, holiday and sensor features) predict the mean count of the next 3 hours,
scaled by the 99th training percentile. Split: train to 2016-06-29, validation 2016-07-01 to 09-29, test from 2016-10-01.

## Other files
`peak_select.py`, `congest.py` and `fig1.py`/`figs.py` are exploratory or figure helpers; the paper's results come from the scripts above.
`SUPPLEMENT_robustness.md` holds the robustness table that is not in the paper body.

## Approximate run time (one CPU core)
Simulation about 30 minutes in total (the Transformer is the slowest); real data about 15 minutes.

## Notes
Parts of this code were written with AI assistance (Claude, Anthropic); see the paper's Acknowledgment.
Licence: MIT (see `LICENSE`). To cite: see the paper (reference to be added).
