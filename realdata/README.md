# Real-data check: Melbourne Pedestrian Counting System (hourly counts)

Source: City of Melbourne open data (Pedestrian Counting System). The 4-sensor 2015-2016 hourly sample used here is the
`pedestrian` dataset distributed with the R package `tsibble`. Check the licence/terms of the City of Melbourne dataset before redistributing the data.

    curl -L -o ped.rda https://raw.githubusercontent.com/tidyverts/tsibble/master/data/pedestrian.rda
    pip install pyreadr holidays
    python prep.py                # hourly series + calendar + Victorian public-holiday features -> hourly.npz
    python real_data.py           # sample builder (chronological split) + seasonal baselines
    python real_run.py 255        # neural models, resumable (run repeatedly); needs ../models.py
    python real_tab.py            # seasonal / tree / ridge baselines
    python real_tf.py             # Transformer, 12 epochs
    python real_analysis.py       # table, paired day-block bootstrap, attention weights by lag
    python real_fair.py           # fairness, congestion, conformal on the real counts (best model: HistGB)

Task: from the previous 24 hours (count, calendar, holiday, sensor one-hot) predict the mean count of the next 3 hours,
scaled by the 99th percentile of the training period. Split: train to 2016-06-29, validation 2016-07-01..09-29, test 2016-10-01 onward.
