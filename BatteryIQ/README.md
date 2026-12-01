# BatteryIQ — Battery Health & Predictive Analytics

Portfolio prototype for industrial battery analytics. It demonstrates capacity-based state of health (SoH), data validation, exploratory multivariate anomaly detection, held-out-cell regression evaluation, and illustrative remaining-cycle estimates.

## Windows PowerShell setup
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open the local URL printed by Streamlit. On macOS/Linux use `python3 -m venv .venv` and `.venv/bin/python` instead. To generate the sample CSV again run `python generate_data.py`. To run tests use `python -m unittest discover -s tests -v` from the project directory (using the virtual environment Python).

## Data contract
CSV columns: cell_id, cycle, nominal_ah, capacity_ah, voltage_v, current_a, temperature_c, resistance_mohm. One row per cell and cycle. Included data are entirely synthetic: 12 illustrative cells, 600 cycles each, generated deterministically. They are not operational BESS measurements. For real data, check units, sensor calibration, data permissions and capacity measurement protocol before analysis.

## Methods and limitations
- SoH = measured capacity / nominal capacity × 100. This is not state of charge.
- Isolation Forest uses early-cycle measurements as a reference and flags deviations. Drift can be mistaken for anomalies; no fault labels are provided.
- Random forest estimates contemporaneous capacity-based SoH with a held-out cell split, comparing MAE/RMSE to a training-mean baseline. Synthetic results do not demonstrate real-world accuracy.
- Remaining cycles are a heuristic linear extrapolation of up to 100 recent SoH observations to an adjustable threshold (default 80%). This is not validated RUL prediction and has no confidence intervals.
- This project does not estimate operational SoC, simulate BESS controls, or certify safety. For real BESS use, add pack topology, operating regimes, field validation, temporal backtesting and uncertainty quantification.

## Next steps
Validate with real public battery cycling data, e.g. NASA PCoE battery aging datasets or CALCE battery data, using a dataset-specific importer; add time-based forecast evaluation and compare simple physics-informed baselines. Document any AI-assisted development and manually verify outputs.
