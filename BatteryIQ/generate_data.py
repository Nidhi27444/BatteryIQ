"""Generate reproducible synthetic cell-cycle measurements, not real BESS telemetry."""
from pathlib import Path
import numpy as np
import pandas as pd

def generate():
    rng = np.random.default_rng(42)
    rows = []
    for i in range(12):
        nominal = 100.0
        rate = rng.uniform(.018,.042)
        for cycle in range(1,601):
            hot = rng.random() < .025
            temp = 25 + rng.normal(0,2) + (15 if hot else 0)
            capacity = nominal - rate*cycle - .000018*cycle**2 + rng.normal(0,.35)
            rows.append(dict(cell_id=f'C{i+1:02}',cycle=cycle,nominal_ah=nominal,capacity_ah=capacity,voltage_v=3.65+rng.normal(0,.07),current_a=40+rng.normal(0,4),temperature_c=temp,resistance_mohm=1.2+.0015*cycle+rng.normal(0,.05)))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    path=Path(__file__).parent/'data'/'battery_cycles.csv'
    path.parent.mkdir(exist_ok=True)
    generate().to_csv(path,index=False)
    print(path)
