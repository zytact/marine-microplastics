from pathlib import Path

import numpy as np
import pandas as pd

from core import DRIFTER_DATA, lagrangian_accumulation_field


def export():
    currents = pd.read_csv(DRIFTER_DATA)
    y = np.round(currents.lat.to_numpy() + 89.5).astype(int)
    x = np.round(currents.lon.to_numpy() + 179.5).astype(int) % 360
    field = np.zeros((180, 360, 3), dtype="<f4")
    field[y, x, 0] = currents.u
    field[y, x, 1] = currents.v
    field[y, x, 2] = lagrangian_accumulation_field()[2][y, x]
    field.tofile(Path("demo/public/currents.bin"))


if __name__ == "__main__":
    export()
