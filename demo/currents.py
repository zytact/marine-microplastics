from pathlib import Path

import numpy as np
import pandas as pd

from core import DRIFTER_DATA, lagrangian_accumulation_field


def export():
    currents = pd.read_csv(DRIFTER_DATA)
    y = np.round(currents.lat.to_numpy() + 89.5).astype(int)
    x = np.round(currents.lon.to_numpy() + 179.5).astype(int) % 360
    ocean_y, ocean_x, density, _ = lagrangian_accumulation_field()
    field = np.zeros((180, 360, 4), dtype="<f4")
    field[y, x, 0] = currents.u
    field[y, x, 1] = currents.v
    field[y, x, 2] = density[y, x]
    field[ocean_y, ocean_x, 3] = 1
    field.tofile(Path("demo/public/currents.bin"))


if __name__ == "__main__":
    export()
