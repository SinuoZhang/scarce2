from typing import Tuple
from scarce2.sensor import Sensor
from scarce2.silicon import get_mobility

from scipy.interpolate import RegularGridInterpolator

import fipy, copy
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from itertools import zip_longest
from numba import njit

# Note for mip deposition
# idea and steps:
#   1. the current_signal function can still be used, just need to add another variable selecting the charge mode
#   2. setup the criteria for the mip charge mode. The charge count will be used for charge/um in that case
#   3. the charge count in that case should be divided into charge packs (should think about how many per pack, and possibility for parallel calculation)

#   5. The "current_pos" will be a huge list of the charge packs, given by the fuction 4. The current will still be a list with the length determined by the timestep
#   6. loop over all current_pos of packs. Think about the possibility of calculating a number of packs at the same time. Update the current_pos in the loop, add up all curr from each pack

global X0, Y0, dx, dy, Nx, Ny


def line_charge(
    initial_pos: Tuple[float, float],
    bondaries: Tuple[float, float, float, float],
    charge_count: int = 80,
    # charge_pack: int = 10,
):

    [x, theta] = initial_pos
    [xmin, ymin, xmax, ymax] = bondaries
    theta_rad = np.deg2rad(theta)

    thk = ymax - ymin
    if theta > 0:
        dist = x - xmin
    elif theta < 0:
        dist = xmax - x
    else:
        dist = 0
        line_length = thk
        xdist = 0
        ydist = thk

    if dist > np.abs(thk * np.tan(theta_rad)):
        line_length = np.abs(thk / np.cos(theta_rad))
        xdist = thk * np.tan(theta_rad)
        ydist = thk
    elif dist < np.abs(thk * np.tan(theta_rad)):
        line_length = np.abs(dist / np.sin(theta_rad))
        ydist = np.abs(dist / np.tan(theta_rad))
        xdist = ydist * np.tan(theta_rad)

    packs = int(np.floor(line_length))

    # below is only neccesary when the per um pack needs to be further divided to smaller packs for transports
    # rem_charge = np.mod(charge_count, charge_pack)
    # pack_count = np.full(int(np.floor(line_length)), charge_count).tolist()
    # packs = int(np.floor(charge_count / charge_pack))
    # if rem_charge != 0:
    #     packs = int(packs + 1)
    #     pack_count.append(rem_charge)

    t = np.linspace(0.001, 0.999, int(np.floor(line_length)))
    x_line = x - xdist * t
    y_line = ymax - ydist * t
    pack_pos = np.transpose([x_line, y_line])
    return pack_pos, packs


def current_signal(
    sensor: Sensor,
    charge_mode: str = "x-y",
    initial_pos: Tuple[float, float] = (
        0,
        0,
    ),  # for point charge: [um, um], for mip-like: [um, deg]
    timestep: float = 0.1,  # timestep=1 represents 1ns, therefore a 0.01 step represents a step of 10 ps
    charge_count: int = 1,
) -> dict:

    elementary_charge = 1.602e-19  # first make natural unit for better calculation #1.602e-19 # C elementary charge
    sign = {"electron": -1, "hole": 1}  # the sign of the charge
    # give an empty list to initialise
    total_current = {"electron": [], "hole": []}
    packs = None

    # grap fields in uniform mesh grid
    e_field_x = sensor.griddata["electric"]["field_x"]
    e_field_y = sensor.griddata["electric"]["field_y"]
    w_field_x = sensor.griddata["weighting"]["field_x"]
    w_field_y = sensor.griddata["weighting"]["field_y"]
    # interpolate fields
    pot = sensor.w_potential
    X = np.linspace(
        min(pot.mesh.x), max(pot.mesh.x), 500
    )  # this 500 should be a variable set as self.grid or sth similar in the sensor class
    Y = np.linspace(min(pot.mesh.y), max(pot.mesh.y), 500)

    if charge_mode == "x-y":
        current_pos = [
            {
                "electron": initial_pos,
                "hole": initial_pos,
            }
        ]
        packs = 1
    else:
        pack_pos, packs = line_charge(
            initial_pos=initial_pos,
            bondaries=[min(X), min(Y), max(X), max(Y)],
            charge_count=charge_count,
        )
        current_pos = [{"electron": p, "hole": p} for p in pack_pos]
    pos_copy = copy.deepcopy(current_pos)

    X0 = X[0]
    Y0 = Y[0]
    dx = X[1] - X[0]
    dy = Y[1] - Y[0]
    Nx, Ny = e_field_x.shape[1], e_field_x.shape[0]

    # InterpEx = RegularGridInterpolator(
    #     (Y, X), e_field_x, bounds_error=False, fill_value=np.nan
    # )
    # InterpEy = RegularGridInterpolator(
    #     (Y, X), e_field_y, bounds_error=False, fill_value=np.nan
    # )
    # InterpExW = RegularGridInterpolator(
    #     (Y, X), w_field_x, bounds_error=False, fill_value=np.nan
    # )
    # InterpEyW = RegularGridInterpolator(
    #     (Y, X), w_field_y, bounds_error=False, fill_value=np.nan
    # )
    
    # def _current_field(curr_loc: Tuple[float], interp_eE, interp_wE) -> float:
#     x, y = curr_loc
#     [interp_eEx, interp_eEy] = interp_eE
#     [interp_wEx, interp_wEy] = interp_wE
#     eEx = -interp_eEx([[y, x]])[0]
#     eEy = -interp_eEy([[y, x]])[0]
#     wEx = -interp_wEx([[y, x]])[0]
#     wEy = -interp_wEy([[y, x]])[0]
#     return eEx, eEy, wEx, wEy

    def _current_field(curr_loc: Tuple[float], field_e, field_w) -> float:

        x = float(curr_loc[0]); y = float(curr_loc[1])
        e_field_x, e_field_y = field_e
        w_field_x, w_field_y = field_w

        x_min, x_max = X0, X0 + (Nx - 1)*dx
        y_min, y_max = Y0, Y0 + (Ny - 1)*dy
        if x < x_min: x = x_min
        if x > x_max: x = x_max
        if y < y_min: y = y_min
        if y > y_max: y = y_max

        ix = int(np.floor((x - X0)/dx))
        iy = int(np.floor((y - Y0)/dy))
        if ix < 0: ix = 0
        elif ix > Nx - 2: ix = Nx - 2
        if iy < 0: iy = 0
        elif iy > Ny - 2: iy = Ny - 2

        tx = (x - (X0 + ix*dx))/dx
        ty = (y - (Y0 + iy*dy))/dy
        if tx < 0.0: tx = 0.0
        elif tx > 1.0: tx = 1.0
        if ty < 0.0: ty = 0.0
        elif ty > 1.0: ty = 1.0

        def bilinear(F):
            return ( F[iy, ix]     * (1-tx)*(1-ty)
                + F[iy, ix+1]   * tx    *(1-ty)
                + F[iy+1, ix]   * (1-tx)*ty
                + F[iy+1, ix+1] * tx    *ty )

        eExVal = -float(bilinear(e_field_x))
        eEyVal = -float(bilinear(e_field_y))
        wExVal = -float(bilinear(w_field_x))
        wEyVal = -float(bilinear(w_field_y))
        return eExVal, eEyVal, wExVal, wEyVal

    # calculate the current of one package of e-h pairs with the number defined by "charge_pack".
    #   The charge_pack here is merely the charge pack considered for propagation, not always the total charge count or charge/um
    def calculate_current(charge_pack_id, charge_type, charge_pack, current):
        # eExVal, eEyVal, wExVal, wEyVal = _current_field(
        #     current_pos[charge_pack_id][charge_type],
        #     [InterpEx, InterpEy],
        #     [InterpExW, InterpEyW],
        # )
        x_curr, y_curr = current_pos[charge_pack_id][charge_type]
        eExVal, eEyVal, wExVal, wEyVal = _current_field(
            [x_curr, y_curr],
            [e_field_x, e_field_y],
            [w_field_x, w_field_y],
        )

        abs_e_field = np.sqrt(eExVal**2 + eEyVal**2)
        mobility = {
            "electron": get_mobility(abs_e_field, 300, True),
            "hole": get_mobility(abs_e_field, 300, False),
        }

        x_half, y_half = _next_position(
            [x_curr, y_curr],
            [eExVal, eEyVal],
            mobility[charge_type],
            sign[charge_type],
            timestep / 2,
        )

        eEx_half, eEy_half, _, _ = _current_field(
            [x_half, y_half],
            [e_field_x, e_field_y],
            [w_field_x, w_field_y],
        )

        x_next, y_next = _next_position(
            [x_curr, y_curr],
            [eEx_half, eEy_half],
            mobility[charge_type],
            sign[charge_type],
            timestep=timestep,
        )
        pos_copy[charge_pack_id][charge_type] = [x_next, y_next]

        if min(Y) < y_next < max(Y):
            curr = (
                1
                * charge_pack
                * elementary_charge
                * mobility[charge_type]
                * (eExVal * wExVal + eEyVal * wEyVal)
                * 1e9
            )  # the factor 1e9 is to adjust the unit from C/ns (from mobility) to C/s which is A; the 1 is the result of sign(from SR theorem)*sign(from drift velocity)
        else:
            x_next = current_pos[charge_pack_id][charge_type][0]
            y_next = current_pos[charge_pack_id][charge_type][1]
            curr = np.float64(0)
        current[charge_type].append(curr)
        current_pos[charge_pack_id][charge_type] = [x_next, y_next]

    for i in range(packs):
        current = {"electron": [], "hole": []}
        while (min(Y) < pos_copy[i]["electron"][1] < max(Y)) or (
            min(Y) < pos_copy[i]["hole"][1] < max(Y)
        ):
            calculate_current(i, "electron", charge_pack=charge_count, current=current)
            calculate_current(i, "hole", charge_pack=charge_count, current=current)
        e_curr_prev = np.array(total_current["electron"])
        h_curr_prev = np.array(total_current["hole"])
        e_curr_new = np.array(current["electron"])
        h_curr_new = np.array(current["hole"])
        total_current["electron"] = np.pad(
            e_curr_new, (0, max(0, len(e_curr_prev) - len(e_curr_new)))
        ) + np.pad(e_curr_prev, (0, max(0, len(e_curr_new) - len(e_curr_prev))))
        total_current["hole"] = np.pad(
            h_curr_new, (0, max(0, len(h_curr_prev) - len(h_curr_new)))
        ) + np.pad(h_curr_prev, (0, max(0, len(h_curr_new) - len(h_curr_prev))))
    return total_current


def collected_charge_vs_time(
    sensor: Sensor,
    initial_pos: Tuple[float, float] = (0, 0),
    timestep: float = 0.1,
    charge_count: int = 1,
) -> dict:
    """Propagate an electron hole pair through the sensor and calculate the charge signal induced by each type of charge carrier.

    Args:
        sensor (Sensor): A sensor object with electric and weighting field on a numpy meshgrid.
        initial_pos (Tuple[float, float], optional): Initial position of th electron hole pair in um. Defaults to (0, 0).
        timestep (float, optional): Time step for the propagation. Defaults to 0.1.

    Returns:
        dict: Dictionary with keys "electrons" and "holes" for the respective time series of induced charge
    """

    # Take inverse polarity of holes into account via mobility constant.
    # Only valid for silicon. Ignores (small) dependency on electircal field and temperature.
    mobility = {"electrons": 140, "holes": -50}  # µm / V / ns
    current_pos = {"electrons": initial_pos, "holes": initial_pos}
    charge = {"electrons": [], "holes": []}

    e_field_x = sensor.griddata["electric"]["field_x"]
    e_field_y = sensor.griddata["electric"]["field_y"]
    pot = (
        1000 * sensor.griddata["weighting"]["potential"]
    )  # scale to larger values for numeric stability of propagation

    for charge_type in ["electrons", "holes"]:
        current_wf = _calculate_field(
            initial_pos, pot, (sensor.n_pixel * sensor.pitch, sensor.thickness)
        )
        while True:
            e_field_at_pos = (
                _calculate_field(
                    current_pos[charge_type],
                    e_field_x,
                    (sensor.n_pixel * sensor.pitch, sensor.thickness),
                ),
                _calculate_field(
                    current_pos[charge_type],
                    e_field_y,
                    (sensor.n_pixel * sensor.pitch, sensor.thickness),
                ),
            )
            current_pos[charge_type] = _propagate_charge(
                current_pos[charge_type],
                e_field_at_pos,
                mobility[charge_type],
                timestep,
            )

            if charge_type == "electrons":
                stop_cond_pos = (
                    current_pos[charge_type][1] >= sensor.thickness - 0.0025
                )  # electron reached frontside of sensor
            elif charge_type == "holes":
                stop_cond_pos = (
                    current_pos[charge_type][1] <= 0.0025
                )  # hole reached backside of sensor

            stop_cond_pos |= (
                abs(current_pos[charge_type][0] - (sensor.n_pixel * sensor.pitch))
                <= 0.0025
            )  # charge reached side of sensor

            new_wf = _calculate_field(
                current_pos[charge_type],
                pot,
                (sensor.n_pixel * sensor.pitch, sensor.thickness),
            )
            charge_per_step = (
                charge_count * 0.001 * (new_wf - current_wf)
            )  # scale down to proper value after propagation

            if stop_cond_pos:
                break

            charge[charge_type].append(
                charge_per_step if charge_type == "electrons" else -1 * charge_per_step
            )
            current_wf = new_wf

    return charge


@njit
def _calculate_field(
    position: Tuple[float, float], field, sensor_dim: Tuple[float, float]
) -> float:
    bin_width_x = sensor_dim[0] / 500  # TODO: take binning from the sensor object
    bin_width_y = sensor_dim[1] / 500  # TODO: take binning from the sensor object
    field_at_pos = field[
        int(np.floor(position[1] / bin_width_y)),
        int(np.floor((position[0] + 0.5 * sensor_dim[0]) / bin_width_x)),
    ]

    return field_at_pos


@njit
def _propagate_charge(
    start_loc: Tuple[float, float], field, mobility, timestep: float = 0.1
) -> float:
    x_start, y_start = start_loc
    field_x, field_y = field
    x_final = x_start + mobility * field_x * timestep
    y_final = y_start + mobility * field_y * timestep
    return (x_final, y_final)


@njit
def _next_position(
    curr_loc: Tuple[float, float],
    e_field: Tuple[float, float],
    mobility: float,
    sign,
    timestep: float = 0.1,
) -> float:
    [x_curr, y_curr] = curr_loc
    [e_field_x, e_field_y] = e_field
    x_next = x_curr + sign * mobility * e_field_x * timestep
    y_next = y_curr + sign * mobility * e_field_y * timestep
    return [x_next, y_next]