from typing import Tuple
from scarce2.sensor import Sensor

from scipy.interpolate import RegularGridInterpolator

import fipy
import numpy as np
from numba import njit

def current_signal(
    sensor:Sensor, initial_pos: Tuple[float, float] = (0,0), timestep:float=0.1, charge_count: int=1
) -> dict:
    mobility = {"electron": 135, "hole": 45} # um^2/V/ns can be found easily in various literatures, cite later. This means that timestep=1 represents 1ns, therefore a 0.01 step represents a step of 10 ps
    elementary_charge = 1.602e-19 #first make natural unit for better calculation #1.602e-19 # C elementary charge
    current_pos = {"electron": initial_pos, "hole": initial_pos} # for point charge: [um, um], for mip-like: [um, deg]
    pos_copy = {"electron": initial_pos, "hole": initial_pos}
    sign = {"electron": -1, "hole": 1}    # the sign of the charge
    current = {"electron":[], "hole":[]}
     # give an empty list to initialise the function

    # grap fields in uniform mesh grid
    e_field_x = sensor.griddata["electric"]["field_x"]
    e_field_y = sensor.griddata["electric"]["field_y"]
    w_field_x = sensor.griddata["weighting"]["field_x"]
    w_field_y = sensor.griddata["weighting"]["field_y"]
    # interpolate fields
    pot = sensor.w_potential
    X = np.linspace(min(pot.mesh.x), max(pot.mesh.x), 500)  #this 500 should be a variable set as self.grid or sth similar in the sensor class
    Y = np.linspace(min(pot.mesh.y), max(pot.mesh.y), 500)
    InterpEx = RegularGridInterpolator((Y,X),e_field_x,bounds_error=False, fill_value=np.nan)
    InterpEy = RegularGridInterpolator((Y,X),e_field_y,bounds_error=False, fill_value=np.nan)
    InterpExW = RegularGridInterpolator((Y,X),w_field_x,bounds_error=False, fill_value=np.nan)
    InterpEyW = RegularGridInterpolator((Y,X),w_field_y,bounds_error=False, fill_value=np.nan)

    def calculate_current(charge_type):
        eExVal, eEyVal, wExVal, wEyVal = _current_field(current_pos[charge_type],[InterpEx,InterpEy], [InterpExW,InterpEyW])
        x_next,y_next = _next_position(current_pos[charge_type],[eExVal,eEyVal],mobility[charge_type],sign[charge_type],timestep=timestep)
        pos_copy[charge_type] = [x_next,y_next]
        
        if  (min(Y) < y_next < max(Y)):
            curr = 1*charge_count*elementary_charge*mobility[charge_type]*(eExVal*wExVal + eEyVal*wEyVal) * 1e9     # the factor 1e9 is to adjust the unit from C/ns (from mobility) to C/s which is A
        else:
            x_next = current_pos[charge_type][0]
            y_next = current_pos[charge_type][1]           
            curr = np.float64(0)  
        current[charge_type].append(curr)
        current_pos[charge_type] = [x_next,y_next]

    while (min(Y) < pos_copy["electron"][1] < max(Y)) or (min(Y) < pos_copy["hole"][1] < max(Y)) :
        calculate_current("electron")
        calculate_current("hole")
    
    return current

def collected_charge_vs_time(
    sensor: Sensor, initial_pos: Tuple[float, float] = (0, 0), timestep: float = 0.1, charge_count: int = 1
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
        current_wf = _calculate_field(initial_pos, pot, (sensor.n_pixel * sensor.pitch, sensor.thickness))
        while True:
            e_field_at_pos = (
                _calculate_field(current_pos[charge_type], e_field_x, (sensor.n_pixel * sensor.pitch, sensor.thickness)),
                _calculate_field(current_pos[charge_type], e_field_y, (sensor.n_pixel * sensor.pitch, sensor.thickness)),
            )
            current_pos[charge_type] = _propagate_charge(
                current_pos[charge_type], e_field_at_pos, mobility[charge_type], timestep
            )

            if charge_type == "electrons":
                stop_cond_pos = (
                    current_pos[charge_type][1] >= sensor.thickness - 0.0025
                )  # electron reached frontside of sensor
            elif charge_type == "holes":
                stop_cond_pos = current_pos[charge_type][1] <= 0.0025  # hole reached backside of sensor

            stop_cond_pos |= (
                abs(current_pos[charge_type][0] - (sensor.n_pixel * sensor.pitch)) <= 0.0025
            )  # charge reached side of sensor

            new_wf = _calculate_field(current_pos[charge_type], pot, (sensor.n_pixel * sensor.pitch, sensor.thickness))
            charge_per_step = charge_count * 0.001 * (new_wf - current_wf)  # scale down to proper value after propagation

            if stop_cond_pos:
                break

            charge[charge_type].append(charge_per_step if charge_type == "electrons" else -1 * charge_per_step)
            current_wf = new_wf

    return charge


@njit
def _calculate_field(position: Tuple[float, float], field, sensor_dim: Tuple[float, float]) -> float:
    bin_width_x = sensor_dim[0] / 500  # TODO: take binning from the sensor object
    bin_width_y = sensor_dim[1] / 500  # TODO: take binning from the sensor object
    field_at_pos = field[
        int(np.floor(position[1] / bin_width_y)), int(np.floor((position[0] + 0.5 * sensor_dim[0]) / bin_width_x))
    ]

    return field_at_pos


@njit
def _propagate_charge(start_loc: Tuple[float, float], field, mobility, timestep: float = 0.1) -> float:
    x_start, y_start = start_loc
    field_x, field_y = field
    x_final = x_start + mobility * field_x * timestep
    y_final = y_start + mobility * field_y * timestep
    return (x_final, y_final)

@njit
def _next_position(curr_loc: Tuple[float,float], e_field : Tuple[float,float], mobility:float, sign, timestep:float=0.1) -> float:
    [x_curr,y_curr] = curr_loc
    [e_field_x,e_field_y] = e_field
    x_next = x_curr + sign*mobility*e_field_x*timestep
    y_next = y_curr + sign*mobility*e_field_y*timestep
    return [x_next,y_next]


def _current_field(curr_loc:Tuple[float], interp_eE, interp_wE) -> float:
    x,y = curr_loc
    [interp_eEx, interp_eEy] = interp_eE
    [interp_wEx, interp_wEy] = interp_wE
    eEx = -interp_eEx([[y,x]])[0]
    eEy = -interp_eEy([[y,x]])[0]
    wEx = -interp_wEx([[y,x]])[0]
    wEy = -interp_wEy([[y,x]])[0]
    return eEx, eEy, wEx, wEy
