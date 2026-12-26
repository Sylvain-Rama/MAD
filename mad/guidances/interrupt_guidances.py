"""Guidance interrupt functions.
A Guidance Manager can be configured with a list of guidance laws each with its own interrupt functions.
These functions can be used to interrupt a guidance law based on missile state, target state, planet state, simulation time, or travelled distance.
See guidances/base_guidances.py for the GuidanceInterrupts dataclass, which is passed to the interrupt functions.
"""

from mad.guidances.base_guidances import GuidanceInterrupts
import numpy as np


def interrupt_at_t(interrupts: GuidanceInterrupts, t: float) -> bool:
    """Interrupt the current guidance law when simulation time reaches a value (s)."""
    return interrupts.t is not None and interrupts.t > t


def interrupt_at_travelled_distance(interrupts: GuidanceInterrupts, travelled_distance_m: float) -> bool:
    """Interrupt the current guidance law when missile has travelled a distance (m)."""
    return interrupts.travelled_distance_m is not None and interrupts.travelled_distance_m > travelled_distance_m


def interrupt_at_altitude(interrupts: GuidanceInterrupts, reached_altitude_m: float) -> bool:
    """Interrupt the current guidance law when missile reaches a certain altitude (m)."""
    if interrupts.missile is None or interrupts.reference_planet is None:
        raise ValueError("Missile and reference planet must be provided for this GuidanceInterrupt.")
    altitude = (
        np.linalg.norm(interrupts.missile.position - interrupts.reference_planet.position)
        - interrupts.reference_planet.radius
    )
    return float(altitude) > reached_altitude_m


def interrupt_at_linear_distance_to_target(interrupts: GuidanceInterrupts, reached_distance_m: float) -> bool:
    """Interrupt the current guidance law when missile reaches a certain linear distance to the target (m)."""
    if interrupts.missile is None or interrupts.target is None:
        raise ValueError("Missile and target must be provided for this GuidanceInterrupt.")
    distance_to_target = np.linalg.norm(interrupts.missile.position - interrupts.target.position)
    return float(distance_to_target) < reached_distance_m


def interrupt_at_surface_distance_to_target(interrupts: GuidanceInterrupts, reached_distance_m: float) -> bool:
    """Interrupt the current guidance law when missile reaches a certain surface distance to the target (m)."""
    if interrupts.missile is None or interrupts.target is None or interrupts.reference_planet is None:
        raise ValueError("Missile, target, and reference planet must be provided for this GuidanceInterrupt.")

    surface_distance = interrupts.reference_planet.surface_distance(interrupts.missile, interrupts.target)
    return surface_distance < reached_distance_m


def interrupt_at_angle(interrupts: GuidanceInterrupts, reached_angle_rad: float) -> bool:
    """Interrupt when the flight-path angle falls to ``reached_angle_rad`` (rad)."""
    if interrupts.gamma is None:
        raise ValueError("The active guidance law must provide a gamma value for this GuidanceInterrupt.")
    return float(interrupts.gamma) <= reached_angle_rad
