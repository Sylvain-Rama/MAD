"""Tests for mad.guidances — target tracking, and results must not depend on where the planet is placed."""

from copy import deepcopy
from functools import partial

import numpy as np
import pytest
from mad.configs import V1_guidance
from mad.configs.planets_cfg import EARTH_SETTINGS
from mad.guidances import (
    Chase,
    CircularOrbitAscent,
    CosinePitchProgram,
    CruiseGuidanceConfig,
    CruiseWaypointGuidance,
    GuidanceManager,
    HoldPosition,
    NoGuidanceNoThrust,
    OrbitalInjectionGuidance,
    OrbitalInsertion,
    PitchRollManoeuver,
    ProportionalNavigation,
    PurePursuitGuidance,
    RCSGuidance,
    StraightUp,
    TabulatedBallistic,
)
from mad.guidances.base_guidances import GravityTurn
from mad.guidances.interrupt_guidances import interrupt_at_altitude
from mad.objs.base import MovableObj
from mad.objs.cruise_missiles import CruiseMissile, CruiseMissileConfig
from mad.objs.planets import Planet, PlanetConfig
from mad.simulation import Simulation

OFFSET = np.array([7_000_000.0, -3_000_000.0, 5_000_000.0])
RADIUS = EARTH_SETTINGS["radius"]
UP = np.array([0.6, 0.48, 0.64])  # local vertical of the launch point
NORTH_EAST = np.array([-0.8, 0.36, 0.48])  # unit vector orthogonal to UP


class _Missile(MovableObj):
    burned_fraction = 0.5
    has_thrust = True
    thrust_acc = 30.0


def _surface_point(planet, angle_rad, altitude=0.0):
    direction = np.cos(angle_rad) * UP + np.sin(angle_rad) * NORTH_EAST
    return MovableObj(position=planet.position + (planet.radius + altitude) * direction)


def _moon_guidance(planet, target):
    moon = MovableObj(position=planet.position + np.array([384_400_000.0, 0.0, 0.0]))
    return OrbitalInjectionGuidance(reference_planet=planet, target_planet=moon)


def _cruise_guidance(planet, target):
    config = CruiseGuidanceConfig(waypoints=[_surface_point(planet, 0.0), target], **V1_guidance)
    return CruiseWaypointGuidance(planet, target, config)


GUIDANCES = {
    "hold_position": HoldPosition,
    "pure_pursuit": PurePursuitGuidance,
    "gravity_turn": GravityTurn,
    "proportional_navigation": ProportionalNavigation,
    "pitch_roll": PitchRollManoeuver,
    "rcs": RCSGuidance,
    "tabulated_ballistic": partial(TabulatedBallistic, ballistic_table_name="B53_warhead_full_range"),
    "cosine_pitch": partial(CosinePitchProgram, turn_end_altitude_m=180_000.0),
    "orbital_insertion": partial(OrbitalInsertion, perigee_altitude_m=200_000.0),
    "orbital_injection": _moon_guidance,
    "circular_orbit_ascent": partial(
        CircularOrbitAscent,
        orbit_altitude_m=185_000.0,
        interrupt_fn=lambda i: interrupt_at_altitude(i, 99_000.0),
    ),
    "cruise_waypoint": _cruise_guidance,
    "chase": Chase,
}


def _fly(factory, offset):
    """Evaluate a guidance law on two successive states, with the whole scene shifted by `offset`."""
    planet = Planet(PlanetConfig(**{**EARTH_SETTINGS, "position": offset.tolist()}))
    target = _surface_point(planet, 0.2)
    guidance = factory(planet, target=target)

    velocity = 2000.0 * UP + 1500.0 * NORTH_EAST + np.array([0.0, 0.0, 300.0])
    missile = _Missile(position=planet.position + (RADIUS + 100_000.0) * UP, velocity=velocity)
    first = guidance.get_guidance(missile, 0.0)
    missile.position += missile.velocity
    return first, guidance.get_guidance(missile, 1.0)


def test_copied_guidance_keeps_the_same_target():
    planet = Planet(PlanetConfig(**EARTH_SETTINGS))
    target = _surface_point(planet, 0.2)
    manager = GuidanceManager([StraightUp(planet, target), Chase(planet, target)])

    copied = deepcopy(manager)

    assert copied.target is target
    for original, law in zip(manager.guidances, copied.guidances):
        assert law is not original
        assert law.target is target


def test_interceptor_destroys_the_flying_target():
    planet = Planet(PlanetConfig(**EARTH_SETTINGS))
    position = (planet.radius + 1_000.0) * UP
    victim_config = CruiseMissileConfig(mass=1000.0, ref_radius=0.25, Cd=0.5, guidance=NoGuidanceNoThrust(planet, None))
    victim = CruiseMissile(victim_config, position, velocity=200.0 * NORTH_EAST, reference_planet=planet)
    chaser_config = CruiseMissileConfig(
        mass=450.0, ref_radius=0.1, Cd=0.5, guidance=Chase(planet, victim), thrust_acc=300.0
    )
    chaser = CruiseMissile(chaser_config, position - 500.0 * NORTH_EAST, reference_planet=planet)

    Simulation(max_time=20.0, dt=0.1, planet=planet).run([chaser, victim])

    assert not victim.active
    assert not chaser.active


@pytest.mark.parametrize("factory", GUIDANCES.values(), ids=GUIDANCES.keys())
def test_guidance_is_translation_invariant(factory):
    for expected, actual in zip(_fly(factory, np.zeros(3)), _fly(factory, OFFSET)):
        np.testing.assert_allclose(actual.direction, expected.direction, atol=1e-6)
        assert actual.state == expected.state
        assert actual.next_guidance == expected.next_guidance
        for name in ("magnitude", "gamma", "release_velocity"):
            value = getattr(expected, name)
            if value is None:
                assert getattr(actual, name) is None
            else:
                np.testing.assert_allclose(getattr(actual, name), value, rtol=1e-6)
