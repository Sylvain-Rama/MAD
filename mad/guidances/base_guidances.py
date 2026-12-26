"""Guidance laws for missiles and rockets.
Guided objects are expected to implement the GuidableObj protocol, which exposes position, velocity, and other attributes needed for guidance calculations.
Guidance classes are responsible for computing the desired acceleration direction and magnitude.
The GuidanceManager class allows for sequencing multiple guidance laws, switching between them based on time, distance, or other conditions.

Interrupts can be defined to switch guidance laws based on missile state, target state, planet state, simulation time, or travelled distance.
See guidances/interrupt_guidances.py for examples of interrupt functions.

Both Guidances and GuidanceManager classes can be used in the same way, as they both implement the same get_guidance interface.
It is for the user to decide whether to use a single guidance law or a sequence of guidance laws for a given missile.
"""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from enum import Enum
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Protocol, cast
import numpy as np
from numpy.typing import NDArray
from mad.utils.logger import SourceLogger

if TYPE_CHECKING:
    from mad.objs.base import MovableObj
    from mad.objs.planets import Planet

logger = SourceLogger()

# Guidance states for the missile, used to indicate the current phase of flight and guidance law.
GuidanceStates = Enum("GuidanceStates", ["IDLE", "POWERED", "COASTING", "TERMINAL", "RELEASE_PAYLOAD", "DETONATE"])


class GuidableObj(Protocol):
    """Structural interface expected by all Guidance implementations.

    Any object that exposes these attributes can be guided."""

    position: NDArray
    velocity: NDArray
    name: str

    @property
    def pos_norm(self) -> NDArray: ...

    @property
    def vel_norm(self) -> NDArray: ...

    @property
    def burned_fraction(self) -> float: ...

    @property
    def has_thrust(self) -> bool: ...

    @property
    def thrust_acc(self) -> float: ...

    def degrade(self) -> None: ...


@dataclass
class GuidanceResults:
    """Results of a guidance law computation.
    Contains the desired acceleration direction, magnitude, and the current guidance state.
    """

    direction: NDArray  # Unit vector indicating the desired direction of acceleration (m/s²)
    state: GuidanceStates
    modify_config: dict[str, Any] | None = (
        None  # Optional dictionary of attributes to change the object's configuration (e.g., Cd, mass, etc.) for the next time step.
    )
    modify_stage: dict[str, Any] | None = (
        None  # Optional dictionary of attributes to change the rocket's current stage (e.g., mass, thrust, Isp, etc.) for the next time step.
    )
    gamma: float | None = None  # Optional angular velocity command for advanced guidance laws
    magnitude: float | None = None  # Optional desired acceleration magnitude (m/s²)
    release_velocity: NDArray | None = None  # Optimal payload release velocity vector (m/s)
    next_guidance: bool = False  # Whether to switch to the next guidance in the guidance list.


@dataclass
class GuidanceInterrupts:
    """Optional guidance interrupt objects that can be used to switch to the next guidance law."""

    missile: MovableObj | None = None  # Switch when action on missile
    target: MovableObj | None = None  # Switch when action on target
    reference_planet: Planet | None = None  # Switch when action on planet
    t: float = 0.0  # Switch when simulation time reaches a value (s)
    travelled_distance_m: float = 0.0  # Switch when missile has travelled a distance (m)
    gamma: float | None = None  # Current flight-path angle from the active guidance law (rad)


class Guidance(ABC):
    """Base class for all guidance laws.

    Provides shared geometry helpers (`central_angle`, `local_frame`,
    `optimal_gamma`, `gravity_turn_direction`) so subclasses only need to
    implement `get_guidance`.  All concrete subclasses start in the
    ``GuidanceStates.POWERED`` state; subclasses that need a different initial state
    should override it after calling ``super().__init__``.
    """

    def __init__(
        self,
        reference_planet: Planet,
        target: MovableObj,
        interrupt_fn: Callable[["GuidanceInterrupts"], bool] | None = None,
    ):
        self.reference_planet = reference_planet
        self.target = target
        self.interrupt_fn = interrupt_fn
        self.state = GuidanceStates.POWERED
        # Sign convention: +1 if local t_hat from local_frame is prograde (toward target), -1 if retrograde.
        # Resolved once on the first _resolve_t_hat_sign call.
        self._t_hat_sign: float | None = None
        self.next_guidance: bool = False  # Whether to switch to the next guidance in the guidance list.

        self.t = 0.0
        self.dt = 0.0  # Duration of the last update step (s), 0 on the first call.
        self.travelled_distance = 0.0
        self._started = False  # Guards against a bogus dt on the first update, e.g. after a mid-flight guidance switch.
        self.guidance_interrupts = GuidanceInterrupts(
            missile=None,
            target=None,
            reference_planet=None,
            t=self.t,
            travelled_distance_m=self.travelled_distance,
        )  # Optional guidance interrupt objects that can be used to switch to the next guidance law.

    def __deepcopy__(self, memo: dict[int, Any]) -> "Guidance":
        """Copy the guidance state, but keep pointing at the same target object, so that it can be tracked."""
        clone = self.__class__.__new__(self.__class__)
        memo[id(self)] = clone
        memo[id(self.target)] = self.target
        clone.__dict__.update(deepcopy(self.__dict__, memo))
        return clone

    @staticmethod
    def central_angle(missile: GuidableObj, target: MovableObj, reference_planet: Planet | None = None) -> NDArray:
        if reference_planet is None:
            missile_position = missile.position
            target_position = target.position
        else:
            missile_position = missile.position - reference_planet.position
            target_position = target.position - reference_planet.position
        missile_norm = np.linalg.norm(missile_position)
        target_norm = np.linalg.norm(target_position)
        if missile_norm < 1e-8 or target_norm < 1e-8:
            return np.asarray(0.0)
        cosine = np.dot(missile_position, target_position) / (missile_norm * target_norm)
        return np.arccos(np.clip(cosine, -1, 1))

    def _relative_position(self, obj: GuidableObj | MovableObj) -> NDArray:
        return obj.position - self.reference_planet.position

    def _radial_direction(self, obj: GuidableObj | MovableObj) -> NDArray:
        relative_position = self._relative_position(obj)
        radius = np.linalg.norm(relative_position)
        return relative_position / radius if radius >= 1e-8 else np.zeros_like(relative_position)

    def _altitude(self, obj: GuidableObj | MovableObj) -> float:
        return float(np.linalg.norm(self._relative_position(obj)) - self.reference_planet.radius)

    def local_frame(self, missile: GuidableObj) -> tuple[NDArray, NDArray]:
        r_hat = self._radial_direction(missile)
        rt_hat = self._radial_direction(self.target)

        t_hat = np.cross(np.cross(rt_hat, r_hat), r_hat)
        t_norm = np.linalg.norm(t_hat)
        if t_norm < 1e-8:
            return r_hat, np.zeros_like(r_hat)

        t_hat /= t_norm
        return r_hat, t_hat

    def optimal_gamma(self, missile: GuidableObj, sigma: NDArray) -> NDArray:
        v = np.linalg.norm(missile.velocity)
        gamma = np.arctan(
            (v**2 - self.reference_planet.mu / np.linalg.norm(self._relative_position(missile)))
            / v**2
            * np.tan(sigma / 2)
        )
        return gamma

    def _resolve_t_hat_sign(self, r_hat: NDArray, t_hat: NDArray) -> float:
        """Return (and cache) the sign that makes ``t_hat`` point prograde toward ``self.target``.

        Returns +1.0 if ``t_hat`` already points in the prograde direction, -1.0 otherwise.
        The result is cached so the orientation is determined only on the first call.
        """
        if self._t_hat_sign is None:
            rt_hat = self._radial_direction(self.target)
            prograde = rt_hat - np.dot(rt_hat, r_hat) * r_hat
            self._t_hat_sign = 1.0 if np.dot(prograde, t_hat) >= 0 else -1.0
        return self._t_hat_sign

    def update(self, missile: GuidableObj, t: float) -> None:
        if not self._started:
            # First call for this guidance instance (including mid-flight switches): seed the clock, don't backfill distance.
            self.t = t
            self.dt = 0.0
            self._started = True
        else:
            dt = t - self.t
            self.travelled_distance += float(np.linalg.norm(missile.velocity) * dt)
            self.t = t
            self.dt = dt

        self.guidance_interrupts = GuidanceInterrupts(
            missile=cast(Any, missile),
            target=self.target,
            reference_planet=self.reference_planet,
            t=self.t,
            travelled_distance_m=self.travelled_distance,
        )

    def get_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        """Update state, compute guidance, then evaluate any interrupt condition."""
        self.update(missile, t)
        results = self._compute_guidance(missile, t)
        self.guidance_interrupts.gamma = results.gamma
        if self.interrupt_fn is not None and self.interrupt_fn(self.guidance_interrupts):
            self.next_guidance = True
        results.next_guidance = self.next_guidance
        return results

    @abstractmethod
    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults: ...

    """Update to create a new guidance law, computing the desired acceleration direction
    and magnitude based on the missile's current state and the target's state."""


class GuidanceManager:
    """
    Manages a sequence of guidance laws, with their triggers and switches.
    """

    def __init__(self, guidances: list[Guidance]):
        self.guidances = guidances
        self.current_index = 0
        self.target = guidances[0].target
        self.reference_planet = guidances[0].reference_planet

    def get_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        if self.current_index >= len(self.guidances):
            return GuidanceResults(
                direction=missile.vel_norm,
                state=GuidanceStates.IDLE,
            )

        current_guidance = self.guidances[self.current_index]
        results = current_guidance.get_guidance(missile, t)

        if current_guidance.next_guidance:
            self.current_index += 1
            if self.current_index < len(self.guidances):
                logger["Guidance"].info(
                    f"{t:<.2f}s - Switching to guidance law {self.current_index}: {self.guidances[self.current_index].__class__.__name__}"
                )
                self.reference_planet = self.guidances[self.current_index].reference_planet
                self.target = self.guidances[self.current_index].target
            else:
                logger["Guidance"].info(f"{t:<.2f}s - No more guidance laws to switch to.")

        return results


class NoGuidance(Guidance):
    """No guidance: the missile continues on its current trajectory without any course correction."""

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        return GuidanceResults(
            direction=missile.vel_norm,
            state=GuidanceStates.POWERED,
            next_guidance=self.next_guidance,
        )


class NoGuidanceNoThrust(Guidance):
    """Idle guidance: the missile is not guided, returning 0 will remove thrust."""

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        return GuidanceResults(
            direction=np.zeros_like(missile.velocity),
            state=GuidanceStates.IDLE,
            next_guidance=self.next_guidance,
        )


class ReleasePayload(Guidance):
    """Release payload guidance: the missile releases its payload when it reaches the target."""

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        return GuidanceResults(
            direction=missile.vel_norm,
            state=GuidanceStates.RELEASE_PAYLOAD,
            next_guidance=self.next_guidance,
        )


# TODO: This HoldPosition guidance is fine for short waits, but presents a significant drift
# For long waits. To be improved.
class HoldPosition(Guidance):
    """Hold-position guidance: counteracts gravity and damps residual velocity to keep
    the object stationary at its current position until an interrupt is triggered.
    """

    def __init__(
        self,
        planet: Planet,
        target: MovableObj,
        velocity_damping: float = 1.0,
        interrupt_fn: Callable[["GuidanceInterrupts"], bool] | None = None,
    ):
        super().__init__(planet, target, interrupt_fn=interrupt_fn)
        self.velocity_damping = velocity_damping

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        # Acceleration required to cancel gravity at the current position.
        gravity = self.reference_planet.gravity(cast(Any, missile))
        a_required = -gravity

        # Retro-thrust component to damp any residual velocity.
        a_required = a_required - self.velocity_damping * missile.velocity

        norm = np.linalg.norm(a_required)
        if norm < 1e-8:
            return GuidanceResults(
                direction=self._radial_direction(missile),
                state=self.state,
                magnitude=0.0,
                next_guidance=self.next_guidance,
            )

        return GuidanceResults(
            direction=a_required / norm,
            state=self.state,
            magnitude=float(norm),
            next_guidance=self.next_guidance,
        )


class PurePursuitGuidance(Guidance):
    """Pure Pursuit Guidance: the missile always points directly at the target."""

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        los = self.target.position - missile.position
        los_norm = np.linalg.norm(los)
        if los_norm < 1e-8:
            return GuidanceResults(
                direction=np.zeros(3), state=GuidanceStates.DETONATE, next_guidance=self.next_guidance
            )
        los_hat = los / los_norm

        return GuidanceResults(
            direction=los_hat,
            state=self.state,
            next_guidance=self.next_guidance,
        )


class GravityTurn(Guidance):
    """Gravity turn: the rocket starts vertically and gradually turns towards the target, following a smooth curve.
    The optimal curve is computed based on the current velocity and the central angle to the target."""

    def gravity_turn_direction(self, missile: GuidableObj, optimal_gamma: NDArray) -> NDArray:
        r_hat, t_hat = self.local_frame(missile)
        theta = optimal_gamma * missile.burned_fraction
        d = np.cos(theta) * r_hat + np.sin(theta) * t_hat
        return d / np.linalg.norm(d)

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        sigma = self.central_angle(missile, self.target, self.reference_planet)
        gamma = self.optimal_gamma(missile, sigma)

        return GuidanceResults(
            direction=self.gravity_turn_direction(missile, gamma), state=self.state, next_guidance=self.next_guidance
        )


class ProportionalNavigation(Guidance):
    """Proportional Navigation (PN) terminal guidance for reentry vehicles.

    Commands acceleration perpendicular to the current velocity, proportional
    to the line-of-sight (LOS) rotation rate:

        a_cmd = N * v_c * los_rate_hat  (perpendicular to velocity)

    where N is the navigation gain (typically 3-5), v_c is the closing speed,
    and los_rate_hat is the unit LOS angular rate vector.

    Guidance is dormant until the payload is within `activation_altitude_km`
    OR within `activation_range_km` surface distance of the target. The LOS
    history is reset at activation to avoid a stale derivative.
    """

    def __init__(
        self,
        planet: Planet,
        target: MovableObj,
        N: float = 4.0,
        activation_altitude_km: float | None = 300.0,
        activation_range_km: float | None = None,
        altitude_gain: float = 0.005,
        interrupt_fn: Callable[["GuidanceInterrupts"], bool] | None = None,
    ):
        super().__init__(planet, target, interrupt_fn=interrupt_fn)
        self.N = N
        self.activation_altitude_m = activation_altitude_km * 1000.0 if activation_altitude_km is not None else None
        self.activation_range_m = activation_range_km * 1000.0 if activation_range_km is not None else None
        self.altitude_gain = altitude_gain
        self._prev_los_hat: NDArray | None = None
        self._prev_t: float | None = None
        self._armed: bool = False

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        los = self.target.position - missile.position
        los_norm = np.linalg.norm(los)
        if los_norm < 1e-8:
            return GuidanceResults(
                direction=np.zeros(3), state=GuidanceStates.DETONATE, next_guidance=self.next_guidance
            )
        los_hat = los / los_norm

        v_norm = np.linalg.norm(missile.velocity)
        if v_norm < 1e-8:
            return GuidanceResults(direction=np.zeros(3), state=self.state, next_guidance=self.next_guidance)
        v_hat = missile.velocity / v_norm

        # Check arming conditions; reset LOS history on the transition.
        if not self._armed:
            altitude = self._altitude(missile)
            surface_range = self.reference_planet.radius * self.central_angle(
                missile, self.target, self.reference_planet
            )
            armed_by_alt = self.activation_altitude_m is not None and altitude <= self.activation_altitude_m
            armed_by_range = self.activation_range_m is not None and surface_range <= self.activation_range_m
            if armed_by_alt or armed_by_range:
                self._armed = True
                self._prev_los_hat = None
                self._prev_t = None
                logger["Guidance"].info(
                    f"{t:<.2f}s - PN armed at altitude {altitude/1000:.1f} km, range {surface_range/1000:.1f} km."
                )
            else:
                return GuidanceResults(direction=np.zeros(3), state=self.state, next_guidance=self.next_guidance)

        # On first call after arming, seed the LOS history.
        if self._prev_los_hat is None or self._prev_t is None:
            self._prev_los_hat = los_hat.copy()
            self._prev_t = t
            return GuidanceResults(direction=np.zeros(3), state=self.state, next_guidance=self.next_guidance)

        dt = t - self._prev_t
        if dt < 1e-9:
            self._prev_los_hat = los_hat.copy()
            self._prev_t = t
            return GuidanceResults(direction=np.zeros(3), state=self.state, next_guidance=self.next_guidance)

        # LOS rate vector (rad/s): d(los_hat)/dt projected perpendicular to los_hat
        d_los_hat = (los_hat - self._prev_los_hat) / dt
        # Remove component along los_hat to get pure angular rate
        los_rate = d_los_hat - np.dot(d_los_hat, los_hat) * los_hat

        self._prev_los_hat = los_hat.copy()
        self._prev_t = t

        los_rate_norm = np.linalg.norm(los_rate)

        # We are on the object.
        if los_rate_norm < 1e-6:
            return GuidanceResults(
                direction=np.zeros(3), state=GuidanceStates.DETONATE, next_guidance=self.next_guidance
            )

        # Closing velocity (positive when approaching)
        v_c = -np.dot(missile.velocity, los_hat)

        # PN command: a = N * v_c * los_rate_hat, in the plane perpendicular to LOS.
        # Then project onto the plane perpendicular to velocity so RCS doesn't brake.
        a_cmd = self.N * v_c * los_rate / los_rate_norm
        a_cmd = a_cmd - np.dot(a_cmd, v_hat) * v_hat

        # Altitude matching: add a radial term proportional to the altitude error between
        # the missile and the target.  This lets the guidance correct vertical separation
        # (e.g. interceptor at cruise altitude vs low-flying target) in addition to the
        # standard lateral PN correction.  Re-project perpendicular to velocity afterwards.
        r_hat = self._radial_direction(missile)
        alt_error = self._altitude(self.target) - self._altitude(missile)
        a_cmd += self.altitude_gain * alt_error * r_hat
        a_cmd = a_cmd - np.dot(a_cmd, v_hat) * v_hat

        cmd_norm = np.linalg.norm(a_cmd)
        if cmd_norm < 1e-8:
            return GuidanceResults(direction=np.zeros(3), state=self.state, next_guidance=self.next_guidance)

        return GuidanceResults(
            direction=a_cmd / cmd_norm, state=self.state, magnitude=float(cmd_norm), next_guidance=self.next_guidance
        )


class StraightUp(Guidance):
    """Straight up guidance: the missile always points straight up, along the local vertical."""

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        r_hat = self._radial_direction(missile)
        return GuidanceResults(
            direction=r_hat,
            state=self.state,
            next_guidance=self.next_guidance,
        )


class PitchRollManoeuver(Guidance):
    """Pitch and roll maneuver guidance: the missile performs a pitch and roll maneuver to align with the target."""

    def __init__(
        self,
        planet: Planet,
        target: MovableObj,
        interrupt_fn: Callable[["GuidanceInterrupts"], bool] | None = None,
        agressiveness: float = 0.5,  # Factor to adjust the aggressiveness of the maneuver
    ):
        super().__init__(planet, target, interrupt_fn=interrupt_fn)
        self.state = GuidanceStates.POWERED  # Start in powered state to allow for pitch and roll maneuver
        # We want to track the original angle between r_hat and t_hat to compute the change in angle during the maneuver.
        # This allows to interrupt the Guidance when a certain angle is reached.
        self.gamma: float | None = None
        self.agressiveness = agressiveness

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        r_hat, t_hat = self.local_frame(missile)

        # Simple pitch and roll maneuver towards the target
        desired_direction = r_hat + self.agressiveness * t_hat  # Adjust the factor for desired aggressiveness
        norm = np.linalg.norm(desired_direction)
        if norm < 1e-8:
            return GuidanceResults(direction=np.zeros(3), state=self.state, next_guidance=self.next_guidance)

        velocity_norm = np.linalg.norm(missile.velocity)
        if velocity_norm < 1e-8:
            gamma = np.pi / 2
        else:
            velocity_hat = missile.velocity / velocity_norm
            radial_velocity = np.dot(velocity_hat, r_hat)
            horizontal_velocity = velocity_hat - radial_velocity * r_hat
            gamma = np.arctan2(radial_velocity, np.linalg.norm(horizontal_velocity))

        self.gamma = float(gamma)
        return GuidanceResults(
            direction=desired_direction / norm,
            state=self.state,
            next_guidance=self.next_guidance,
            gamma=self.gamma,
        )


class DeployChute(Guidance):
    """Deploy parachute guidance: the missile deploys a parachute to slow down and descend."""

    def __init__(
        self,
        planet: Planet,
        target: MovableObj,
        interrupt_fn: Callable[["GuidanceInterrupts"], bool] | None = None,
        # Typical values for Mercury Capsule parachute deployment
        chute_Cd: float = 1.5,
        chute_ref_radius: float = 10.0,
    ):
        super().__init__(planet, target, interrupt_fn=interrupt_fn)
        self.state = GuidanceStates.POWERED  # Start in powered state to allow for chute deployment
        self.chute_Cd = chute_Cd
        self.chute_ref_radius = chute_ref_radius

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        return GuidanceResults(
            direction=np.zeros_like(missile.velocity),
            state=GuidanceStates.IDLE,
            next_guidance=True,
            modify_config={"Cd": self.chute_Cd, "area": np.pi * self.chute_ref_radius**2},
        )


class DropBoosters(Guidance):
    """Drop boosters guidance: the missile drops its boosters to reduce mass and change aerodynamics."""

    def __init__(
        self,
        planet: Planet,
        target: MovableObj,
        interrupt_fn: Callable[["GuidanceInterrupts"], bool] | None = None,
        # Typical values for booster drop
        new_mass: float = 1000.0,  # New mass after dropping boosters
        new_Cd: float = 0.5,  # New drag coefficient after dropping boosters
        new_ref_radius: float = 0.3,  # New reference radius after dropping boosters
    ):
        super().__init__(planet, target, interrupt_fn=interrupt_fn)
        self.state = GuidanceStates.POWERED  # Start in powered state to allow for booster drop
        self.new_mass = new_mass
        self.new_Cd = new_Cd
        self.new_ref_radius = new_ref_radius

    def _compute_guidance(self, missile: GuidableObj, t: float = 0.0) -> GuidanceResults:
        # Assuming the boosters are dropped and the missile's configuration changes
        return GuidanceResults(
            direction=missile.vel_norm,
            state=GuidanceStates.POWERED,
            next_guidance=True,
            modify_config={"mass": self.new_mass, "Cd": self.new_Cd, "ref_radius": self.new_ref_radius},
        )
