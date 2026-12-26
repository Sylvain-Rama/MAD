from __future__ import annotations

from time import time
import pandas as pd
import numpy as np
from mad.utils.logger import SourceLogger
from mad.objs.base import Body
from mad.objs.planets import Planet

logger = SourceLogger()


class HistoryCollector:
    """Records object state at each simulation step at the loop level.

    Parameters
    ----------
    fields:
        Names of fields to capture each step.  Supported values:

        - ``"t"``        – object time (float, from ``obj.t``)
        - ``"position"`` – 3-D position vector stored as a list ``[x, y, z]``
        - ``"velocity"`` – 3-D velocity vector stored as a list ``[x, y, z]``
        - ``"gamma"``    – guidance pitch angle from ``obj.guidance_results.gamma``
                           (``None`` when the object has no active guidance)

    Results are stored per object, keyed by ``obj._id``.  Each value is a dict
    of column-name → list, directly usable as a ``pd.DataFrame`` constructor
    argument::

        collector = HistoryCollector(["t", "position", "velocity", "gamma"])
        sim.run(objs, planet, collector=collector)
        df = pd.DataFrame(collector.to_dict()["Payload_RV1_0"])
    """

    def __init__(self, fields: list[str], ignore_objects: list[str] | None = None) -> None:
        self.ignore_objects = ignore_objects or []
        self.fields = list(fields)
        self._data: dict[str, dict[str, list]] = {}
        self._names: dict[str, str] = {}  # _id -> name
        self._reference_planets: dict[str, Planet | None] = {}

    def _columns_for(self, field: str) -> list[str]:
        return [field]

    def record(self, objs: list) -> None:
        """Capture the current state of all active objects in *objs*."""
        for obj in objs:
            if not obj.active or obj._id in self.ignore_objects:
                continue
            key = obj._id
            if key not in self._data:
                self._data[key] = {col: [] for f in self.fields for col in self._columns_for(f)}
                self._names[key] = obj.name
                self._reference_planets[key] = getattr(obj, "reference_planet", None)
            entry = self._data[key]
            for f in self.fields:
                if f == "t":
                    entry["t"].append(float(obj.t))
                elif f == "position":
                    entry["position"].append(obj.position.tolist())
                elif f == "velocity":
                    entry["velocity"].append(obj.velocity.tolist())
                elif f == "gamma":
                    gr = getattr(obj, "guidance_results", None)
                    entry["gamma"].append(gr.gamma if gr is not None else None)

    def to_dict(self) -> dict[str, dict[str, list]]:
        """Return collected history as ``{obj._id: {column: [values, ...]}}``."""
        return self._data

    def extract_history(self) -> pd.DataFrame:
        """Build a deduplicated DataFrame from a HistoryCollector.

        Columns: ``t``, ``name``, ``_id``, ``position`` ([x, y, z]), ``velocity`` ([x, y, z]),
        ``posx``, ``posz``, ``speed`` (m/s), ``altitude`` (m above the reference planet when set),
        ``gamma`` (rad, ``None`` when unavailable).
        Rows are deduplicated on (``_id``, ``t``).
        """
        if not self._data:
            return pd.DataFrame()  # type: ignore[return-value]

        records = []
        for _id, cols in self._data.items():
            name = self._names.get(_id, _id)
            positions = cols.get("position", [])
            velocities = cols.get("velocity", [])
            times = cols.get("t", [])
            gammas = cols.get("gamma", [])
            for i, (t, pos, vel) in enumerate(zip(times, positions, velocities)):
                pos_arr = np.asarray(pos)
                vel_arr = np.asarray(vel)
                planet = self._reference_planets.get(_id)
                altitude = (
                    float(np.linalg.norm(pos_arr - planet.position) - planet.radius)
                    if planet is not None
                    else float(np.linalg.norm(pos_arr))
                )
                speed = float(np.linalg.norm(vel_arr))
                records.append(
                    {
                        "time": t,
                        "name": name,
                        "_id": _id,
                        "position": pos,
                        "velocity": vel,
                        "posx": float(pos_arr[0]),
                        "posz": float(pos_arr[1]),
                        "speed": speed,
                        "altitude": altitude,
                        "gamma": gammas[i] if i < len(gammas) else None,
                    }
                )
        df = pd.DataFrame(records)
        if not df.empty:
            df = df.drop_duplicates(subset=["_id", "time"]).reset_index(drop=True)
        return df


class Simulation:
    def __init__(
        self,
        max_time: float = 3600.0,
        dt: float = 1.0,
        planet: Planet | None = None,
        gravity_bodies: set[Planet] | None = None,
    ):
        self.max_time = max_time
        self.dt = dt
        self.planet = planet
        self.gravity_bodies = set(gravity_bodies) if gravity_bodies is not None else set()
        if planet is not None:
            self.gravity_bodies.add(planet)
        self.collector = HistoryCollector(["t", "position", "velocity", "gamma"])

    def run(
        self,
        moving_objs: list[Body],
        planet: Planet | None = None,
    ) -> None:
        """Run a simple simulation of the given objects moving under the influence of the planet's gravity and atmospheric drag.
        The objects must have their initial position and velocity set. The simulation runs until max_time
        or until all objects are inactive (e.g. impacted). The results are stored in self.results.

        If a *collector* is provided, it records the requested fields for every active object after
        each integration step (including the initial state before the first step)."""

        active_objs = moving_objs[:]
        gravity_bodies = set(self.gravity_bodies)
        if planet is not None:
            gravity_bodies.add(planet)
        reference_planet = planet if planet is not None else self.planet
        if not gravity_bodies:
            gravity_bodies = {obj.reference_planet for obj in active_objs if obj.reference_planet is not None}
        if not gravity_bodies:
            raise ValueError("Simulation requires gravity bodies or objects with reference planets.")
        default_reference_planet = next(iter(gravity_bodies)) if len(gravity_bodies) == 1 else None
        for obj in active_objs:
            obj_reference_planet = reference_planet or obj.reference_planet or default_reference_planet
            obj.bind_environment(reference_planet=obj_reference_planet, gravity_bodies=gravity_bodies)
        t = 0.0
        start = time()
        logger["Simulation"].info(f"{t:<.2f}s - Starting simulation.")

        self.collector.record(active_objs)

        while (t < self.max_time) and any(obj.active for obj in active_objs):
            new_objects: list[Body] = []
            t += self.dt

            # Update all active objects and collect any new objects they spawn (e.g. Payloads from missiles).
            for obj in active_objs:
                if not obj.active:
                    continue
                spawned = obj.update(self.dt, command=None)
                if spawned:
                    new_objects.extend(spawned)

            if new_objects:
                logger["Simulation"].info(
                    f"{t:<.2f}s - New objects spawned this step: {[obj.name for obj in new_objects]}"
                )

                for obj in new_objects:
                    obj_reference_planet = reference_planet or obj.reference_planet or default_reference_planet
                    obj.bind_environment(reference_planet=obj_reference_planet, gravity_bodies=gravity_bodies)

                active_objs.extend(new_objects)

            # Integrate all active objects' positions and velocities according to planet's gravity and drag.
            for obj in active_objs:
                if not obj.active:
                    continue
                obj.integrate(self.dt)

            self.collector.record(active_objs)

        stop = time()
        logger["Simulation"].info(f"{t:<.2f}s - Simulation ended. Took {stop - start:.2f} s of real time.")
        self.results = self.collector.extract_history()
        self.final_objs = active_objs


# Convenience function for quick simulations without logging.
def run_simple_simulation(
    moving_objs: list[Body], planet: Planet, dt: float = 0.1, max_time: float = 3600.0
) -> list[Body]:
    """Run a simple simulation of the given objects moving under the influence of the planet's gravity and atmospheric drag.
    The objects must have their initial position and velocity set. The simulation runs until max_time
    or until all objects are inactive (e.g. impacted or ran out of propellant). Returns the collected history as a dictionary.
    """
    active_objs = moving_objs[:]
    t = 0.0

    while (t < max_time) and any(obj.active for obj in active_objs):

        for obj in active_objs[:]:
            if not obj.active:
                continue
            _ = obj.update(dt)
            obj.integrate(dt, planet=planet)

        t += dt

    return active_objs
