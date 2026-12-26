import numpy as np
from mad.objs import MovableObj, Planet


def random_point_at_planet_surface(
    planet: Planet, altitude: float = 10, name: str = "SurfaceObj", dims: int = 2
) -> MovableObj:
    # Create a random object at the 2D or 3D surface (+ altitude) of the planet.
    # the dims parameter allows to create a 2D or 3D point, with the other dimensions set to 0.

    if not 0 < dims < 4:
        raise ValueError("Dimensions for the point definition must be between 1 and 3")
    v = np.random.normal(size=dims)
    v /= np.linalg.norm(v)

    local_position = np.zeros(3)
    local_position[:dims] = (planet.radius + altitude) * v
    return MovableObj(position=planet.position + local_position, name=name)


def point_at_planet_surface_distance(
    planet: Planet, obj: MovableObj, distance_km: float, altitude: float = 10, name="RangedObj", dims: int = 2
) -> MovableObj:
    # Create a new random object at set distance from another point on the planet.
    # 2D or 3D mode.

    if not 1 < dims < 4:
        raise ValueError("Dimensions for the point definition must be 2 or 3")
    relative_position = obj.position - planet.position
    u = relative_position[:dims]
    u_norm = np.linalg.norm(u)
    if u_norm < 1e-8:
        raise ValueError("The starting object must not be at the planet center or outside the selected dimensions")
    u = u / u_norm
    sigma = (distance_km * 1000) / planet.radius

    # random orthogonal direction
    v = np.random.normal(size=dims)
    v -= np.dot(v, u) * u
    v_norm = np.linalg.norm(v)
    if v_norm < 1e-8:
        if dims == 2:
            v = np.array([-u[1], u[0]])
        else:
            basis = np.eye(3)[np.argmin(np.abs(u))]
            v = np.cross(u, basis)
        v_norm = np.linalg.norm(v)
    v /= v_norm

    point = np.cos(sigma) * u + np.sin(sigma) * v

    local_position = np.zeros(3)
    local_position[:dims] = (planet.radius + altitude) * point
    return MovableObj(position=planet.position + local_position, name=name)
