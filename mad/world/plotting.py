"""3-D visualization helpers for `HexGrid` worlds."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.figure
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from mad.world.hex_grid import HexGrid


def plot_hex_sphere(
    grid: HexGrid,
    ax: Axes3D | None = None,
    highlight_cell_ids: list[int] | None = None,
) -> matplotlib.figure.Figure | None:
    # 3D plot of every cell polygon, pentagons shaded differently from hexagons.
    plot_fig = False
    if ax is None:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(projection="3d")
        plot_fig = True

    highlight = set(highlight_cell_ids) if highlight_cell_ids else set()
    polygons, colors = [], []
    for cell in grid.cells:
        polygons.append(cell.vertices)
        if cell.id in highlight:
            colors.append("tab:red")
        elif cell.is_pentagon:
            colors.append("tab:orange")
        else:
            colors.append("tab:blue")

    collection = Poly3DCollection(polygons, facecolors=colors, edgecolors="black", linewidths=0.3, alpha=0.85)
    ax.add_collection3d(collection)

    centers = np.array([cell.center for cell in grid.cells])
    ax.set_xlim(centers[:, 0].min(), centers[:, 0].max())
    ax.set_ylim(centers[:, 1].min(), centers[:, 1].max())
    ax.set_zlim(centers[:, 2].min(), centers[:, 2].max())
    ax.set_box_aspect((1, 1, 1))
    ax.set_title(f"{grid.planet.name} — {grid.n_cells} cells ({grid.n_pentagons} pentagons)")

    return fig if plot_fig else None  # type: ignore
