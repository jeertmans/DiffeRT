from contextlib import nullcontext as does_not_raise
from typing import LiteralString

import numpy as np
import pytest

from differt.plotting import (
    draw_contour,
    draw_image,
    draw_markers,
    draw_mesh,
    draw_paths,
    draw_rays,
    draw_surface,
    use,
)

from .params import matplotlib, plotly, vispy


@pytest.mark.parametrize(
    "backend",
    [vispy, matplotlib, plotly],
)
def test_draw_mesh(
    backend: LiteralString,
) -> None:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    with use(backend):
        _ = draw_mesh(vertices, triangles)


@pytest.mark.parametrize(
    "backend",
    [vispy, matplotlib, plotly],
)
def test_draw_paths(
    backend: LiteralString,
    rng: np.random.Generator,
) -> None:
    paths = rng.random(size=(10, 4, 3))
    with use(backend):
        _ = draw_paths(paths)


@pytest.mark.parametrize(
    "backend",
    [vispy, matplotlib, plotly],
)
def test_draw_rays(
    backend: LiteralString,
    rng: np.random.Generator,
) -> None:
    ray_origins, ray_directions = rng.random(size=(2, 10, 4, 3))
    with use(backend):
        _ = draw_rays(ray_origins, ray_directions)


@pytest.mark.parametrize(
    "backend",
    [vispy, matplotlib, plotly],
)
@pytest.mark.parametrize("with_labels", [True, False])
def test_draw_markers(
    backend: LiteralString,
    with_labels: bool,
    rng: np.random.Generator,
) -> None:
    markers = rng.random(size=(4, 3))

    labels = ["A", "B", "C", "D"] if with_labels else None

    if backend == "matplotlib" and with_labels:
        expectation = pytest.warns(
            UserWarning,
            match="Matplotlib does not currently support adding labels to markers",
        )
    else:
        expectation = does_not_raise()

    with use(backend), expectation:
        _ = draw_markers(markers, labels=labels, text_kwargs={"rotation": 30})


@pytest.mark.parametrize(
    "backend",
    [vispy, matplotlib, plotly],
)
@pytest.mark.parametrize(
    "pass_xy",
    [True, False],
)
@pytest.mark.parametrize(
    "channels",
    [None, 3, 4],
)
def test_draw_image(
    backend: LiteralString,
    pass_xy: bool,
    channels: int | None,
) -> None:
    # VisPY does not support float64 and will complain if provided
    x = np.linspace(0, 1, 10, dtype=np.float32)
    y = np.linspace(0, 1, 20, dtype=np.float32)
    X, Y = np.meshgrid(x, y)  # ruff: ignore[non-lowercase-variable-in-function]
    data = X * Y

    if channels is not None:
        data = (np.stack([data] * channels, axis=-1)) / data.max()

    with use(backend):
        _ = draw_image(data, x=x if pass_xy else None, y=y if pass_xy else None)


@pytest.mark.parametrize(
    "backend",
    [vispy, matplotlib, plotly],
)
@pytest.mark.parametrize(
    "pass_xy",
    [True, False],
)
@pytest.mark.parametrize("fill", [False, True])
@pytest.mark.parametrize("levels", [None, 10, np.linspace(0, 1, 21)])
def test_draw_contour(
    backend: LiteralString, pass_xy: bool, fill: bool, levels: int | np.ndarray | None
) -> None:
    # VisPY does not support float64 and will complain if provided
    x = np.linspace(0, 1, 10, dtype=np.float32)
    y = np.linspace(0, 1, 20, dtype=np.float32)
    X, Y = np.meshgrid(x, y)  # ruff: ignore[non-lowercase-variable-in-function]
    data = X * Y

    if (backend == "vispy" and (fill or isinstance(levels, int))) or (
        backend == "plotly" and isinstance(levels, np.ndarray)
    ):
        expectation = pytest.warns(
            UserWarning,
            match=f"{'VisPy' if backend == 'vispy' else 'Plotly'} does not support",
        )
    else:
        expectation = does_not_raise()

    with use(backend), expectation:
        _ = draw_contour(
            data,
            x=x if pass_xy else None,
            y=y if pass_xy else None,
            levels=levels,
            fill=fill,
        )


@pytest.mark.parametrize(
    "backend",
    [vispy, matplotlib, plotly],
)
@pytest.mark.parametrize(
    "pass_xy",
    [True, False],
)
@pytest.mark.parametrize(
    "pass_colors",
    [True, False],
)
def test_draw_surface(
    backend: LiteralString,
    pass_xy: bool,
    pass_colors: bool,
) -> None:
    x = np.linspace(0, 1, 10)
    y = np.linspace(0, 1, 20)
    X, Y = np.meshgrid(x, y)  # ruff: ignore[non-lowercase-variable-in-function]
    Z = X * Y  # ruff: ignore[non-lowercase-variable-in-function]

    if backend in {"vispy", "matplotlib"} and pass_colors:
        expectation = pytest.warns(
            UserWarning,
            match="VisPy does not currently support coloring like we would like"
            if backend == "vispy"
            else "Matplotlib requires 'colors' to be RGB or RGBA values",
        )
    else:
        expectation = does_not_raise()

    with use(backend), expectation:
        _ = draw_surface(
            x=X if pass_xy else None,
            y=Y if pass_xy else None,
            z=Z,
            colors=X * X + Y * Y + Z * Z if pass_colors else None,
        )


@pytest.mark.parametrize("backend", [vispy, matplotlib, plotly])
def test_draw_empty_mesh_and_int_paths_and_uniform_surface(
    backend: LiteralString,
) -> None:
    with use(backend):
        _ = draw_mesh(np.empty((0, 3)), np.empty((0, 3), dtype=int))

    int_paths = np.array([[[0, 0, 0], [1, 0, 0]], [[0, 5, 0], [1, 5, 0]]], dtype=int)
    with use(backend):
        out = draw_paths(int_paths)

    if backend == "matplotlib":
        xs, _, _ = out.axes[0].lines[0].get_data_3d()
        assert np.isnan(xs[2])
    elif backend == "plotly":
        assert np.isnan(out.data[0].x[2])

    if backend == "matplotlib":
        z = np.zeros((4, 4))
        with use(backend), pytest.warns(UserWarning, match="RGB or RGBA"):
            _ = draw_surface(z=z, colors=np.ones((4, 4)))
