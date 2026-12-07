from dataclasses import asdict
from itertools import chain
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Iterator

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import PRNGKeyArray

from differt.em import MaterialsDict, materials, z_0
from differt.geometry import (
    ExhaustivePathTracer,
    Mesh,
    Scene,
    TracedPaths,
)
from differt.plugins import deepmimo
from differt.utils import sample_points_in_bounding_box


def test_export(key: PRNGKeyArray) -> None:
    mesh = Mesh.box(with_top=True, with_bottom=True)
    key_tx, key_rx = jax.random.split(key, 2)

    transmitters = sample_points_in_bounding_box(mesh.bounding_box, (1, 2), key=key_tx)
    receivers = sample_points_in_bounding_box(mesh.bounding_box, (4,), key=key_rx)
    num_tx = transmitters[..., 0].size
    num_rx = receivers[..., 0].size
    scene = Scene(mesh=mesh, transmitters=transmitters, receivers=receivers)

    with pytest.raises(
        ValueError, match="Scene must contain information about face materials"
    ):
        deepmimo.export(
            paths=scene.trace_paths(order=0, solver="exhaustive"),
            scene=scene,
            frequency=2.4e9,
        )

    mesh = mesh.set_materials("itu_concrete")
    scene = Scene(mesh=mesh, transmitters=transmitters, receivers=receivers)

    frequency = 2.4e9  # 2.4 GHz
    orders = [0, 1, 2]
    paths_by_order = [
        cast("TracedPaths", scene.trace_paths(order=order, solver="exhaustive"))
        for order in orders
    ]
    chunks_by_order = [
        list(
            cast(
                "Iterator[TracedPaths]",
                scene.trace_paths(
                    order=order, solver=ExhaustivePathTracer(chunk_size=100)
                ),
            )
        )
        for order in orders
    ]
    for paths, path_chunks in zip(paths_by_order, chunks_by_order, strict=True):
        dm = deepmimo.export(paths=paths, scene=scene, frequency=frequency)
        assert dm.num_tx == num_tx
        assert dm.num_rx == num_rx
        assert dm.num_paths == paths.vertices.shape[-3]
        dm = deepmimo.export(
            paths=iter(path_chunks),
            scene=scene,
            radio_materials=materials,
            frequency=frequency,
        )
        assert dm.num_tx == num_tx
        assert dm.num_rx == num_rx
        assert dm.num_paths == paths.vertices.shape[-3]

    dm = deepmimo.export(paths=iter(paths_by_order), scene=scene, frequency=frequency)
    assert dm.num_tx == num_tx
    assert dm.num_rx == num_rx
    num_paths = dm.num_paths
    paths_iter_iter = chain.from_iterable(chunks_by_order)
    dm = deepmimo.export(paths=paths_iter_iter, scene=scene, frequency=frequency)
    assert dm.num_tx == num_tx
    assert dm.num_rx == num_rx
    assert dm.num_paths == num_paths
    assert dm.primitives is None

    assert len(dm.asdict()) == len(asdict(dm))

    assert all(
        isinstance(arr, jax.Array) if arr is not None else True
        for arr in asdict(dm).values()
    ), f"{dm!r}"
    assert all(
        isinstance(arr, np.ndarray) if arr is not None else True
        for arr in asdict(dm.numpy()).values()
    ), f"{dm.numpy()!r}"

    # Check round-trip conversion
    chex.assert_trees_all_equal(
        dm.numpy().jax(),
        dm,
    )


@pytest.fixture(scope="module")
def sionna_canyon_deepmimo_setup() -> tuple[
    str, Scene, MaterialsDict, list[TracedPaths]
]:
    mi = pytest.importorskip("mitsuba", reason="mitsuba not installed")
    try:
        mi.set_variant("llvm_ad_mono_polarized")
    except (AttributeError, ImportError, RuntimeError):
        pytest.skip("Mitsuba variant 'llvm_ad_mono_polarized' not available")
    sionna = pytest.importorskip("sionna", reason="sionna not installed")
    file = sionna.rt.scene.simple_street_canyon

    differt_scene = Scene.load_xml(
        file, materials=MaterialsDict(materials)
    ).set_assume_quads()
    differt_scene = eqx.tree_at(
        lambda s: (s.transmitters, s.receivers),
        differt_scene,
        (jnp.array([-33.0, 0.0, 32.0]), jnp.array([20.0, 0.0, 2.0])),
    )
    custom_materials = MaterialsDict({
        name: eqx.tree_at(lambda m: m.thickness, mat, replace=0.1)
        for name, mat in materials.items()
    })
    max_order = 3
    masked_paths = [
        paths.masked()
        for order in range(max_order + 1)
        for paths in differt_scene.trace_paths(
            order=order,
            solver=ExhaustivePathTracer(chunk_size=100_000),
        )
    ]
    return file, differt_scene, custom_materials, masked_paths


@pytest.mark.slow
@pytest.mark.parametrize("tx_polarization", ["V", "H"])
@pytest.mark.parametrize("rx_polarization", ["V", "H"])
def test_match_sionna_on_simple_street_canyon(
    tx_polarization: Literal["V", "H"],
    rx_polarization: Literal["V", "H"],
    sionna_canyon_deepmimo_setup: tuple[str, Scene, MaterialsDict, list[TracedPaths]],
) -> None:
    sionna = pytest.importorskip("sionna", reason="sionna not installed")
    file, differt_scene, custom_materials, masked_paths = sionna_canyon_deepmimo_setup

    sionna_scene = sionna.rt.load_scene(file)

    sionna_scene.tx_array = sionna.rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization=tx_polarization,
    )

    sionna_scene.rx_array = sionna.rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization=rx_polarization,
    )

    tx = sionna.rt.Transmitter(name="tx", position=[-33.0, 0.0, 32.0])

    sionna_scene.add(tx)

    rx = sionna.rt.Receiver(name="rx", position=[20.0, 0.0, 2.0])

    sionna_scene.add(rx)

    max_order = 3

    sionna_solver = sionna.rt.PathSolver()
    sionna_paths = sionna_solver(sionna_scene, max_depth=max_order, refraction=False)

    dm = deepmimo.export(
        paths=iter(masked_paths),
        scene=differt_scene,
        frequency=sionna_scene.frequency.jax().item(0),
        include_primitives=True,
        polarization=(tx_polarization, rx_polarization),
        radio_materials=custom_materials,
    )
    assert isinstance(dm.power, jax.Array)
    dm = dm.numpy()
    assert isinstance(dm.power, np.ndarray)

    # Greedily sort the paths to match Sionna's order
    dm = dm._sort(sionna_paths)  # ruff: ignore[private-member-access]
    assert isinstance(dm.power, jax.Array)  # _sort returns JAX arrays
    assert dm.num_tx == sionna_paths.num_tx == 1
    assert dm.num_rx == sionna_paths.num_rx == 1

    chex.assert_trees_all_equal(
        dm.inter + 1,  # +1 to match Sionna's numbering
        jnp.moveaxis(sionna_paths.interactions.jax(), 0, -1),
    )

    chex.assert_trees_all_equal(
        dm.mask,
        True,  # All paths are valid in this case
    )

    # Sionna RT does not zero out interaction positions past the actual number
    # of bounces of a path (unlike DiffeRT), so those slots must be excluded
    # from the comparison.
    valid_interaction = (dm.inter != -1)[..., None]
    chex.assert_trees_all_close(
        jnp.where(valid_interaction, dm.inter_pos, 0.0),
        jnp.where(
            valid_interaction,
            jnp.moveaxis(sionna_paths.vertices.jax(), 0, -2),
            0.0,
        ),
        atol=1e-3,
    )

    chex.assert_trees_all_close(
        dm.delay,
        sionna_paths.tau.jax(),
    )

    chex.assert_trees_all_close(
        dm.aod_el,
        jnp.rad2deg(sionna_paths.theta_t.jax()),
    )

    chex.assert_trees_all_close(
        dm.aod_az,
        jnp.rad2deg(sionna_paths.phi_t.jax()),
        atol=3e-4,
    )

    chex.assert_trees_all_close(
        dm.aoa_el,
        jnp.rad2deg(sionna_paths.theta_r.jax()),
        atol=1e-4,
    )

    # We move the discontinuity to 360°->0° as angles are close to 180°
    chex.assert_trees_all_close(
        (dm.aoa_az + 360) % 360,
        (jnp.rad2deg(sionna_paths.phi_r.jax()) + 360) % 360,
        atol=1e-4,
    )

    a, tau = sionna_paths.cir(normalize_delays=False, out_type="jax")

    chex.assert_trees_all_close(
        dm.delay,
        tau,
    )

    a = a[:, 0, :, 0, :, :]  # Take only the first TX and RX polarization
    a = a[..., 0]  # Take only the first time instant

    # Only compare phase and power for paths with non-negligible power (e.g., > -150 dBW)
    # to avoid numerical instabilities and undefined phases on zero-power paths.
    valid = dm.power > -150.0

    chex.assert_trees_all_close(
        dm.phase[valid],
        jnp.angle(a, deg=True)[valid],
        # Loose tolerance: comparing against an independently-implemented RT engine,
        # and float32 op-fusion (jit) can shift multi-bounce phase by a few 0.01deg.
        atol=1e-1,
    )

    chex.assert_trees_all_close(
        dm.power[valid],
        10.0 * jnp.log10(jnp.abs(a) ** 2 / z_0)[valid],
        atol=1e-3,
    )


def test_export_multi_order_aoa_zenith_and_iter_paths() -> None:
    mesh = Mesh.plane(
        jnp.array([0.0, 0.0, -2.0]),
        normal=jnp.array([0.0, 0.0, 1.0]),
        side_length=20.0,
    ).set_materials("Concrete")
    scene = Scene(
        mesh=mesh,
        transmitters=jnp.array([[0.0, 0.0, 0.0]]),
        receivers=jnp.array([[1.0, 1.0, 1.0]]),
    )
    paths = scene.trace_paths(order=[0, 1])
    dm_zen = deepmimo.export(paths=paths, scene=scene, frequency=3.5e9)
    dm_el = deepmimo.export(paths=paths, scene=scene, frequency=3.5e9, zenith=False)

    # Order-0 LOS path arrives from (-1, -1, -1)/sqrt(3): zenith != 90, az == -135
    los_mask = (dm_zen.inter[..., 0] == -1) & dm_zen.mask
    assert bool(jnp.any(los_mask))
    chex.assert_trees_all_close(dm_zen.aoa_az[los_mask], jnp.array([-135.0]), atol=1e-3)
    chex.assert_trees_all_close(
        dm_el.aoa_el[los_mask], 90.0 - dm_zen.aoa_el[los_mask], atol=1e-4
    )

    # Shallow asdict preserves array identity without deep copy
    d = dm_zen.asdict()
    assert d["power"] is dm_zen.power

    # iter_paths yields 3D arrays matching (num_valid_for_order, order + 2, 3)
    yielded = list(dm_zen.iter_paths())
    assert len(yielded) == 2
    assert all(p.ndim == 3 and p.shape[-1] == 3 for p in yielded)
