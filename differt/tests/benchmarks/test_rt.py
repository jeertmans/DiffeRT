import dataclasses
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array, Bool, Complex, Float, Int, PRNGKeyArray
from pytest_codspeed import BenchmarkFixture

from differt.em import compute_received_fields
from differt.geometry import (
    ExhaustivePathTracer,
    HybridPathTracer,
    SBRPathTracer,
    Scene,
    TracedPaths,
    fermat_path_on_planar_mirrors,
    fibonacci_lattice,
    first_triangle_hit_by_ray,
    image_method,
    ray_intersect_any_triangle,
    triangles_visible_from_vertex,
)

from ..geometry.utils import PlanarMirrorsSetup


def random_scene(scene: Scene, *, key: PRNGKeyArray) -> Scene:
    sample_objects = scene.mesh.object_bounds is not None
    return eqx.tree_at(
        lambda s: s.mesh,
        scene,
        scene.mesh.sample(0.5, by_masking=True, sample_objects=sample_objects, key=key),
    )


@pytest.mark.benchmark(group="image_method")
def test_image_method(
    large_random_planar_mirrors_setup: PlanarMirrorsSetup,
    benchmark: BenchmarkFixture,
) -> None:
    setup = large_random_planar_mirrors_setup

    @jax.block_until_ready
    def bench_fun() -> Array:
        return image_method(
            setup.from_vertices,
            setup.to_vertices,
            setup.mirror_vertices,
            setup.mirror_normals,
        )

    if not getattr(benchmark, "disabled", False):
        bench_fun()

    benchmark(bench_fun)


@pytest.mark.benchmark(group="fermat_method")
def test_fermat(
    large_random_planar_mirrors_setup: PlanarMirrorsSetup,
    benchmark: BenchmarkFixture,
) -> None:
    setup = large_random_planar_mirrors_setup

    @jax.block_until_ready
    def bench_fun() -> Array:
        return fermat_path_on_planar_mirrors(
            setup.from_vertices,
            setup.to_vertices,
            setup.mirror_vertices,
            setup.mirror_normals,
        )

    if not getattr(benchmark, "disabled", False):
        bench_fun()

    benchmark(bench_fun)


@pytest.mark.benchmark(group="ray_intersect_any_triangle")
def test_ray_intersect_any_triangle(
    bench_scene: Scene,
    benchmark: BenchmarkFixture,
    key: PRNGKeyArray,
) -> None:
    scene = random_scene(bench_scene, key=key)

    ray_origins = scene.transmitters
    num_rays = 10_000  # TODO: increase this number once the implementation is faster / uses less memory
    ray_directions = fibonacci_lattice(num_rays)

    @jax.block_until_ready
    def bench_fun() -> Array:
        return ray_intersect_any_triangle(
            ray_origins,
            ray_directions,
            scene.mesh.triangle_vertices,
            active_triangles=scene.mesh.mask,
        )

    if not getattr(benchmark, "disabled", False):
        bench_fun()

    benchmark(bench_fun)


@pytest.mark.benchmark(group="triangles_visible_from_vertex")
def test_transmitter_visibility(
    bench_scene: Scene,
    benchmark: BenchmarkFixture,
    key: PRNGKeyArray,
) -> None:
    scene = random_scene(bench_scene, key=key)

    @jax.block_until_ready
    def bench_fun() -> Array:
        return triangles_visible_from_vertex(
            scene.transmitters,
            scene.mesh.triangle_vertices,
            active_triangles=scene.mesh.mask,
            num_rays=10_000,  # TODO: increase this number once the implementation is faster / uses less memory
        )

    if not getattr(benchmark, "disabled", False):
        bench_fun()

    benchmark(bench_fun)


@pytest.mark.benchmark(group="first_triangle_hit_by_ray")
def test_first_triangle_hit_by_ray(
    bench_scene: Scene,
    benchmark: BenchmarkFixture,
    key: PRNGKeyArray,
) -> None:
    scene = random_scene(bench_scene, key=key)

    ray_origins = scene.transmitters
    num_rays = 10_000  # TODO: increase this number once the implementation is faster / uses less memory
    ray_directions = fibonacci_lattice(num_rays)

    @jax.block_until_ready
    def bench_fun() -> tuple[Array, Array]:
        return first_triangle_hit_by_ray(
            ray_origins,
            ray_directions,
            scene.mesh.triangle_vertices,
            active_triangles=scene.mesh.mask,
        )

    if not getattr(benchmark, "disabled", False):
        bench_fun()

    benchmark(bench_fun)


@pytest.mark.benchmark(group="trace_paths")
@pytest.mark.parametrize(
    "method",
    [
        pytest.param("exhaustive", id="exhaustive"),
        pytest.param("hybrid", id="hybrid"),
        pytest.param("sbr", id="sbr"),
    ],
)
@pytest.mark.parametrize(
    "disconnect_inactive_triangles",
    [pytest.param(False, id="no_disconnect"), pytest.param(True, id="disconnect")],
)
def test_trace_paths(
    method: Literal["exhaustive", "hybrid", "sbr"],
    disconnect_inactive_triangles: bool,
    bench_scene: Scene,
    benchmark: BenchmarkFixture,
    key: PRNGKeyArray,
) -> None:
    scene = random_scene(bench_scene.set_assume_quads(), key=key)

    if method == "hybrid" and not disconnect_inactive_triangles:
        pytest.skip("Triangles are always disconnected for 'hybrid' method.")
    if method == "sbr" and not disconnect_inactive_triangles:
        pytest.skip(
            "'sbr' method always disconnects inactive triangles, so this test is not applicable."
        )

    @jax.block_until_ready
    def bench_fun() -> Array:
        num_valid_paths = jnp.array(0, dtype=jnp.int32)
        for order in [
            0,
            1,
        ]:  # TODO: add higher orders once the implementation is faster / uses less memory
            if method == "hybrid":
                solver = HybridPathTracer(num_rays=10_000)
            elif method == "sbr":
                solver = SBRPathTracer(num_rays=10_000)
            else:
                solver = ExhaustivePathTracer(
                    disconnect_inactive_triangles=disconnect_inactive_triangles
                )

            paths = scene.trace_paths(
                order=order,
                solver=solver,
            )
            assert isinstance(paths, TracedPaths)
            num_valid_paths += paths.num_valid_paths
        return num_valid_paths

    if not getattr(benchmark, "disabled", False):
        bench_fun()

    benchmark(bench_fun)


@pytest.mark.benchmark(group="mesh_warp_queries")
def test_mesh_ray_intersect_any_triangle(
    bench_scene: Scene,
    benchmark: BenchmarkFixture,
    key: PRNGKeyArray,
) -> None:
    scene = random_scene(bench_scene, key=key)
    ray_origins = scene.transmitters
    ray_directions = fibonacci_lattice(10_000)

    def bench_fun() -> Bool[Array, " *batch"]:
        return jax.block_until_ready(
            scene.mesh.ray_intersect_any_triangle(ray_origins, ray_directions)
        )

    if not getattr(benchmark, "disabled", False):
        bench_fun()
    benchmark(bench_fun)


@pytest.mark.benchmark(group="mesh_warp_queries")
def test_mesh_first_triangle_hit_by_ray(
    bench_scene: Scene,
    benchmark: BenchmarkFixture,
    key: PRNGKeyArray,
) -> None:
    scene = random_scene(bench_scene, key=key)
    ray_origins = scene.transmitters
    ray_directions = fibonacci_lattice(10_000)

    def bench_fun() -> tuple[Int[Array, " *batch"], Float[Array, " *batch"]]:
        return jax.block_until_ready(
            scene.mesh.first_triangle_hit_by_ray(ray_origins, ray_directions)
        )

    if not getattr(benchmark, "disabled", False):
        bench_fun()
    benchmark(bench_fun)


@pytest.mark.benchmark(group="compute_received_fields")
def test_compute_received_fields(
    bench_scene: Scene,
    benchmark: BenchmarkFixture,
    key: PRNGKeyArray,
) -> None:
    scene = random_scene(bench_scene.set_assume_quads(), key=key)
    mat_names = tuple(
        m if m.startswith("itu_") else f"itu_{m.lower()}"
        for m in scene.mesh.material_names
    )
    scene = eqx.tree_at(
        lambda s: s.mesh,
        scene,
        dataclasses.replace(scene.mesh, material_names=mat_names),
    )
    paths = scene.trace_paths(order=1, solver=HybridPathTracer(num_rays=10_000))
    assert isinstance(paths, TracedPaths)

    def bench_fun() -> Complex[Array, " *batch"]:
        return jax.block_until_ready(compute_received_fields(paths, scene.mesh, 3.5e9))

    if not getattr(benchmark, "disabled", False):
        bench_fun()
    benchmark(bench_fun)
