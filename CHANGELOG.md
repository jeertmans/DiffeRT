# Changelog

> [!IMPORTANT]
>
> This file uses special syntax that is only rendered properly
> within the documentation, so we recommend reading the changelog
> [here](https://differt.readthedocs.io/latest/changelog.html).

<!-- start changelog-preamble -->

All notable changes to this project will be documented on this page.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html),
with one *slight* but **important** difference:

- before version `1.0.0`, an increment in the MINOR version number indicates possible breaking changes, and an increment in the PATCH version number indicates either a new feature or a bug fix (see the [v0.1.0 milestone](https://github.com/jeertmans/DiffeRT/milestone/1));
- after version `1.0.0`, this project follows standard semantic versioning (see the [v1.0.0 milestone](https://github.com/jeertmans/DiffeRT/milestone/2)).

<!-- end changelog-preamble -->

<!-- start changelog -->

(changelog-unreleased)=
## [Unreleased](https://github.com/jeertmans/DiffeRT/compare/v0.12.1...HEAD)

(changelog-unreleased-changed)=
### Changed

- Optimized {meth}`Scene.from_mitsuba<differt.geometry.Scene.from_mitsuba>` to O(S) single-pass concatenation, batched {func}`min_distance_between_cells<differt.geometry.min_distance_between_cells>` to O(N) memory, and eliminated per-path host syncs in {meth}`TracedPaths.split_by_order<differt.geometry.TracedPaths.split_by_order>` (by <gh-user:jeertmans>, in <gh-pr:604>).
- Decoupled the forward mirror-image scan in {func}`image_method<differt.geometry.image_method>` from receiver batch dimensions and removed redundant `num_rx` mirror broadcasts in path solvers (by <gh-user:jeertmans>, in <gh-pr:608>).
- Batched transmitter and receiver visibility queries into a single Warp BVH build in {class}`HybridPathTracer<differt.geometry.solvers.HybridPathTracer>` (by <gh-user:jeertmans>, in <gh-pr:609>).
- Compacted active interaction sites before graph construction, hoisted shared visibility/site graph creation across multi-order traces, and early-culled BVH occlusion rays for already-invalid path candidates (by <gh-user:jeertmans>, in <gh-pr:610>).

(changelog-unreleased-fixed)=
### Fixed

- Fixed vertex deduplication, opposite-winding orientation, flat-angle autodiff `NaN`s, and redundant connectivity host syncs in {attr}`Mesh.wedge_angles<differt.geometry.Mesh.wedge_angles>` and wedge diffraction geometry (by <gh-user:jeertmans>, in <gh-pr:598>).
- Fixed Warp CPU chunk slicing on high-core machines, deferred Warp initialization until first use, and added `float64` FFI casting with exact JVP differentiation for {meth}`Mesh.first_triangle_hit_by_ray<differt.geometry.Mesh.first_triangle_hit_by_ray>` (by <gh-user:jeertmans>, in <gh-pr:599>).
- Fixed parallel-ray checks in {func}`ray_intersect_triangle<differt.geometry.ray_intersect_triangle>`, batch-invariant closest-centroid tie-breaking in {func}`first_triangle_hit_by_ray<differt.geometry.first_triangle_hit_by_ray>`, multi-dimensional viewer batches in {func}`triangles_visible_from_vertex<differt.geometry.triangles_visible_from_vertex>`, and early-exit Warp ray-hit guards (by <gh-user:jeertmans>, in <gh-pr:600>).
- Fixed polar/interior blind spots and `reduce=True` output shape in {func}`viewing_frustum<differt.geometry.viewing_frustum>` (by <gh-user:jeertmans>, in <gh-pr:601>).
- Enforced quad-pair mask consistency across {class}`Mesh<differt.geometry.Mesh>` operations, fixed {meth}`Mesh.sample<differt.geometry.Mesh.sample>` and empty {attr}`Mesh.bounding_box<differt.geometry.Mesh.bounding_box>`, and made {meth}`Mesh.plane<differt.geometry.Mesh.plane>` JIT-safe for traced rotation angles (by <gh-user:jeertmans>, in <gh-pr:602>).
- Made {meth}`TracedPaths.mask_duplicate_objects<differt.geometry.TracedPaths.mask_duplicate_objects>` and {meth}`TracedPaths.group_by_objects<differt.geometry.TracedPaths.group_by_objects>` interaction-type-aware and validity-prioritized, replaced O(B^2) cell grouping with O(B log B) sorting, and switched {meth}`Scene.compute_tx_mlm<differt.geometry.Scene.compute_tx_mlm>` to a 2-bit sparse Bloom signature without host syncs (by <gh-user:jeertmans>, in <gh-pr:603>).
- Guarded parallel-mirror `NaN`s in {func}`image_method<differt.geometry.image_method>`, replaced additive smoothed occlusion with `.max` aggregation in {func}`ray_intersect_any_triangle<differt.geometry.ray_intersect_any_triangle>`, and excluded bounce endpoint triangles during smoothed path tracing (by <gh-user:jeertmans>, in <gh-pr:605>).
- Fixed diffraction edge mask indexing and placeholder preservation in {meth}`AbstractPathTracer.trace_path_candidates<differt.geometry.solvers.AbstractPathTracer.trace_path_candidates>`, honored `chunk_size` and masked padded rows when `pad_chunks=True`, and enforced `max_diffractions` in chunked candidate iterators (by <gh-user:jeertmans>, in <gh-pr:606>).
- Prioritized lower-order and hit-count-dominant candidates with a single `jnp.unique` pass and active-vertex frustum in {class}`SBRPathTracer<differt.geometry.solvers.SBRPathTracer>`, skipped the wasted final ray bounce in {meth}`AbstractPathLauncher.launch_paths<differt.geometry.solvers.AbstractPathLauncher.launch_paths>`, and clarified the `smoothing_factor` warning in {meth}`Scene.trace_paths<differt.geometry.Scene.trace_paths>` (by <gh-user:jeertmans>, in <gh-pr:607>).

(changelog-v0.12.1)=
## [0.12.1](https://github.com/jeertmans/DiffeRT/compare/v0.12.0...v0.12.1)

(changelog-v0.12.1-changed)=
### Changed

- Updated `sionna-rt` to official `v2.2.0` release on PyPI, removing the development Git dependency override (by <gh-user:jeertmans>, in <gh-pr:564>).

(changelog-v0.12.1-chore)=
### Chore

- Added Markdown & RestructuredText linters to pre-commit hooks (by <gh-user:jeertmans>, in <gh-pr:564>).
- Pinned `toml-sort==0.25.0` in pre-commit hooks to avoid formatting discrepancies across environments (by <gh-user:jeertmans>, in <gh-pr:564>).

(changelog-v0.12.1-fixed)=
### Fixed

- Fixed {attr}`Mesh.num_active_quads<differt.geometry.Mesh.num_active_quads>` to check that both triangles comprising each quad are active, rather than checking only the first triangle (by <gh-user:jeertmans>, in <gh-pr:564>).
- Fixed {meth}`TracedPaths.split_by_order<differt.geometry.TracedPaths.split_by_order>` returning unmasked paths when `by_interaction_type=True` and `masked=True` were passed on paths with at most one unique interaction signature (by <gh-user:jeertmans>, in <gh-pr:564>).
- Fixed silent downcasting of `complex128` inputs to `complex64` in {func}`fresnel_coefficients<differt.em.fresnel_coefficients>` when calculating the transmitted wave angle (by <gh-user:jeertmans>, in <gh-pr:564>).
- Fixed inverted `@overload` return type annotations in {func}`ray_intersect_triangle<differt.geometry.ray_intersect_triangle>` for smoothed and unsmoothed variants (by <gh-user:jeertmans>, in <gh-pr:564>).
- Fixed multiple typos in the documentation (by <gh-user:jeertmans>, in <gh-pr:564>).
- Suppressed native `Warp CUDA error 100` stderr output in notebook execution outputs when no CUDA device is present (by <gh-user:jeertmans>, in <gh-pr:564>).
- Fixed VisPy canvas widget displaying a blank/gray window in static Sphinx documentation by automatically rendering an offline snapshot into the HTML mime bundle (by <gh-user:jeertmans>, in <gh-pr:564>).
- Fixed {class}`AbstractPathTracer<differt.geometry.AbstractPathTracer>` validation for {attr}`InteractionType.TRANSMISSION<differt.em.InteractionType.TRANSMISSION>` bounces to require consecutive path vertices to lie on opposite sides of the transmissive surface, preventing spurious paths that overshoot to a surface and reverse direction (by <gh-user:jeertmans>, in <gh-pr:570>).

(changelog-v0.12.0)=
## [0.12.0](https://github.com/jeertmans/DiffeRT/compare/v0.11.0...v0.12.0)

(changelog-v0.12.0-added)=
### Added

- Added a `materials` keyword-only argument to {meth}`Scene.load_xml<differt.geometry.Scene.load_xml>`, which is populated in place with the ITU radio materials of the loaded Sionna-compatible XML scene, merging each material's per-shape overrides (currently, only `thickness`, read from a `<float name="thickness" value="..."/>` element) into the matching built-in ITU material. It defaults to the global {data}`materials<differt.em._material.materials>` mapping, so a scene's radio materials no longer need to be built by hand (by <gh-user:jeertmans>, in <gh-pr:537>).
- Added ergonomic aliases for {class}`InteractionType<differt.em.InteractionType>` members: {data}`SpecularReflection<differt.em.SpecularReflection>`, {data}`Diffraction<differt.em.Diffraction>`, {data}`Scattering<differt.em.Scattering>`, {data}`Transmission<differt.em.Transmission>`, and {data}`RIS<differt.em.RIS>` (by <gh-user:jeertmans>, in <gh-pr:537>).
- Key classes, functions, and interaction types ({class}`Scene<differt.geometry.Scene>`, {class}`Mesh<differt.geometry.Mesh>`, {class}`TracedPaths<differt.geometry.TracedPaths>`, {class}`LaunchedPaths<differt.geometry.LaunchedPaths>`, {class}`Material<differt.em._material.Material>`, {class}`InteractionType<differt.em.InteractionType>`, {data}`SpecularReflection<differt.em.SpecularReflection>`, {data}`Diffraction<differt.em.Diffraction>`, {data}`Scattering<differt.em.Scattering>`, {data}`Transmission<differt.em.Transmission>`, {data}`RIS<differt.em.RIS>`, {class}`WavefrontState<differt.em.WavefrontState>`, and {func}`propagate_wavefront<differt.em.propagate_wavefront>`) are now lazily re-exported directly from the top-level `differt` package (e.g., `differt.Scene`), fully documented in the {doc}`top-level package reference <reference/differt>`, without making `import differt` any more expensive, since the defining submodule is only imported on first access of one of these names (by <gh-user:jeertmans>, in <gh-pr:537>).
- **Breaking change**: {meth}`Scene.trace_paths<differt.geometry.Scene.trace_paths>`, {meth}`Scene.trace_fields<differt.geometry.Scene.trace_fields>`, and {meth}`AbstractPathTracer.generate_path_candidates<differt.geometry.AbstractPathTracer.generate_path_candidates>` now accept an `allowed_interactions` keyword argument (a `frozenset` of {class}`InteractionType<differt.em.InteractionType>`, e.g. `frozenset({SpecularReflection, Diffraction})`), replacing (and removing) the previous, effectively-unreachable `specular_reflection`/`diffuse_scattering` booleans. {class}`ExhaustivePathTracer<differt.geometry.ExhaustivePathTracer>`, {class}`HybridPathTracer<differt.geometry.HybridPathTracer>`, and {class}`SBRPathTracer<differt.geometry.SBRPathTracer>` can now generate and trace ``DIFFRACTION`` (via {func}`fermat_path_on_linear_objects<differt.geometry.fermat_path_on_linear_objects>`, mixing reflection/scattering planes and diffraction edges in one joint solve) and ``TRANSMISSION`` (which does not bend the ray: its position is spliced in afterward, as the intersection of the straight segment between its two nearest surrounding "real" vertices -- solved bends, or the transmitter/receiver -- with its transmissive face) bounces, in addition to today's ``REFLECTION``/``SCATTERING``. Defaults to reflection-only, matching prior behavior exactly (by <gh-user:jeertmans>, in <gh-pr:537>).
- Added {class}`WavefrontState<differt.em.WavefrontState>`, {class}`PathWavefront<differt.em.PathWavefront>`, and {func}`propagate_wavefront<differt.em.propagate_wavefront>` to support near-field wavefront curvature tracking and transport through free space, planar reflections, transmissions, and straight-edge diffractions. {class}`GeometricFieldSolver<differt.em.GeometricFieldSolver>` now supports astigmatic incident wavefronts with ``DIFFRACTION`` interactions via UTD astigmatic curvature formulas, lifting the prior runtime restriction. In addition, {class}`GeometricFieldSolver<differt.em.GeometricFieldSolver>` accepts custom pluggable interaction matrices via `interaction_matrices` (e.g., for custom RIS devices or user-defined interaction types) (by <gh-user:jeertmans>, in <gh-pr:537>).
- Added a per-call `wavefront_radii` keyword argument to {func}`compute_received_fields<differt.em.compute_received_fields>`, {meth}`GeometricFieldSolver.compute_fields<differt.em.GeometricFieldSolver.compute_fields>`, and {meth}`GeometricFieldSolver.spreading_factor<differt.em.GeometricFieldSolver.spreading_factor>`, letting the incident wavefront be overridden for a single call, even when a pre-built solver instance is passed (the one exception to `solver_kwargs` otherwise being disallowed together with a solver instance) (by <gh-user:jeertmans>, in <gh-pr:537>).
- Added an integration test suite ({file}`differt/tests/integration/test_against_mcnamara_utd_book.py`) validating geometrical optics reflection and uniform theory of diffraction (UTD) formulas against 40 canonical equations from D. A. McNamara et al. (1990) *Introduction to the Uniform Geometrical Theory of Diffraction*, covering ray-fixed polarization, PEC reflection dyadics, line source reflection, principal wavefront curvatures, Keller's law of edge diffraction, edge-fixed coordinate systems, transition functions, astigmatic distance parameters, and caustic spreading factors (by <gh-user:jeertmans>, in <gh-pr:537>).
- Added a `max_diffractions` parameter to {class}`ExhaustivePathTracer<differt.geometry.ExhaustivePathTracer>`, {class}`HybridPathTracer<differt.geometry.HybridPathTracer>`, and {class}`SBRPathTracer<differt.geometry.SBRPathTracer>` to cap the maximum number of diffraction interactions in generated path candidates, avoiding combinatorial explosion when generating multi-order candidates with diffraction enabled (by <gh-user:jeertmans>, in <gh-pr:537>).
- Added `interaction_types` and `use_image_method` parameters to {func}`fermat_path_on_linear_objects<differt.geometry.fermat_path_on_linear_objects>`, forwarding interaction classifications to `fpt_jax.trace_rays` to inline the image method for planar specular reflections and accelerate Fermat edge-diffraction path solving. `interaction_types` now accepts {class}`InteractionType<differt.em.InteractionType>` members directly (raising via {func}`equinox.error_if` on unsupported ones) and is inferred automatically when left unset. Also added `max_steps`/`rtol`/`atol` to opt into `fpt_jax.trace_rays`'s adaptive while-loop solver, and raised the default `steps` from 10 to 15 for a safer millimeter-accuracy margin (by <gh-user:jeertmans>, in <gh-pr:537>).
- Added integration tests ({file}`differt/tests/integration/test_against_sionna_rt.py`) validating pure diffraction and mixed reflection-diffraction paths against Sionna RT on `simple_street_canyon` (by <gh-user:jeertmans>, in <gh-pr:537>).
- Added {meth}`TracedPaths.split_by_order<differt.geometry.TracedPaths.split_by_order>` to partition a multi-order {class}`TracedPaths<differt.geometry.TracedPaths>` instance into separate instances by interaction order and interaction signature, and updated {meth}`TracedPaths.plot<differt.geometry.TracedPaths.plot>` to automatically render distinct colors per interaction group by default (by <gh-user:jeertmans>, in <gh-pr:537>).

(changelog-v0.12.0-chore)=
### Chore

- Removed the cache mechanism for {class}`warp.Mesh` objects, as it proved to offer little to no performance benefit, both on CPU and GPU platforms, at the cost of code complexity. Moreover, it seems impossible to define an efficient cache key that will work with the various JAX transforms. This change may incur some small performance regression, especially on the CPU, but those will hopefully be improved in the future once Warp properly supports automatic code vectorization and multithreading on the CPU (by <gh-user:jeertmans>, in <gh-pr:537>).
- Reorganized integration tests into the {file}`differt/tests/integration/` subfolder, splitting `test_integration.py` into {file}`differt/tests/integration/test_against_sionna_rt.py` and {file}`differt/tests/integration/test_against_open3d.py` to use module-level `pytest.importorskip` checks (by <gh-user:jeertmans>, in <gh-pr:537>).
- Pinned `fpt-jax` to its official `0.2.0` PyPI release, removing the development-only Git dependency override used while `0.2.0` was unreleased (by <gh-user:jeertmans>, in <gh-pr:537>).
- Continued migrating {func}`deepmimo.export<differt.plugins.deepmimo.export>` onto the shared {class}`GeometricFieldSolver<differt.em.GeometricFieldSolver>`/`compute_received_fields`/`compute_cir` pipeline, replacing its remaining hand-rolled spherical-basis/slab-reflection implementation; its public signature and output are unchanged (by <gh-user:jeertmans>, in <gh-pr:537>).

(changelog-v0.12.0-fixed)=
### Fixed

- Fixed the `differt_core.geometry.Scene.mesh` type stub, which incorrectly declared `list[TriangleMesh]` instead of a single {class}`Mesh<differt_core.geometry.Mesh>` (by <gh-user:jeertmans>, in <gh-pr:537>).
- Fixed `differt_core`'s ITU radio material XML parser, which always silently dropped the `<float name="thickness" value="..."/>` element (`Material.thickness` was always `None`, even when explicitly set in the scene file). Now that thickness is actually parsed, {meth}`Scene.load_xml<differt.geometry.Scene.load_xml>` also keys two same-named ITU materials by their raw XML id, instead of merging them under one shared name, whenever they disagree on thickness (by <gh-user:jeertmans>, in <gh-pr:537>).
- Fixed a long-standing bug in `differt_core.geometry.Mesh.append` (used internally by {meth}`Scene.load_xml<differt.geometry.Scene.load_xml>`) that silently dropped the material name of the very first shape appended into an empty mesh, mislabeling its faces with whatever material the *second* appended shape happened to have; every other shape was assigned correctly. This affected every multi-object scene ever loaded via {meth}`Scene.load_xml<differt.geometry.Scene.load_xml>` (by <gh-user:jeertmans>, in <gh-pr:537>).
- Fixed a jaxtyping/beartype type-check failure in {class}`TracedPaths<differt.geometry.TracedPaths>`/{class}`LaunchedPaths<differt.geometry.LaunchedPaths>`'s `reshape`/`squeeze` methods, whose shared internal helpers incorrectly annotated the pre- and post-reshape/squeeze batch shapes with the same jaxtyping dimension name, even though these methods change that shape by design (by <gh-user:jeertmans>, in <gh-pr:537>).
- Fixed the UTD distance parameter $L$ calculation in {meth}`GeometricFieldSolver.diffraction_matrix<differt.em.GeometricFieldSolver.diffraction_matrix>` and {func}`L_i<differt.em.L_i>`, which divided directly by the edge-fixed radius of curvature $\rho_e^i$ and could produce `NaN` (including under reverse-mode automatic differentiation) at that limit; both now go through a safe, curvature-reciprocal-based formulation adhering to McNamara et al. (1990) Chapter 6 (by <gh-user:jeertmans>, in <gh-pr:537>).
- Fixed {class}`HybridPathTracer<differt.geometry.HybridPathTracer>` and {class}`ExhaustivePathTracer<differt.geometry.ExhaustivePathTracer>` chunk candidate iterators crashing with ``ValueError: __len__() should return >= 0`` when the number of chunks is not known ahead of time, by returning an unsized iterator and allowing {class}`SizedIterator<differt.geometry.SizedIterator>` to represent iterators of unknown length without failing length hint checks (by <gh-user:jeertmans>, in <gh-pr:537>).
- Fixed `pad_chunks` being silently ignored on {class}`HybridPathTracer<differt.geometry.HybridPathTracer>` (and, by inheritance, {class}`SBRPathTracer<differt.geometry.SBRPathTracer>`) when chunking path candidates; it now actually zero-pads the last chunk up to `chunk_size`, matching {class}`ExhaustivePathTracer<differt.geometry.ExhaustivePathTracer>`'s existing behavior (by <gh-user:jeertmans>, in <gh-pr:537>).

(changelog-v0.12.0-removed)=
### Removed

- **Breaking change**: Removed the deprecated `differt.rt` and `differt.scene` modules, which had been kept since v0.10.0 as backwards-compatible re-exports of {mod}`differt.geometry`; import the corresponding names from {mod}`differt.geometry` directly instead (by <gh-user:jeertmans>, in <gh-pr:537>).
- **Breaking change**: Removed the deprecated `TriangleMesh` alias for {class}`Mesh<differt.geometry.Mesh>` (and its `differt_core.geometry` counterpart), which had been kept since v0.10.0 for backwards compatibility (by <gh-user:jeertmans>, in <gh-pr:537>).
- **Breaking change**: Removed the deprecated `TriangleScene` alias for {class}`Scene<differt.geometry.Scene>` (and its `differt_core.geometry` counterpart), which had been kept since v0.10.0 for backwards compatibility (by <gh-user:jeertmans>, in <gh-pr:537>).
- **Breaking change**: Removed the deprecated `Paths` and `SBRPaths` aliases for {class}`TracedPaths<differt.geometry.TracedPaths>` and {class}`LaunchedPaths<differt.geometry.LaunchedPaths>`, respectively, which had been kept since v0.10.0 for backwards compatibility (by <gh-user:jeertmans>, in <gh-pr:537>).
- **Breaking change**: Removed the deprecated `Scene.compute_paths` method, which had been kept since v0.10.0; use {meth}`Scene.trace_paths<differt.geometry.Scene.trace_paths>` or {meth}`Scene.launch_paths<differt.geometry.Scene.launch_paths>` instead (by <gh-user:jeertmans>, in <gh-pr:537>).
- **Breaking change**: Removed the `differt.em.transition_matrices` module-level alias for {func}`transition_matrix<differt.em.transition_matrix>`; use {func}`transition_matrix<differt.em.transition_matrix>` directly instead (by <gh-user:jeertmans>, in <gh-pr:537>).

(changelog-v0.11.0)=
## [0.11.0](https://github.com/jeertmans/DiffeRT/compare/v0.10.0...v0.11.0)

(changelog-v0.11.0-added)=
### Added

- Added an automatically generated ITU radio materials summary table in Sphinx documentation using a custom Sphinx extension and directive `.. itu-materials-table::` (by <gh-user:jeertmans>, in <gh-pr:504>).
- Added {class}`SBRPathTracer<differt.geometry.SBRPathTracer>`, a path tracer that *discovers* path candidates with a bounded, shooting-and-bouncing-rays (SBR) population instead of enumerating a (possibly visibility-pruned) complete graph, before solving them exactly with the same image-method solver used by {class}`ExhaustivePathTracer<differt.geometry.ExhaustivePathTracer>` and {class}`HybridPathTracer<differt.geometry.HybridPathTracer>`. Unlike those two, its candidate generation cost is bounded by `num_rays` and `max_num_candidates`, and does not grow combinatorially with the interaction order or the number of primitives in the scene, at the cost of no longer being exhaustive. Available via `solver="sbr"` in {meth}`Scene.trace_paths()<differt.geometry.Scene.trace_paths>`, and is now the default solver there, see the **Breaking change** entry below (by <gh-user:jeertmans>, in <gh-pr:529>).
- Added support for combining path candidates of different orders in a single call, by passing a sequence of orders — a list, a {class}`range`, or a `slice` with a defined `stop` (e.g., `order=[0, 1, 2]` or, equivalently, `order=range(0, 3)`) — to {meth}`AbstractPathTracer.generate_path_candidates()<differt.geometry.AbstractPathTracer.generate_path_candidates>`, {meth}`AbstractPathTracer.trace_paths()<differt.geometry.AbstractPathTracer.trace_paths>`, and {meth}`Scene.trace_paths()<differt.geometry.Scene.trace_paths>`. For {class}`ExhaustivePathTracer<differt.geometry.ExhaustivePathTracer>` and {class}`HybridPathTracer<differt.geometry.HybridPathTracer>`, candidates are generated independently for each order and directly combined into a single array of the correct, known-ahead-of-time size, with lower-order candidates padded with `-1` placeholders up to the maximum requested order; the combined array is then solved in a single call. Not currently compatible with a solver's `chunk_size` (by <gh-user:jeertmans>, in <gh-pr:529>).
- Every Warp kernel launch in the library (ray/triangle intersection, first-hit queries, visibility queries, {meth}`Scene.compute_tx_mlm()<differt.geometry.Scene.compute_tx_mlm>`, and {class}`SBRPathTracer<differt.geometry.SBRPathTracer>` candidate discovery) now automatically splits its work across CPU threads when running on a `"cpu"` Warp device, instead of running single-threaded. A single `wp.launch` call only ever uses one CPU core (see <ext-gh-issue:NVIDIA/warp#224>); this change manually dispatches the launch across multiple concurrent, disjoint-slice `wp.launch` calls instead. This is purely an internal performance change, with no effect on GPU execution or on any public API (by <gh-user:jeertmans>, in <gh-pr:529>).
- Added {func}`check_path_candidates<differt.geometry.check_path_candidates>`, which validates that `-1` placeholder values (marking an inactive/padded interaction, e.g., when combining path candidates of different orders) only ever appear as a trailing suffix of a path candidate. It is automatically called on every array of path candidates passed to {meth}`AbstractPathTracer.trace_path_candidates()<differt.geometry.AbstractPathTracer.trace_path_candidates>` (by <gh-user:jeertmans>, in <gh-pr:529>).
- {meth}`AbstractPathTracer.trace_path_candidates()<differt.geometry.AbstractPathTracer.trace_path_candidates>` (and the {class}`ExhaustivePathTracer<differt.geometry.ExhaustivePathTracer>`/{class}`HybridPathTracer<differt.geometry.HybridPathTracer>`/{class}`SBRPathTracer<differt.geometry.SBRPathTracer>` image-method solving it shares) now correctly supports path candidates padded with `-1` placeholders: a padded interaction resolves to the receiver's own position, reached right after the candidate's last genuine interaction, instead of being silently mistraced. This also applies to user-supplied path candidates passed via {meth}`Scene.trace_paths(path_candidates=...)<differt.geometry.Scene.trace_paths>`, which now correctly preserves `-1` placeholders (instead of rounding them down to `-2`) on {attr}`Mesh.assume_quads<differt.geometry.Mesh.assume_quads>` meshes, and reports them as inactive (`-1`), not specular (`0`), in the resulting `interaction_types` (by <gh-user:jeertmans>, in <gh-pr:529>).
- Added an extensible EM field-solver architecture ({class}`AbstractFieldSolver<differt.em.AbstractFieldSolver>`, {class}`GeometricFieldSolver<differt.em.GeometricFieldSolver>`) and high-level pipeline utilities ({class}`TracedFields<differt.em.TracedFields>`, {func}`compute_received_fields<differt.em.compute_received_fields>`, {func}`compute_received_power<differt.em.compute_received_power>`, {func}`compute_cir<differt.em.compute_cir>`), integrated with {meth}`Scene.trace_fields<differt.geometry.Scene.trace_fields>` and {meth}`TracedPaths.to_fields<differt.geometry.TracedPaths.to_fields>`, supporting reflection, transmission (slab model), UTD edge diffraction, and diffuse scattering (Lambertian, directive, and backscattering patterns) (by <gh-user:jeertmans>, in <gh-pr:460>).
- Added customizable incident wavefront curvature (`tx_wavefront_radii` for planar, spherical, or astigmatic wavefronts), {meth}`AbstractAntenna.wavefront_radii<differt.em.AbstractAntenna.wavefront_radii>`, {class}`AbstractFarFieldAntenna<differt.em.AbstractFarFieldAntenna>`, and automatic operating frequency derivation from antennas (by <gh-user:jeertmans>, in <gh-pr:460>).
- Added a dedicated tutorial on EM field fundamentals ({doc}`EM Fields' ABC <notebooks/em_fields_abc>`) and streamlined the {doc}`Quickstart tutorial <notebooks/quickstart>` (by <gh-user:jeertmans>, in <gh-pr:460>).

(changelog-v0.11.0-changed)=
### Changed

- All file reader methods now support {class}`os.PathLike[str]<os.PathLike>` in addition to {class}`str` input types (by <gh-user:jeertmans>, in <gh-pr:517>).
- **Breaking change**: The {func}`get_sionna_scene<differt.geometry.get_sionna_scene>` function now returns a {class}`pathlib.Path`, instead of a {class}`str` (by <gh-user:jeertmans>, in <gh-pr:517>).
- Updated built-in ITU radio materials list in ``materials`` to **Recommendation ITU-R P.2040-4** (09/2025), including updated electrical parameters ($a, b, c, d, \text{frequency range}$) and default Sionna-RT RGB color mappings (by <gh-user:jeertmans>, in <gh-pr:504>).
- Improved {class}`Material<differt.em._material.Material>` and ``materials`` string representations (`__repr__`) to display clean summaries with registered aliases instead of internal JIT function pointers (by <gh-user:jeertmans>, in <gh-pr:504>).
- All file reader methods now support {class}`os.PathLike[str]<os.PathLike>` in addition to {class}`str` input types (by <gh-user:jeertmans>, in <gh-pr:517>).
- **Breaking change**: The default `solver` of {meth}`Scene.trace_paths()<differt.geometry.Scene.trace_paths>` changed from `"exhaustive"` to `"sbr"` (i.e., {class}`SBRPathTracer<differt.geometry.SBRPathTracer>`). Calling `trace_paths` without an explicit `solver` now scales much better with scene size and interaction order, but is **no longer guaranteed to find every valid path**; pass `solver="exhaustive"` (or `"hybrid"`) explicitly to restore the previous, deterministic-and-exhaustive behavior. As part of this change, a solver is also no longer required to be given an `order` when `path_candidates` is provided explicitly, even for {class}`HybridPathTracer<differt.geometry.HybridPathTracer>`-family solvers (by <gh-user:jeertmans>, in <gh-pr:529>).
- Refactored {func}`deepmimo.export<differt.plugins.deepmimo.export>` to leverage the new unified JAX-compatible `compute_received_fields` pipeline, reducing duplicate code and improving consistency (by <gh-user:jeertmans>, in <gh-pr:460>).
- Removed the broken, unimplemented `differt.em.transition_matrix` stub, superseded by {meth}`GeometricFieldSolver.transition_matrices<differt.em.GeometricFieldSolver.transition_matrices>` (by <gh-user:jeertmans>, in <gh-pr:460>).

(changelog-v0.11.0-fixed)=
### Fixed

- Passing a negative `order` (or a sequence/`range`/`slice` containing one) to a path solver's `generate_path_candidates()`, `trace_paths()`, or {meth}`Scene.trace_paths()<differt.geometry.Scene.trace_paths>` now raises a `ValueError` immediately, instead of silently producing meaningless results (by <gh-user:jeertmans>, in <gh-pr:529>).
- Fixed a crash (`CUDA_ERROR_NOT_SUPPORTED: Failed to create a child graph node`) affecting every Warp-accelerated method (used by all path tracers, {meth}`Mesh.first_triangle_hit_by_ray()<differt.geometry.Mesh.first_triangle_hit_by_ray>`, {meth}`Mesh.ray_intersect_any_triangle()<differt.geometry.Mesh.ray_intersect_any_triangle>`, {meth}`Mesh.triangles_visible_from_vertex()<differt.geometry.Mesh.triangles_visible_from_vertex>`, and {meth}`Scene.compute_tx_mlm()<differt.geometry.Scene.compute_tx_mlm>`) when running on a GPU under some virtualized CUDA setups (e.g., WSL2), where these environments don't support nesting a Warp kernel launch as a "child" node inside a CUDA graph that JAX/XLA builds around the surrounding compiled computation. Every `wp.jax_callable` call now explicitly opts out of that graph capture (`graph_mode=warp.JaxCallableGraphMode.NONE`), which has no effect on CPU execution and, if anything, measurably speeds up GPU execution too (by <gh-user:jeertmans>, in <gh-pr:529>).
- Fixed a Warp mesh cache collision issue where reusing Python object memory addresses (`id(mesh)`) could cause {class}`SBRPathTracer<differt.geometry.SBRPathTracer>` or {class}`Mesh<differt.geometry.Mesh>` ray-query methods to hit stale cached meshes with different vertices or masks (by <gh-user:jeertmans>, in <gh-pr:529>).
- Fixed {class}`SBRPathTracer<differt.geometry.SBRPathTracer>` candidate generation padding up to `max_num_candidates` with placeholder `-1` rows, which caused huge memory allocations and (especially) spurious duplicate line-of-sight paths downstream, and updated multi-order generation to extract genuine trajectory prefixes at each requested bounce order matching reference Sionna RT behavior (by <gh-user:jeertmans>, in <gh-pr:460>).

(changelog-v0.10.0)=
## [0.10.0](https://github.com/jeertmans/DiffeRT/compare/v0.9.1...v0.10.0)

(changelog-v0.10.0-added)=
### Added

- Added path solver configuration classes ({class}`ExhaustivePathTracer<differt.geometry.ExhaustivePathTracer>`, {class}`HybridPathTracer<differt.geometry.HybridPathTracer>`, and {class}`SBRPathLauncher<differt.geometry.SBRPathLauncher>`) to configure path tracing algorithms (by <gh-user:jeertmans>, in <gh-pr:491>).
- Added {meth}`TriangleScene.trace_paths<differt.geometry.Scene.trace_paths>` (returning {class}`TracedPaths<differt.geometry.TracedPaths>`) and {meth}`TriangleScene.launch_paths<differt.geometry.Scene.launch_paths>` (returning {class}`LaunchedPaths<differt.geometry.LaunchedPaths>`) as distinct high-level path tracing routines (by <gh-user:jeertmans>, in <gh-pr:491>).
- Added support for passing solver parameters directly as keyword arguments to {meth}`TriangleScene.trace_paths<differt.geometry.Scene.trace_paths>` and {meth}`TriangleScene.launch_paths<differt.geometry.Scene.launch_paths>` (by <gh-user:jeertmans>, in <gh-pr:491>).

(changelog-v0.10.0-changed)=
### Changed

- **Breaking change**: Renamed multiple functions and methods across the codebase from plural to singular form to improve API consistency and better align with JAX broadcasting semantics:
  - **Ray tracing (`differt.rt`):**
    - Renamed `rays_intersect_any_triangle` to {func}`ray_intersect_any_triangle<differt.geometry.ray_intersect_any_triangle>`
    - Renamed `first_triangles_hit_by_rays` to {func}`first_triangle_hit_by_ray<differt.geometry.first_triangle_hit_by_ray>`
    - Renamed `triangles_visible_from_vertices` to {func}`triangles_visible_from_vertex<differt.geometry.triangles_visible_from_vertex>`
    - Renamed `rays_intersect_triangles` to {func}`ray_intersect_triangle<differt.geometry.ray_intersect_triangle>`
    - Renamed `consecutive_vertices_are_on_same_side_of_mirrors` to {func}`consecutive_vertices_are_on_same_side_of_mirror<differt.geometry.consecutive_vertices_are_on_same_side_of_mirror>`
    - Renamed `image_of_vertices_with_respect_to_mirrors` to {func}`image_of_vertex_with_respect_to_mirror<differt.geometry.image_of_vertex_with_respect_to_mirror>`
    - Renamed `intersection_of_rays_with_planes` to {func}`intersection_of_ray_with_plane<differt.geometry.intersection_of_ray_with_plane>`
  - **Geometry (`differt.geometry`):**
    - Renamed `TriangleMesh.rays_intersect_any_triangle` to {meth}`TriangleMesh.ray_intersect_any_triangle<differt.geometry.Mesh.ray_intersect_any_triangle>`
    - Renamed `TriangleMesh.first_triangles_hit_by_rays` to {meth}`TriangleMesh.first_triangle_hit_by_ray<differt.geometry.Mesh.first_triangle_hit_by_ray>`
    - Renamed `TriangleMesh.triangles_visible_from_vertices` to {meth}`TriangleMesh.triangles_visible_from_vertex<differt.geometry.Mesh.triangles_visible_from_vertex>`
    - Renamed `triangles_contain_vertices_assuming_inside_same_plane` to {func}`triangle_contains_vertex_assuming_inside_same_plane<differt.geometry.triangle_contains_vertex_assuming_inside_same_plane>`
    - Renamed `perpendicular_vectors` to {func}`perpendicular_vector<differt.geometry.perpendicular_vector>`
    - Renamed `path_lengths` to {func}`path_length<differt.geometry.path_length>`
    - Renamed `assemble_paths` to {func}`assemble_path<differt.geometry.assemble_path>`
  - **Electromagnetics (`differt.em`):**
    - Renamed `refractive_indices` to {func}`refractive_index<differt.em.refractive_index>`
    - Renamed `lengths_to_delays` to {func}`length_to_delay<differt.em.length_to_delay>`
    - Renamed `path_delays` to {func}`path_delay<differt.em.path_delay>`
    - Renamed `transition_matrices` to `transition_matrix`
  - Additionally, parameter names in these functions and their docstrings were renamed from plural to singular forms (e.g., `vertices` -> `vertex`, `from_vertices` -> `from_vertex`, etc.) to match the new convention (by <gh-user:jeertmans>, in <gh-pr:478>).
- **Breaking change**: Refactored the monolithic `TriangleScene.compute_paths` method into two distinct methods (`trace_paths` for exact tracing and `launch_paths` for ray launching) and marked `compute_paths` as deprecated (by <gh-user:jeertmans>, in <gh-pr:491>).
- **Breaking change**: Renamed `Paths` to {class}`TracedPaths<differt.geometry.TracedPaths>` and `SBRPaths` to {class}`LaunchedPaths<differt.geometry.LaunchedPaths>`, separating them structurally to avoid inheritance dependencies. Added backwards-compatible aliases and properties (by <gh-user:jeertmans>, in <gh-pr:491>).
- **Breaking change**: Mask and intersection type arrays of path classes are no longer optional (by <gh-user:jeertmans>, in <gh-pr:491>).
- **Breaking change**: Renamed `TriangleMesh` to {class}`Mesh<differt.geometry.Mesh>` and `TriangleScene` to {class}`Scene<differt.geometry.Scene>` across the codebase. Deprecated aliases are provided for backwards compatibility, raising a `DeprecationWarning` when used (by <gh-user:jeertmans>, in <gh-issue:496>).
- **Breaking change**: Merged `differt.rt` and `differt.scene` into `differt.geometry`. Deprecated aliases are provided for backwards compatibility, raising a `DeprecationWarning` when used (by <gh-user:jeertmans>, in <gh-pr:498>).

(changelog-v0.10.0-fixed)=
### Fixed

- Fixed possible use-after-free errors (segmentation faults) when reusing cached Warp meshes by cloning vertex and index buffers (by <gh-user:jeertmans>, in <gh-pr:513>).

(changelog-v0.10.0-chore)=
### Chore

- Removed tests that asserted `TypeError` coming from external runtime type-checkers (`jaxtyping` / `beartype`) and simplified affected tests to focus on the actual function behavior. This reduces test noise while preserving coverage for functionality (by <gh-user:jeertmans>, in <gh-pr:490>).
- Changed pre-commit tool from `pre-commit` to `prek` (by <gh-user:jeertmans>).
- Bumped minimum required `warp-lang` version to `1.16.0` and simplified Warp-JAX interop by calling `warp.jax_callable` directly on both CPU and CUDA, removing the separate `jax.pure_callback`-based CPU implementation that Warp's new native CPU support makes unnecessary (by <gh-user:jeertmans>, in <gh-pr:513>).

(changelog-v0.9.1)=
## [0.9.1](https://github.com/jeertmans/DiffeRT/compare/v0.9.0...v0.9.1)

(changelog-v0.9.1-added)=
### Added

- Added Warp-accelerated {meth}`TriangleScene.compute_tx_mlm<differt.geometry.Scene.compute_tx_mlm>` method to compute the Multipath Lifetime Map (MLM) from transmitter locations using a shooting and bouncing ray (SBR) approach, providing a much faster and lower-memory alternative to the exhaustive ray tracing approach (by <gh-user:jeertmans>, in <gh-pr:483>).

(changelog-v0.9.1-fixed)=
### Fixed

- Fixed documentation and type annotations for {func}`draw_image<differt.plotting.draw_image>` (by <gh-user:jeertmans>, in <gh-pr:484>).
- Fixed Plotly implementation of {func}`draw_image<differt.plotting.draw_image>` to support RGB(A) data (by <gh-user:jeertmans>, in <gh-pr:484>).
- Fixed a bug in {func}`fibonacci_lattice<differt.geometry.fibonacci_lattice>` when viewing frustum was provided and, in some cases, the sampled rays were not uniformly distributed within that viewing frustum (by <gh-user:jeertmans>, in <gh-pr:483>).
- Fixed {func}`fibonacci_lattice<differt.geometry.fibonacci_lattice>`'s azimuthal angle calculation at large `n` that was previously causing hatching artifacts (i.e., precision was insufficient to represent the small changes in angle) (by <gh-user:jeertmans>, in <gh-pr:483>).

(changelog-v0.9.0)=
## [0.9.0](https://github.com/jeertmans/DiffeRT/compare/v0.8.2...v0.9.0)

(changelog-v0.9.0-added)=
### Added

- Added {meth}`TriangleMesh.dedup_vertices<differt.geometry.Mesh.dedup_vertices>` method to only renumber triangles to refer to the first occurrence of each unique vertex coordinate, thus preserving the original vertices and their ordering (by <gh-user:jeertmans>, in <gh-pr:463>).
- Added {meth}`TriangleMesh.drop_unused_vertices<differt.geometry.Mesh.drop_unused_vertices>` method to remove vertices that are not referenced by any triangle (by <gh-user:jeertmans>, in <gh-pr:463>).
- Added diffraction edge detection properties (`diffraction_edges_mask`, `diffraction_edges`, `wedge_angles`, `wedge_parameters`) on {class}`TriangleMesh<differt.geometry.Mesh>` to support edge adjacency, quad diagonal exclusion, non-manifold edge warnings, and convex/concave/knife-edge wedge angle classification (by <gh-user:jeertmans>, in <gh-pr:463>).
- Added Warp-accelerated methods on {class}`TriangleMesh<differt.geometry.Mesh>` to significantly improve performance of ray-triangle intersections, first hit search, and visibility checks when smoothing is disabled (by <gh-user:jeertmans>, in <gh-pr:467>).

(changelog-v0.9.0-changed)=
### Changed

- Removed warning message in {meth}`TriangleMesh.keep_all_within<differt.geometry.Mesh.keep_all_within>` and {meth}`TriangleMesh.keep_any_within<differt.geometry.Mesh.keep_any_within>` when `preserve_objects=True` is used, as the feature is fully supported and the previous warning introduced in <gh-pr:452> was unnecessary since the unexpected filtering was caused by merged mesh geometries in scene files rather than the function implementation (by <gh-user:jeertmans>, in <gh-pr:456>).
- Updated {meth}`TriangleMesh.drop_duplicates<differt.geometry.Mesh.drop_duplicates>` to call both {meth}`TriangleMesh.dedup_vertices<differt.geometry.Mesh.dedup_vertices>` and {meth}`TriangleMesh.drop_unused_vertices<differt.geometry.Mesh.drop_unused_vertices>` in sequence (by <gh-user:jeertmans>, in <gh-pr:463>).
- Documented TPU compatibility limitations due to NVIDIA Warp integration: Warp-accelerated methods on {class}`TriangleMesh<differt.geometry.Mesh>` and {class}`TriangleScene<differt.geometry.Scene>` do not support TPUs. Added warning notes across the codebase, updated JAX/TPU references in the documentation, and created a dedicated "Note on TPUs" documentation page detailing JAX/TPU alternatives (by <gh-user:jeertmans>, in <gh-pr:467>).

(changelog-v0.9.0-fixed)=
### Fixed

- Updated the `polarization` parameter in {func}`deepmimo.export<differt.plugins.deepmimo.export>` to accept a tuple of `(tx_polarization, rx_polarization)` to specify different transmitter and receiver polarizations independently (by <gh-user:jeertmans>, in <gh-pr:455>).
- Fixed power and phase calculation discrepancies in {func}`deepmimo.export<differt.plugins.deepmimo.export>` compared to Sionna RT by fixing a bug where the `radio_materials` parameter was ignored, incorporating finite-slab double-boundary formulas for ITU materials with finite thickness, correcting the receiver polarization projection in tests, and using a fully vectorized transition matrix calculation (by <gh-user:jeertmans>, in <gh-pr:455>).
- Fixed a bug in `_keep_within` (used by `keep_all_within` and `keep_any_within`) where the calculation of the active triangles count per object counted all triangles instead of active ones when checking if an object was fully kept/removed (by <gh-user:jeertmans>, in <gh-pr:456>).

(changelog-v0.9.0-removed)=
### Removed

- Temporarily dropped support for free-threaded Python (i.e., `3.13t` and `3.14t`). The main dependency, [NVIDIA Warp](https://github.com/NVIDIA/warp), does not support free-threaded Python builds at this time (by <gh-user:jeertmans>, in <gh-pr:467>).

(changelog-v0.8.2)=
## [0.8.2](https://github.com/jeertmans/DiffeRT/compare/v0.8.1...v0.8.2)

(changelog-v0.8.2-added)=
### Added

- Improved Sionna-compatible XML scene parser to support top-level `<bsdf type="diffuse">` materials in addition to nested structures, enabling support for OSM buildings and other XML formats (by <gh-user:jeertmans>, in <gh-pr:444>).
- Added fallback to black color `[0.0, 0.0, 0.0]` when material `<rgb>` elements are missing, with appropriate warnings logged (by <gh-user:jeertmans>, in <gh-pr:444>).
- Added the {meth}`TriangleMesh.clip<differt.geometry.Mesh.clip>`, {meth}`TriangleMesh.keep_all_within<differt.geometry.Mesh.keep_all_within>`, and {meth}`TriangleMesh.keep_any_within<differt.geometry.Mesh.keep_any_within>` methods to support clipping and filtering triangle meshes by axis-aligned bounds (by <gh-user:jeertmans>, in <gh-pr:445>).
- Added the {meth}`TriangleMesh.center<differt.geometry.Mesh.center>` and {meth}`TriangleMesh.add_ground<differt.geometry.Mesh.add_ground>` methods to support centering and adding a ground plane to the mesh, especially for when the ground plane is removed by any of the filtering methods (by <gh-user:jeertmans>, in <gh-pr:452>).

(changelog-v0.8.2-changed)=
### Changed

- Added warning message to {meth}`TriangleMesh.keep_all_within<differt.geometry.Mesh.keep_all_within>` and {meth}`TriangleMesh.keep_any_within<differt.geometry.Mesh.keep_any_within>` methods when `preserve_objects=True` is used, as it is not fully supported yet (by <gh-user:jeertmans>, in <gh-pr:452>).

(changelog-v0.8.2-chore)=
### Chore

- Added tests for the improved Sionna-compatible XML scene parser using OSM building data, ensuring correct parsing of materials and colors (by <gh-user:jeertmans>, in <gh-pr:444>).

(changelog-v0.8.2-fixed)=
### Fixed

- Unused triangle vertices are now properly removed when masking a mesh with {meth}`TriangleMesh.masked<differt.geometry.Mesh.masked>`, fixing a potential plotting bugs as unused vertices may be used to compute the total visible area (by <gh-user:jeertmans>, in <gh-pr:452>).

(changelog-v0.8.1)=
## [0.8.1](https://github.com/jeertmans/DiffeRT/compare/v0.8.0...v0.8.1)

(changelog-v0.8.1-changed)=
### Changed

- Added lighting by default when using Plotly for plotting meshes, see <gh-pr:412> (by <gh-user:jeertmans>, in <gh-pr:432>).

(changelog-v0.8.1-chore)=
### Chore

- Replaced raw GitHub issue/PR URLs in documentation (Markdown, RST, and Python docstrings) with dedicated Sphinx roles (`gh-pr`, `gh-issue`, `gh-user`, `ext-gh-issue`) (by <gh-user:copilot>, in <gh-pr:437>).

(changelog-v0.8.0)=
## [0.8.0](https://github.com/jeertmans/DiffeRT/compare/v0.7.0...v0.8.0)

(changelog-v0.8.0-added)=
### Added

- Added {func}`set_backend<differt.plotting.set_backend>` function to easily switch between different plotting backends, without using the more verbose {func}`set_defaults<differt.plotting.set_defaults>` function (by <gh-user:jeertmans>, in <gh-pr:387>).
- Improved type annotations for {meth}`TriangleMesh.at<differt.geometry.Mesh.at>` indexing methods (`get`, `set`, `add`, `mul`, `apply`, and the new `sub`, `div`, `pow`, `min`, `max`): replaced `**kwargs: Any` with `**kwargs: Unpack[_GetIndexingKwargs]` {class}`typing.TypedDict`, and typed the `values` argument as `Float[ArrayLike, "3|1|"]` (by <gh-user:copilot> and <gh-user:jeertmans>, in <gh-pr:420>).
- Added {meth}`TriangleMesh.at<differt.geometry.Mesh.at>` indexing methods `sub`, `div`, `pow`, `min`, and `max` as counterparts to JAX's `ndarray.at[...].subtract`, `divide`, `power`, `min`, and `max` (by <gh-user:copilot> and <gh-user:jeertmans>, in <gh-pr:420>).

(changelog-v0.8.0-changed)=
### Changed

- Changed default options for plotting with Plotly (`aspectmode="data"` and `flatshading=True` on meshes) so that Plotly is now a much better option for large 3D scenes. Edited the tutorial accordingly, showing the improved visualization and the importance of lighting (by <gh-user:jeertmans>, in <gh-pr:412>).
-**Breaking change**: {meth}`TriangleMesh.at<differt.geometry.Mesh.at>` now raises a {exc}`ValueError` if the array index passed to `at[...]` is not at most one-dimensional (by <gh-user:copilot> and <gh-user:jeertmans>, in <gh-pr:420>).

(changelog-v0.8.0-chore)=
### Chore

- v0.8.0 changes are now displayed on the changelog page. Users looking for the latest released changes should look at the [stable version](https://differt.readthedocs.io/stable/) of the documentation (by <gh-user:jeertmans>, in <gh-pr:391>).
- Renamed `jaxtyped` Pytest marker to `require_typechecker` (by <gh-user:jeertmans>, in <gh-pr:422>).
- Added `require_no_typechecker` Pytest marker to automatically skip tests that cannot work when type checking is enabled (by <gh-user:jeertmans>, in <gh-pr:422>).

(changelog-v0.8.0-fixed)=
### Fixed

- Fixed missing type annotations for `assemble_paths` in the documentation, caused by the `@no_type_check` decorator suppressing `typing.get_type_hints()` (by <gh-user:jeertmans>).

(changelog-v0.7.0)=
## [0.7.0](https://github.com/jeertmans/DiffeRT/compare/v0.6.2...v0.7.0)

(changelog-v0.7.0-added)=
### Added

- Added `polarization` parameter to {func}`deepmimo.export<differt.plugins.deepmimo.export>` (by <gh-user:jeertmans>, in <gh-pr:356>).
- Changed the type annotation of `backend` from `str` to `LiteralString`. This may be reverted in the future is `ty` support inferring literal string from equality tests (by <gh-user:jeertmans>, in <gh-pr:292>).
- Added the {meth}`TriangleMesh.shuffle<differt.geometry.Mesh.shuffle>` method to easily test set-like properties of machine learning models (by <gh-user:jeertmans>, in <gh-pr:220>).

(changelog-v0.7.0-chore)=
### Chore

- Removed PyOpenGL from macOS dependencies as it is no longer needed to fix VisPy not finding DLL files (by <gh-user:jeertmans>, in <gh-pr:345>).
- Fix anchor link to JAX's documentation (by <gh-user:jeertmans>, in <gh-pr:346>).
- Simplified {func}`deepmimo.export<differt.plugins.deepmimo.export>` to reduce redundant code (by <gh-user:jeertmans>, in <gh-pr:356>).
- Changed type checker from `pyright` to `ty` (by <gh-user:jeertmans>, in <gh-pr:292>).
- Slightly improved code coverage (by <gh-user:jeertmans>, in <gh-pr:362>).
- Bumped minimum required JAX version to [`0.8.1`](https://docs.jax.dev/en/latest/changelog.html#jax-0-8-1-november-18-2025) to use new {func}`jax.jit` syntax as the use of {func}`functools.partial` now raises errors from `ty`, see <ext-gh-issue:jax-ml/jax#34697> (by <gh-user:jeertmans>, in <gh-pr:370>).
- Added a generic type variable for `Paths.mask` (by <gh-user:jeertmans>, in <gh-pr:349>).

(changelog-v0.7.0-fixed)=
### Fixed

- Restricted `ipykernel` version to `<7` to avoid compatibility issues with `jupyter_rfb`, see <ext-gh-issue:vispy/jupyter_rfb#121> (by <gh-user:jeertmans>, in <gh-pr:347>).
- Pinned `sphinx` to `<9` to avoid breakage with `sphinx-autodoc-typehints` and the Sphinx v9 release (by <gh-user:jeertmans>, in <gh-pr:352>).
- Fixed `get` method when indexing mesh with {meth}`TriangleMesh.at<differt.geometry.Mesh.at>` to **not** drop duplicate indices (by <gh-user:jeertmans>, in <gh-pr:362>).

(changelog-v0.7.0-removed)=
### Removed

- **Breaking change**: Removed `confidence` attribute in `Paths` as it is now replaced by `mask`, possibly holding floating point values (by <gh-user:jeertmans>, in <gh-pr:349>).
- **Breaking change**: Removed `jnp.asarray` field converters from all classes, as it would lead to confusing type hints mismatches between the annotations and the actual types accepted by the classes' `__init__` method (by <gh-user:jeertmans>, in <gh-pr:383>).

(changelog-v0.6.2)=
## [0.6.2](https://github.com/jeertmans/DiffeRT/compare/v0.6.1...v0.6.2)

(changelog-v0.6.2-changed)=
### Changed

- Changed {func}`fermat_path_on_linear_objects<differt.geometry.fermat_path_on_linear_objects>` to leverage the `fpt-jax` library {cite}`fpt-eucap2026` for better performance and faster gradient computations (by <gh-user:jeertmans>, in <gh-pr:335>).

(changelog-v0.6.2-chore)=
### Chore

- Updated CI to fix builds on Windows, and also explicitly build free-threaded wheels (by <gh-user:jeertmans>, in <gh-pr:336>).

(changelog-v0.6.1)=
## [0.6.1](https://github.com/jeertmans/DiffeRT/compare/v0.6.0...v0.6.1)

(changelog-v0.6.1-chore)=
### Chore

- Bumped minimum required JAX version to [`0.7.2`](https://docs.jax.dev/en/latest/changelog.html#jax-0-7-2-september-16-2025) as JAX `0.7.0` and `0.7.1` contained bugs (by <gh-user:jeertmans>, in <gh-pr:325>).
- Added Python 3.14 and 3.14t to the list of tested Python versions (by <gh-user:jeertmans>, in <gh-pr:323>).
- Update the macOS runners (by <gh-user:jeertmans>, in <gh-pr:323>).
- Updated PyPI's Trove classifiers to list Python 3.14 and free-threaded Python (by <gh-user:jeertmans>, in <gh-pr:323>).

(changelog-v0.6.0)=
## [0.6.0](https://github.com/jeertmans/DiffeRT/compare/v0.5.0...v0.6.0)

(changelog-v0.6.0-added)=
### Added

- Added {func}`update_defaults<differt.plotting.update_defaults>`, see [below](#fixed-update-defaults) (by <gh-user:jeertmans>, in <gh-pr:312>).
- [Added the possibility to pass {data}`None` for the `batch_size` argument]{#ray-triangle-batch-size-none} of `rays_intersect_any_triangle`, `triangles_visible_from_vertices`, and `first_triangles_hit_by_rays`, to indicate that no batching should be performed, i.e., all operations are executed in a single {func}`jax.vmap` call (by <gh-user:jeertmans>, in <gh-pr:310>).
- Added a `batch_size` argument to `TriangleScene.compute_paths` to allow users to specify the size of the batch used for ray-triangle intersection tests, see [above](#ray-triangle-batch-size-none) (by <gh-user:jeertmans>, in <gh-pr:310>).
- Added the {meth}`DiGraph.filter_by_mask<differt_core.geometry.DiGraph.filter_by_mask>` to disconnected nodes based on a mask (by <gh-user:jeertmans>, in <gh-pr:322>).
- Added a `disconnect_inactive_triangles` to `TriangleScene.compute_paths` to allow reducing the number of path candidates, at the cost of potential recompilations (by <gh-user:jeertmans>, in <gh-pr:322>).
- Added an `active_vertices` argument to {func}`viewing_frustum<differt.geometry.viewing_frustum>` to allow users to specify which vertices are active (by <gh-user:jeertmans>, in <gh-pr:322>).

(changelog-v0.6.0-changed)=
### Changed

- Changed {meth}`DiGraph.disconnect_nodes<differt_core.geometry.DiGraph.disconnect_nodes>` to raise an {class}`IndexError` when the node indices are out of bounds (by <gh-user:jeertmans>, in <gh-pr:322>).
- Changed the behavior of `first_triangles_hit_by_rays` to select the triangle with the closest center to the ray origin when two or more triangles are hit at the same distance (by <gh-user:jeertmans>, in <gh-pr:322>).
- Changed the behavior of `first_triangles_hit_by_rays` to include the triangle centers in the world vertices when computing the viewing frustum (by <gh-user:jeertmans>, in <gh-pr:322>).

(changelog-v0.6.0-chore)=
### Chore

- Rephrased the documentation of methods returning shallow copies to clarify that they return new instances, and do not necessarily copy inner arrays (by <gh-user:jeertmans>, in <gh-pr:307>).
- Fixed plotting issue in the coherence example notebook, where the scene in the second row was not plotted correctly, see [below](#fixed-update-defaults) (by <gh-user:jeertmans>, in <gh-pr:312>).
- Added `jaxtyped` Pytest marker to automatically skip tests that require jaxtyping when it is disabled (by <gh-user:jeertmans>, in <gh-pr:321>).
- Bumped minimum required JAX version to [`0.7.0`](https://docs.jax.dev/en/latest/changelog.html#jax-0-7-0-july-22-2025) to use `wrap_negative_indices=False` with {attr}`at<jax.numpy.ndarray.at>` (by <gh-user:jeertmans>, in <gh-pr:310>).
- **Breaking changes**: Dropped support for Python 3.10 because we need JAX 0.7.0 (by <gh-user:jeertmans>, in <gh-pr:310>).

(changelog-v0.6.0-fixed)=
### Fixed

- [Fixed the update of default values in context managers]{#fixed-update-defaults} to actually merge the new values with the existing ones, instead of replacing them, allowing for the nesting multiple context manager without any surprise (by <gh-user:jeertmans>, in <gh-pr:312>).
- Fixed a typo in {func}`viewing_frustum<differt.geometry.viewing_frustum>` that led to incorrect behavior (by <gh-user:jeertmans>, in <gh-pr:322>).
- Fixed a typo in {ref}`conventions` where the azimuth angle was incorrectly described to be in {math}`[0^\circ, 360^\circ]` instead of {math}`[-180^\circ, 180^\circ]` (by <gh-user:jeertmans>, in <gh-pr:322>).

(changelog-v0.6.0-perf)=
### Perf

- Changed naive indexing by customized {attr}`at<jax.numpy.ndarray.at>` indexing to enable niche optimizations (by <gh-user:jeertmans>, in <gh-pr:308>).

(changelog-v0.6.0-removed)=
### Removed

- **Breaking change**: Removed `differt.utils.sorted_array2`, `differt.utils.dot`, `differt.geometry.pairwise_cross`,`differt.geometry.Mesh.sort` to reduce the size of the API by limiting it to RT-related functionalities (by <gh-user:jeertmans>, in <gh-pr:309>).

(changelog-v0.5.0)=
## [0.5.0](https://github.com/jeertmans/DiffeRT/compare/v0.4.1...v0.5.0)

(changelog-v0.5.0-chore)=
### Chore

- Fixed typos left in documents with the help of Copilot (for most) and LanguageTool (for some) (by <gh-user:jeertmans>, in <gh-pr:304>).

(changelog-v0.5.0-fixed)=
### Fixed

- Fixed a shape (and possibly `dtype`) issue in the fast path of `consecutive_vertices_are_on_same_side_of_mirrors`, that would raise an error when trying to stack arrays in `TriangleScene.compute_paths` with a non-{data}`None` value for `smoothing_factor` (by <gh-user:jeertmans>, in <gh-pr:303>).

(changelog-v0.5.0-removed)=
### Removed

- **Breaking change**: Removed `parallel` keyword argument in `TriangleScene.compute_paths` as it was no longer supported, and its presence increased the code complexity. Executing code on multiple devices should be automatically handled by {func}`jax.jit`, or manually specified by the end-user (by <gh-user:jeertmans>, in <gh-pr:305>).

(changelog-v0.4.1)=
## [0.4.1](https://github.com/jeertmans/DiffeRT/compare/v0.4.0...v0.4.1)

(changelog-v0.4.1-added)=
### Added

- Added `batch_size` optional keyword argument to `rays_intersect_any_triangle`, `triangles_visible_from_vertices`, and `first_triangles_hit_by_rays`, see [below](#ray-triangle-perf-1) (by <gh-user:jeertmans>, in <gh-pr:300>).

(changelog-v0.4.1-chore)=
### Chore

- Refactored {func}`image_method<differt.geometry.image_method>` and {func}`fermat_path_on_linear_objects<differt.geometry.fermat_path_on_linear_objects>` to use {func}`jnp.vectorize<jax.numpy.vectorize>` instead of a custom but complex chain of calls to {func}`jax.vmap`, reducing the code complexity while not affecting performance (by <gh-user:jeertmans>, in <gh-pr:298>).
- Ignored lints PLR091* globally, instead of per-case (by <gh-user:jeertmans>, in <gh-pr:298>).
- Improved code coverage for ray-triangle intersection tests (by <gh-user:jeertmans>, in <gh-pr:301>).
- Refactored benchmarks to reduce the number of benchmarks and avoid depending on JIT compilation (by <gh-user:jeertmans>, in <gh-pr:301>).

(changelog-v0.4.1-fixed)=
### Fixed

- Fixed VisPy plotting utilities by returning early if the data to be drawn is empty, avoiding potential issue when calling {meth}`view.camera.set_range<vispy.scene.cameras.base_camera.BaseCamera.set_range>` (by <gh-user:jeertmans>, in <gh-pr:300>).

(changelog-v0.4.1-perf)=
### Perf

- [Improved performance for ray-triangle intersection tests]{#ray-triangle-perf-1} (i.e., `rays_intersect_any_triangle`, `triangles_visible_from_vertices`, and `first_triangles_hit_by_rays`) by implementing a custom, batched, scan-like check. This avoids having to loop over all triangles (or rays) sequentially while preventing out-of-memory issues. A new `batch_size` argument is now available for these functions, allowing users to customize the size of each batch (by <gh-user:jeertmans>, in <gh-pr:300>).

(changelog-v0.4.0)=
## [0.4.0](https://github.com/jeertmans/DiffeRT/compare/v0.3.1...v0.4.0)

(changelog-v0.4.0-added)=
### Added

- Added `sample_objects` to {meth}`TriangleMesh.sample<differt.geometry.Mesh.sample>` to facilitate sampling *realistic* sub-meshes. The new option is compatible with both `by_masking=False` and `by_masking=True`, offering a {func}`jax.jit`-compatible sampling method with the latter (by <gh-user:jeertmans>, in <gh-pr:297>).

(changelog-v0.4.0-changed)=
### Changed

- **Breaking change**: Renamed `TriangleMesh.num_objects` to {attr}`TriangleMesh.num_primitives<differt.geometry.Mesh.num_primitives>` to avoid possible confusion with {attr}`TriangleMesh.object_bounds<differt.geometry.Mesh.object_bounds>` (by <gh-user:jeertmans>, in <gh-pr:297>).

(changelog-v0.4.0-chore)=
### Chore

- Ignored lints C901 and PLR0912 globally, instead of per-case (by <gh-user:jeertmans>, in <gh-pr:297>).

(changelog-v0.3.1)=
## [0.3.1](https://github.com/jeertmans/DiffeRT/compare/v0.3.0...v0.3.1)

(changelog-v0.3.1-added)=
### Added

- Implemented `method = 'hybrid'` for `TriangleScene.compute_paths` (by <gh-user:jeertmans>, in <gh-pr:295>).

(changelog-v0.3.1-chore)=
### Chore

- Reduced computational time of higher-order RT tests by leveraging visibility matrices (by <gh-user:jeertmans>, in <gh-pr:294>).

(changelog-v0.3.1-fixed)=
### Fixed

- Fixed typo (missing `f`-string prefix) in error message inside {func}`deepmimo.export<differt.plugins.deepmimo.export>` (by <gh-user:jeertmans>, in <gh-pr:294>).

(changelog-v0.3.0)=
## [0.3.0](https://github.com/jeertmans/DiffeRT/compare/v0.2.0...v0.3.0)

(changelog-v0.3.0-added)=
### Added

- Added `gil_used = false` to PyO3 module to support free-threaded Python builds (by <gh-user:jeertmans>, in <gh-pr:293>).

(changelog-v0.3.0-chore)=
### Chore

- Improved testing on free-threaded Python and optional plotting backends (by <gh-user:jeertmans>, in <gh-pr:293>).

(changelog-v0.3.0-removed)=
### Removed

- **Breaking change**: Removed `differt.utils.minimize`, see <gh-pr:283> (by <gh-user:jeertmans>, in <gh-pr:291>).

(changelog-v0.2.0)=
## [0.2.0](https://github.com/jeertmans/DiffeRT/compare/v0.1.2...v0.2.0)

(changelog-v0.2.0-added)=
### Added

- Added {attr}`TriangleMesh.mask<differt.geometry.Mesh.mask>` attribute to allow triangles to be selected using a mask instead of dropping the inactive ones. This is useful for generating multiple sub-meshes of a mesh without changing the memory allocated to each sub-mesh, thus enabling efficient stacking (by <gh-user:jeertmans>, in <gh-pr:287>).
- Added a new `by_masking: bool = False` keyword-only parameter to {meth}`TriangleMesh.sample<differt.geometry.Mesh.sample>` to allow sampling sub-meshes by setting the mask array, instead of dropping triangles (by <gh-user:jeertmans>, in <gh-pr:287>).
- Added a new optional `active_triangles: Array | None = None` parameter to `rays_intersect_any_triangle`, `triangles_visible_from_vertices`, and `first_triangles_hit_by_rays` (by <gh-user:jeertmans>, in <gh-pr:287>).
- Added `__version_info__` tuple to {mod}`differt` and {mod}`differt_core` (by <gh-user:jeertmans>, in <gh-pr:288>).

(changelog-v0.2.0-changed)=
### Changed

- **Breaking change**: Simplified `assemble_paths`'s signature to assume a 2- (TX-RX) or 3-argument (TX-PATH-RX) form is actually sufficient (by <gh-user:jeertmans>, in <gh-pr:289>).

(changelog-v0.2.0-fixed)=
### Fixed

- Fixed `__all__` in {mod}`differt` to re-export `__version__` and not `VERSION` (by <gh-user:jeertmans>, in <gh-pr:288>).

(changelog-v0.1.2)=
## [0.1.2](https://github.com/jeertmans/DiffeRT/compare/v0.1.1...v0.1.2)

(changelog-v0.1.2-changed)=
### Changed

- Deprecated `differt.utils.minimize` in favor of specialized implementations, see <gh-pr:283> for motivation and migration information (by <gh-user:jeertmans>, in <gh-pr:283>).
- Changed the default `optimizer` used by {func}`fermat_path_on_linear_objects<differt.geometry.fermat_path_on_linear_objects>` to be {func}`optax.lbfgs` (by <gh-user:jeertmans>, in <gh-pr:272>).

(changelog-v0.1.2-fixed)=
### Fixed

- Fixed {class}`ValueError` raised when using `parallel` mode in `TriangleScene.compute_paths` with `jax>=0.6` by disabling it (see <gh-issue:280>). This is a *soft* **breaking change** as it will raise a warning (by <gh-user:jeertmans>, in <gh-pr:281>). Using JAX v0.6 (and above) is now allowed again.

(changelog-v0.1.1)=
## [0.1.1](https://github.com/jeertmans/DiffeRT/compare/v0.1.0...v0.1.1)

(changelog-v0.1.1-added)=
### Added

- Added support for `confidence` attribute in `Paths.mask_duplicate_objects` (by <gh-user:jeertmans>, in <gh-pr:272>).
- Added the `Paths.shape` class attribute (by <gh-user:jeertmans>, in <gh-pr:267>).
  The following equality should always hold: `paths.reshape(*batch).shape = batch`.
- Added the {mod}`differt.plugins` package and {mod}`differt.plugins.deepmimo` module (by <gh-user:jeertmans>, in <gh-pr:267>).
- Added export utility to the [DeepMIMO](https://github.com/DeepMIMO) format (by <gh-user:jeertmans>, in <gh-pr:267>).
- Added {meth}`from_mitsuba<differt.geometry.Scene.from_mitsuba>` and {meth}`from_sionna<differt.geometry.Scene.from_sionna>` methods to the {class}`TriangleScene<differt.geometry.Scene>` class (by <gh-user:jeertmans>, in <gh-pr:267>).

(changelog-v0.1.1-chore)=
### Chore

- Documented how to build from sources without Rust, i.e., without building {mod}`differt_core` (by <gh-user:jeertmans>, in <gh-pr:269>).
- Fixed link issues (`jnp.{minimum,maximum}` and false-positive on DOI check) (by <gh-user:jeertmans>, in <gh-pr:274>).

(changelog-v0.1.1-fixed)=
### Fixed

- Fixed potential {class}`IndexError` in {attr}`TriangleScene.num_{transmitters,receivers}<differt.geometry.Scene.num_transmitters>` when the TX/RX arrays have incorrect shape (by <gh-user:jeertmans>, in <gh-pr:272>).
- Fixed potential `IndexError` in `Paths.num_valid_paths` when the `objects` array has its last axis being of zero size (by <gh-user:jeertmans>, in <gh-pr:273>).

(changelog-v0.1.0)=
## [0.1.0](https://github.com/jeertmans/DiffeRT/tree/v0.1.0)

This version is the first important release of DiffeRT with the aim to provide
a stable and documented tool to be used by the scientific community.

Features present in this version are various, and cover way more than what is described in the initial draft
of the [v0.1.0 milestone](https://github.com/jeertmans/DiffeRT/milestone/1).

(changelog-v0.1.0-chore)=
### Chore

- Created this changelog to document notable changes (by <gh-user:jeertmans>, in <gh-pr:252>).

<!-- end changelog -->
