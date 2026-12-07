__all__ = ("HybridPathTracer", "_HybridPathTracerKwargs")

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, TypedDict

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Float, Int

from differt.geometry._interaction_sites import (
    InteractionSites,
    build_interaction_sites,
    interaction_sites_mesh_mask,
    interaction_sites_valid_mask,
)
from differt.geometry._paths import TracedPaths
from differt.geometry._utils import SizedIterator
from differt_core.geometry import CompleteGraph, DiGraph

from ._base import (
    AbstractPathTracer,
    _generate_path_candidates_for_orders,
    _normalize_order,
    _trace_path_candidates,
)

if TYPE_CHECKING:
    from differt.em import InteractionType
    from differt.geometry._scene import Scene


class HybridPathTracer(AbstractPathTracer):
    """
    Hybrid path tracer, combining ray launching for visibility and exhaustive tracing.

    Uses ray launching to estimate object visibility, then performs
    exhaustive search on the reduced candidate set. This is a faster
    alternative to exhaustive search, but still grows exponentially with
    the number of bounces or the size of the scene.

    .. warning::

        This method is best used for a single transmitter and a single receiver,
        as the estimated visibility is merged across all transmitters and receivers,
        respectively.
    """

    num_rays: int = int(1e6)
    """The number of rays launched."""
    epsilon: Float[ArrayLike, ""] | None = None
    """Tolerance for checking ray / object intersections."""
    hit_tol: Float[ArrayLike, ""] | None = None
    """Tolerance for blockage checks."""
    min_len: Float[ArrayLike, ""] | None = None
    """Minimal (squared) length that each path segment must have for a path to be valid."""
    smoothing_factor: Float[ArrayLike, ""] | None = None
    """Parameter for the slope of the smoothing function."""
    confidence_threshold: Float[ArrayLike, ""] = 0.5
    """Confidence threshold for valid paths."""
    batch_size: int | None = 512
    """Intersection check batch size."""
    chunk_size: int | None = None
    """If specified, iterates through chunks of path candidates, yielding an iterator over path chunks."""
    max_diffractions: int | None = None
    """The maximum number of diffraction interactions allowed in a path candidate.

    If specified, candidates with more than this number of diffraction
    interactions are filtered out.
    """

    def generate_path_candidates(
        self,
        scene: "Scene",
        order: int | Sequence[int] | slice,
        allowed_interactions: "frozenset[InteractionType] | None" = None,
    ) -> tuple[
        Int[Array, "num_candidates order"],
        Int[Array, "num_candidates order"],
    ]:
        from differt.em import InteractionType  # ruff: ignore[import-outside-top-level]

        if allowed_interactions is None:
            allowed_interactions = frozenset({InteractionType.REFLECTION})

        order = _normalize_order(order)
        return _generate_path_candidates_for_orders(
            self, scene, order, allowed_interactions
        )

    def _build_visibility_graph(
        self,
        scene: "Scene",
        allowed_interactions: "frozenset[InteractionType]",
    ) -> tuple[DiGraph, int, int, InteractionSites]:
        """Build the visibility-pruned graph used to enumerate path candidates.

        Compacts valid active interaction sites *before* constructing the
        :class:`~differt_core.geometry.DiGraph`, and batches transmitter and
        receiver visibility into a single BVH query pass.

        Args:
            scene: The scene.
            allowed_interactions: The set of interaction types a bounce may take.

        Returns:
            A tuple of ``(graph, from_, to, sites)``.
        """
        from differt.em import InteractionType  # ruff: ignore[import-outside-top-level]

        tx_vertices = scene.transmitters.reshape(-1, 3)
        rx_vertices = scene.receivers.reshape(-1, 3)
        mesh = scene.mesh

        sites = build_interaction_sites(mesh, allowed_interactions)

        # Compact valid/active sites BEFORE building the O(N^2) DiGraph so
        # non-diffracting half-edges and masked triangles never bloat memory.
        needs_diffraction_filter = InteractionType.DIFFRACTION in allowed_interactions
        needs_mask_filter = mesh.mask is not None
        drop_all_diffraction = (
            needs_diffraction_filter
            and self.max_diffractions is not None
            and self.max_diffractions <= 0
        )

        if needs_diffraction_filter or needs_mask_filter:
            valid = (
                interaction_sites_valid_mask(mesh, sites)
                if needs_diffraction_filter
                else jnp.ones(sites.kind.shape[0], dtype=bool)
            )
            if drop_all_diffraction:
                valid = valid & (sites.kind != InteractionType.DIFFRACTION)
            if needs_mask_filter:
                valid = valid & interaction_sites_mesh_mask(mesh, sites)
            active_idx = jnp.asarray(np.flatnonzero(np.asarray(valid)), dtype=jnp.int32)
            sites = InteractionSites(
                kind=sites.kind[active_idx],
                primitive=sites.primitive[active_idx],
            )

        # Batch TX and RX visibility into a single Warp BVH build/launch.
        num_tx = tx_vertices.shape[0]
        all_vertices = jnp.concatenate((tx_vertices, rx_vertices), axis=0)
        all_visible = mesh.triangles_visible_from_vertex(
            all_vertices,
            num_rays=self.num_rays,
        )
        triangles_visible_from_tx = all_visible[:num_tx].any(axis=0)
        triangles_visible_from_rx = all_visible[num_tx:].any(axis=0)

        is_diffraction = sites.kind == InteractionType.DIFFRACTION
        if mesh.assume_quads:
            quad_visible_from_tx = triangles_visible_from_tx.reshape(-1, 2).any(axis=-1)
            quad_visible_from_rx = triangles_visible_from_rx.reshape(-1, 2).any(axis=-1)
        else:
            quad_visible_from_tx = triangles_visible_from_tx
            quad_visible_from_rx = triangles_visible_from_rx

        surface_indices = sites.primitive // 2 if mesh.assume_quads else sites.primitive
        safe_surface_indices = jnp.where(is_diffraction, 0, surface_indices)
        if quad_visible_from_tx.shape[0] > 0:
            surface_visible_from_tx = quad_visible_from_tx[safe_surface_indices]
            surface_visible_from_rx = quad_visible_from_rx[safe_surface_indices]
        else:
            surface_visible_from_tx = jnp.zeros(sites.kind.shape[0], dtype=bool)
            surface_visible_from_rx = jnp.zeros(sites.kind.shape[0], dtype=bool)

        if (
            InteractionType.DIFFRACTION in allowed_interactions
            and mesh.num_triangles > 0
        ):
            _, _, _, primn = mesh._wedge_static_geometry()  # ruff: ignore[private-member-access]
            primn = primn.ravel()
            prim0 = jnp.arange(mesh.num_triangles).repeat(3)
            edge_visible_from_tx = (
                triangles_visible_from_tx[prim0] | triangles_visible_from_tx[primn]
            )
            edge_visible_from_rx = (
                triangles_visible_from_rx[prim0] | triangles_visible_from_rx[primn]
            )
            safe_edge_indices = jnp.where(is_diffraction, sites.primitive, 0)
            visible_from_tx = jnp.where(
                is_diffraction,
                edge_visible_from_tx[safe_edge_indices],
                surface_visible_from_tx,
            )
            visible_from_rx = jnp.where(
                is_diffraction,
                edge_visible_from_rx[safe_edge_indices],
                surface_visible_from_rx,
            )
        else:
            visible_from_tx = surface_visible_from_tx
            visible_from_rx = surface_visible_from_rx

        graph = DiGraph.from_complete_graph(CompleteGraph(sites.kind.shape[0]))
        from_, to = graph.insert_from_and_to_nodes(
            from_adjacency=np.asarray(visible_from_tx),
            to_adjacency=np.asarray(visible_from_rx),
        )

        return graph, from_, to, sites

    def _build_candidate_graph(
        self,
        scene: "Scene",
        allowed_interactions: "frozenset[InteractionType]",
    ) -> tuple[DiGraph, int, int, InteractionSites]:
        """Build the shared visibility graph for multi-order enumeration.

        Returns:
            A tuple ``(graph, from_node, to_node, interaction_sites)``.
        """
        return self._build_visibility_graph(scene, allowed_interactions)

    def _generate_path_candidates_for_one_order(
        self,
        scene: "Scene",
        order: int,
        allowed_interactions: "frozenset[InteractionType]",
        *,
        graph_data: tuple[DiGraph, int, int, InteractionSites] | None = None,
    ) -> tuple[
        Int[Array, "num_candidates order"],
        Int[Array, "num_candidates order"],
    ]:
        from differt.em import InteractionType  # ruff: ignore[import-outside-top-level]

        if order == 0:
            return jnp.empty((1, 0), dtype=int), jnp.empty((1, 0), dtype=jnp.int32)

        graph, from_, to, sites = (
            self._build_visibility_graph(scene, allowed_interactions)
            if graph_data is None
            else graph_data
        )

        site_candidates = jnp.asarray(
            graph.all_paths_array(
                from_=from_,
                to=to,
                depth=order + 2,
                include_from_and_to=False,
            ),
            dtype=int,
        )

        path_candidates = sites.primitive[site_candidates]
        interaction_types = sites.kind[site_candidates]

        if (
            self.max_diffractions is not None
            and self.max_diffractions > 0
            and InteractionType.DIFFRACTION in allowed_interactions
        ):
            num_diffractions = jnp.sum(
                interaction_types == InteractionType.DIFFRACTION, axis=-1
            )
            valid = num_diffractions <= self.max_diffractions
            path_candidates = path_candidates[valid]
            interaction_types = interaction_types[valid]

        return path_candidates, interaction_types

    def generate_path_candidates_chunks_iter(
        self,
        scene: "Scene",
        order: int | Sequence[int] | slice,
        allowed_interactions: "frozenset[InteractionType] | None" = None,
        *args: Any,
        chunk_size: int | None = None,
        pad_chunks: bool = False,
        **kwargs: Any,
    ) -> (
        SizedIterator[
            tuple[
                Int[Array, "... chunk_size order"],
                Int[Array, "... chunk_size order"],
            ]
        ]
        | Iterator[
            tuple[
                Int[Array, "... chunk_size order"],
                Int[Array, "... chunk_size order"],
            ]
        ]
    ):
        """Override to support native chunked generation from the graph.

        Returns:
            An iterator over path candidates chunks.

        Raises:
            ValueError: If ``chunk_size`` is not strictly positive.
            NotImplementedError: If ``order`` is a sequence of orders.
        """
        from differt.em import InteractionType  # ruff: ignore[import-outside-top-level]

        if allowed_interactions is None:
            allowed_interactions = frozenset({InteractionType.REFLECTION})

        effective_chunk_size = self.chunk_size if chunk_size is None else chunk_size
        if effective_chunk_size is not None and effective_chunk_size <= 0:
            msg = (
                f"'chunk_size' must be a positive integer, got {effective_chunk_size}."
            )
            raise ValueError(msg)
        fallback = self._single_chunk_fallback(
            scene,
            order,
            allowed_interactions,
            *args,
            chunk_size=effective_chunk_size,
            **kwargs,
        )
        if fallback is not None:
            return fallback

        if not isinstance(order, int):
            msg = (
                "HybridPathTracer.generate_path_candidates_chunks_iter does "
                "not support a sequence of orders; call "
                "generate_path_candidates(order=[...]) directly instead "
                "(without chunking)."
            )
            raise NotImplementedError(msg)

        (order,) = _normalize_order(order)
        if effective_chunk_size is None:
            msg = "'chunk_size' must be specified for chunked iteration."
            raise ValueError(msg)

        graph, from_, to, sites = self._build_visibility_graph(
            scene, allowed_interactions
        )

        site_candidates_iter = graph.all_paths_array_chunks(
            from_=from_,
            to=to,
            depth=order + 2,
            include_from_and_to=False,
            chunk_size=effective_chunk_size,
        )

        filter_diffractions = (
            self.max_diffractions is not None
            and self.max_diffractions > 0
            and InteractionType.DIFFRACTION in allowed_interactions
        )
        sites_kind_np = np.asarray(sites.kind) if filter_diffractions else None

        def _convert_chunk(
            chunk_arr: np.ndarray,
        ) -> tuple[
            Int[Array, "chunk_size order"],
            Int[Array, "chunk_size order"],
        ]:
            if pad_chunks and len(chunk_arr) < effective_chunk_size:
                pad_width = ((0, effective_chunk_size - len(chunk_arr)), (0, 0))
                padded_chunk = np.pad(
                    chunk_arr, pad_width, mode="constant", constant_values=-1
                )
            else:
                padded_chunk = chunk_arr

            site_candidates_chunk = jnp.asarray(padded_chunk, dtype=int)
            chunk_active = site_candidates_chunk >= 0
            safe_site_candidates_chunk = jnp.where(
                chunk_active, site_candidates_chunk, 0
            )
            candidates_chunk = jnp.where(
                chunk_active, sites.primitive[safe_site_candidates_chunk], -1
            )
            interaction_types_chunk = jnp.where(
                chunk_active,
                sites.kind[safe_site_candidates_chunk],
                InteractionType.NONE,
            )
            return candidates_chunk, interaction_types_chunk

        if (
            filter_diffractions
            and self.max_diffractions is not None
            and sites_kind_np is not None
        ):
            max_diff = self.max_diffractions

            def gen_filtered() -> Iterator[
                tuple[
                    Int[Array, "chunk_size order"],
                    Int[Array, "chunk_size order"],
                ]
            ]:
                buf: list[np.ndarray] = []
                buf_len = 0
                for chunk_arr in site_candidates_iter:
                    if len(chunk_arr) > 0:
                        kinds = sites_kind_np[chunk_arr]
                        keep = (
                            np.sum(kinds == int(InteractionType.DIFFRACTION), axis=-1)
                            <= max_diff
                        )
                        kept = chunk_arr[keep]
                        if len(kept) > 0:
                            buf.append(kept)
                            buf_len += len(kept)
                    while buf_len >= effective_chunk_size:
                        merged = np.concatenate(buf, axis=0)
                        yield _convert_chunk(merged[:effective_chunk_size])
                        rem = merged[effective_chunk_size:]
                        buf = [rem] if len(rem) > 0 else []
                        buf_len = len(rem)
                if buf_len > 0:
                    yield _convert_chunk(np.concatenate(buf, axis=0))

            return gen_filtered()

        def gen() -> Iterator[
            tuple[
                Int[Array, "chunk_size order"],
                Int[Array, "chunk_size order"],
            ]
        ]:
            for chunk_arr in site_candidates_iter:
                yield _convert_chunk(chunk_arr)

        if hasattr(site_candidates_iter, "__len__"):
            return SizedIterator(gen(), size=site_candidates_iter.__len__)

        return gen()

    @eqx.filter_jit
    def trace_path_candidates(
        self,
        scene: "Scene",
        path_candidates: Int[Array, "num_candidates order"],
        interaction_types: Int[Array, "num_candidates order"],
        allowed_interactions: "frozenset[InteractionType] | None" = None,
    ) -> TracedPaths:
        from differt.em import InteractionType  # ruff: ignore[import-outside-top-level]

        if allowed_interactions is None:
            allowed_interactions = frozenset({InteractionType.REFLECTION})

        use_fermat = InteractionType.DIFFRACTION in allowed_interactions
        needs_splice = InteractionType.TRANSMISSION in allowed_interactions

        tx_vertices = scene.transmitters.reshape(-1, 3)
        rx_vertices = scene.receivers.reshape(-1, 3)
        return _trace_path_candidates(
            scene.mesh,
            tx_vertices,
            rx_vertices,
            path_candidates,
            interaction_types=interaction_types,
            epsilon=self.epsilon,
            hit_tol=self.hit_tol,
            min_len=self.min_len,
            smoothing_factor=self.smoothing_factor,
            confidence_threshold=self.confidence_threshold,
            batch_size=self.batch_size,
            use_fermat=use_fermat,
            needs_splice=needs_splice,
        )


class _HybridPathTracerKwargs(TypedDict, total=False):
    num_rays: int
    epsilon: Float[ArrayLike, ""] | None
    hit_tol: Float[ArrayLike, ""] | None
    min_len: Float[ArrayLike, ""] | None
    smoothing_factor: Float[ArrayLike, ""] | None
    confidence_threshold: Float[ArrayLike, ""]
    batch_size: int | None
    chunk_size: int | None
    max_diffractions: int | None
