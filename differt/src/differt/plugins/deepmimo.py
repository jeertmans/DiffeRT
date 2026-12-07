"""Utilities to work with the DeepMIMO framework."""

__all__ = ("DeepMIMO", "export")

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import KW_ONLY, fields
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeGuard

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Bool, Complex, Float, Int

from differt.em import (
    GeometricFieldSolver,
    InteractionType,
    Material,
    compute_cir,
    compute_received_fields,
    compute_received_power,
    materials,
)
from differt.geometry import (
    Mesh,
    Scene,
    SizedIterator,
    TracedPaths,
    cartesian_to_spherical,
    normalize,
)
from differt.plotting import PlotOutput, draw_paths, reuse

from ._deepmimo_types import ArrayType

if TYPE_CHECKING:
    try:
        import sionna.rt
    except ImportError:
        SionnaPaths = Any
    else:
        SionnaPaths = sionna.rt.Paths
else:
    SionnaPaths = Any


class DeepMIMO(eqx.Module, Generic[ArrayType]):
    """DeepMIMO format data structure.

    The generic type parameter ``ArrayType`` can be either a JAX array or a NumPy array, indicating
    whether the data is in JAX or NumPy format.

    For elevation and azimuth angles, the reference coordinate system is detailed in :ref:`conventions`.
    """

    _: KW_ONLY
    power: Float[ArrayType, "num_tx num_rx num_paths"]
    r"""Tap power. Received power in dBW for each path, assuming 0 dBW transmitted power. :math:`10\log_{10}(|a|^2)`, where :math:`a` is the complex channel amplitude."""
    phase: Float[ArrayType, "num_tx num_rx num_paths"]
    r"""Tap phase. Phase of received signal for each path in degrees. :math:`\angle a` (angle of :math:`a`), where :math:`a` is the complex channel amplitude."""
    delay: Float[ArrayType, "num_tx num_rx num_paths"]
    """Tap delay. Propagation delay for each path in seconds."""
    aoa_az: Float[ArrayType, "num_tx num_rx num_paths"]
    """Angle of arrival (azimuth) for each path in degrees."""
    aoa_el: Float[ArrayType, "num_tx num_rx num_paths"]
    """Angle of arrival (elevation) for each path in degrees."""
    aod_az: Float[ArrayType, "num_tx num_rx num_paths"]
    """Angle of departure (azimuth) for each path in degrees."""
    aod_el: Float[ArrayType, "num_tx num_rx num_paths"]
    """Angle of departure (elevation) for each path in degrees."""
    primitives: (
        Int[ArrayType, "num_tx num_rx num_paths max_num_interactions"] | None
    ) = None
    """Indices of primitives hit along each path.

    .. note::

        This field is optional and is provided if ``include_primitives`` is set to :data:`True` in the
        :func:`export` function.

    A value of -1 indicates no primitive hit, i.e., a path that is terminated early.
    """
    inter: Int[ArrayType, "num_tx num_rx num_paths max_num_interactions"]
    """Type of interactions along each path.

    Matches :class:`InteractionType<differt.em.InteractionType>`, but a value of -1 indicates no interaction,
    i.e., a path that is terminated early.
    """
    inter_pos: Float[ArrayType, "num_tx num_rx num_paths max_num_interactions 3"]
    """3D coordinates in meters of each interaction point along paths."""
    rx_pos: Float[ArrayType, "num_rx 3"]
    """Receiver positions in 3D coordinates in meters."""
    tx_pos: Float[ArrayType, "num_tx 3"]
    """Transmitter positions in 3D coordinates in meters."""
    mask: Bool[ArrayType, "num_tx num_rx num_paths"]
    """Mask indicating valid paths."""

    @property
    def num_tx(self) -> int:
        """Number of transmitters."""
        return self.mask.shape[0]

    @property
    def num_rx(self) -> int:
        """Number of receivers."""
        return self.mask.shape[1]

    @property
    def num_paths(self) -> int:
        """Number of paths."""
        return self.mask.shape[2]

    def asdict(self) -> dict[str, ArrayType]:
        """
        Convert this class to a dictionary.

        Returns:
            A dictionary where keys are attribute names and values are arrays.
        """
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def _sort(
        self,
        paths: SionnaPaths,
    ) -> "DeepMIMO[Array]":
        """Utility function to sort the DeepMIMO based on :class:`sionna.rt.Paths`' vertices."""  # ruff: ignore[docstring-missing-returns, docstring-missing-exception]
        if _is_jax_dtype(self):
            vertices = jnp.moveaxis(paths.vertices.jax(), 0, -2)
            # Map Sionna RT interaction codes {0: NONE, 1: SPECULAR, 2: DIFFUSE,
            # 3: REFRACTION/TRANSMISSION, 4: DIFFRACTION} to DiffeRT InteractionType
            # {-1: NONE, 0: REFLECTION, 1: DIFFRACTION, 2: SCATTERING, 3: TRANSMISSION}.
            sionna_raw = jnp.moveaxis(paths.interactions.jax(), 0, -1).astype(jnp.int32)
            sionna_lut = jnp.array(
                [-1, 0, 2, 3, 1],
                dtype=self.inter.dtype,
            )
            interactions = sionna_lut[jnp.clip(sionna_raw, 0, 4)]

            if (
                vertices.shape[:2] != self.inter_pos.shape[:2]
                or vertices.shape[-1] != self.inter_pos.shape[-1]
            ):  # pragma: no cover
                msg = (
                    "Cannot sort based on provided paths: shape mismatch, got "
                    f"{vertices.shape!r} but expected {self.inter_pos.shape!r}."
                )
                raise ValueError(msg)

            max_num_interactions = max(self.inter.shape[-1], vertices.shape[-2])
            inter_pos = jnp.pad(
                self.inter_pos,
                (
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, max_num_interactions - self.inter_pos.shape[-2]),
                    (0, 0),
                ),
            )
            inter = jnp.pad(
                self.inter,
                (
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, max_num_interactions - self.inter.shape[-1]),
                ),
                constant_values=-1,
            )
            vertices_pad = jnp.pad(
                vertices,
                (
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, max_num_interactions - vertices.shape[-2]),
                    (0, 0),
                ),
            )
            interactions_pad = jnp.pad(
                interactions,
                (
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, max_num_interactions - interactions.shape[-1]),
                ),
                constant_values=-1,
            )

            def _match_pair(
                ip: Float[Array, "num_paths max_inter 3"],
                it: Int[Array, "num_paths max_inter"],
                m: Bool[Array, " num_paths"],
                vp: Float[Array, "num_sionna max_inter 3"],
                si: Int[Array, "num_sionna max_inter"],
            ) -> Int[Array, " num_sionna"]:
                """Find closest valid matching path index per Sionna path for one (tx, rx) pair.

                Returns:
                    Best-matching path indices of shape ``(num_sionna,)``.
                """
                diff = ip[:, None, :, :] - vp[None, :, :, :]
                dist = jnp.linalg.norm(diff, axis=-1).sum(
                    axis=-1,
                    where=it[:, None, :] != -1,
                )
                matches = (it[:, None, :] == si[None, :, :]).all(axis=-1) & m[:, None]
                dist = jnp.where(matches, dist, jnp.inf)
                return dist.argmin(axis=0)

            indices = jax.vmap(jax.vmap(_match_pair))(
                inter_pos, inter, self.mask, vertices_pad, interactions_pad
            )

            orig_shape_prefix = (self.num_tx, self.num_rx, self.num_paths)

            def sort_fn(x: Any) -> Any:
                if (
                    x is None
                    or not isinstance(x, (np.ndarray, jax.Array))
                    or x.shape[: len(orig_shape_prefix)] != orig_shape_prefix
                ):
                    return x

                return jax.vmap(jax.vmap(lambda arr, idx: arr[idx, ...]))(x, indices)

            return jax.tree.map(sort_fn, self)

        return self.jax()._sort(paths)  # ruff: ignore[private-member-access]

    def jax(self) -> "DeepMIMO[Array]":
        """
        Return a new instance of this class with arrays converted to JAX arrays.

        Returns:
            A new instance of this class with JAX arrays.
        """
        return jax.tree.map(jnp.asarray, self)

    def numpy(self) -> "DeepMIMO[np.ndarray]":
        """
        Return a new instance of this class with arrays converted to NumPy arrays.

        Returns:
            A new instance of this class with NumPy arrays.
        """
        return jax.tree.map(np.asarray, self)

    def iter_paths(
        self,
    ) -> SizedIterator[Float[Array, "num_valid_paths path_length 3"]]:
        """
        Return an iterator over the path vertices in this DeepMIMO object.

        Returns:
            An iterator of path vertices, grouped by ascending number of interactions, from
            ``0`` to ``max_num_interactions``.
        """
        if _is_jax_dtype(self):
            max_num_interactions = self.inter.shape[-1]

            def it() -> Iterator[Float[Array, "num_valid_paths path_length 3"]]:
                num_interactions = jnp.min(
                    jnp.broadcast_to(
                        jnp.arange(max_num_interactions), self.inter.shape
                    ),
                    initial=max_num_interactions,
                    where=self.inter == -1,
                    axis=-1,
                )

                for num in range(max_num_interactions + 1):
                    where = (self.mask & (num_interactions == num)).reshape(-1)
                    tx_pos = jnp.broadcast_to(
                        self.tx_pos[:, None, None, :],
                        (self.num_tx, self.num_rx, self.num_paths, 3),
                    ).reshape(-1, 3)[where, :]
                    rx_pos = jnp.broadcast_to(
                        self.rx_pos[None, :, None, :],
                        (self.num_tx, self.num_rx, self.num_paths, 3),
                    ).reshape(-1, 3)[where, :]
                    inter_pos = self.inter_pos.reshape(-1, max_num_interactions, 3)[
                        where, :num, :
                    ]
                    yield jnp.concatenate(
                        (tx_pos[..., None, :], inter_pos, rx_pos[..., None, :]), axis=-2
                    )

            return SizedIterator(it(), size=max_num_interactions + 1)
        return self.jax().iter_paths()

    def plot_paths(self, **kwargs: Any) -> PlotOutput:
        """
        Plot the valid paths in this DeepMIMO object.

        Args:
            kwargs: Keyword arguments passed to
                :func:`draw_paths<differt.plotting.draw_paths>`.

        Returns:
            The resulting plot output.

        Examples:
            The following example shows how to call :func:`export` and use
            the :class:`DeepMIMO` object to plot all paths.

            .. plotly::
                :fig-vars: fig

                >>> import equinox as eqx
                >>> from differt.plugins import deepmimo
                >>> from differt.geometry import Scene, get_sionna_scene
                >>> from differt.plotting import reuse
                >>>
                >>> file = get_sionna_scene("simple_street_canyon")
                >>> scene = Scene.load_xml(file)
                >>> scene = eqx.tree_at(
                ...     lambda s: s.transmitters, scene, jnp.array([-33.0, 0.0, 32.0])
                ... )
                >>> scene = eqx.tree_at(
                ...     lambda s: s.receivers, scene, jnp.array([33.0, 0.0, 2.0])
                ... )
                >>>
                >>> with reuse(backend="plotly") as fig:  # doctest: +SKIP
                ...     scene.plot()
                ...     paths = (scene.trace_paths(order=order) for order in [0, 1, 2])
                ...     dm = deepmimo.export(paths=paths, scene=scene, frequency=2.4e9)
                ...     dm.plot_paths()
                >>> fig  # doctest: +SKIP
        """
        with reuse(**kwargs, pass_all_kwargs=True) as output:
            for paths in self.iter_paths():
                if paths.shape[0] > 0:
                    draw_paths(
                        paths,
                    )

        return output


def _process_chunk(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[ArrayLike, ""],
    solver: GeometricFieldSolver,
) -> tuple[
    Int[Array, "num_tx num_rx num_paths order"],
    Int[Array, "num_tx num_rx num_paths order"],
    Float[Array, "num_tx num_rx num_paths order 3"],
    Float[Array, "num_tx num_rx num_paths 3"],
    Float[Array, "num_tx num_rx num_paths 3"],
    Complex[Array, "num_tx num_rx num_paths"],
    Float[Array, "num_tx num_rx num_paths"],
    Bool[Array, "num_tx num_rx num_paths"],
]:
    """
    Compute per-path electromagnetic quantities for one batch (chunk) of same-order paths.

    This is factored out of :func:`export` for readability. It is deliberately not
    JIT-compiled itself, since ``solver.radio_materials`` is a plain (unhashable)
    mapping and cannot be part of a JIT-traced pytree; the actual numeric work is
    still performed by the already JIT-compiled core helpers that
    :func:`compute_received_fields<differt.em.compute_received_fields>` reaches
    through ``solver`` (e.g.,
    :meth:`GeometricFieldSolver.reflection_matrix<differt.em.GeometricFieldSolver.reflection_matrix>`
    and its siblings).

    Returns:
        A tuple containing, in order: the object indices, interaction types,
        interaction positions, DoD unit vectors, DoA unit vectors, channel
        coefficients, path delays, and validity mask, all for this chunk only.
    """
    # [num_tx num_rx num_paths order+1 3]
    path_segments = jnp.diff(paths.vertices, axis=-2)
    # In combined multi-order TracedPaths, lower-order paths are padded with
    # repeated RX vertices so trailing segments are zero; index the actual
    # final active segment using the count of non-NONE interactions.
    num_active = jnp.sum(paths.interaction_types != InteractionType.NONE, axis=-1)
    dod_seg = path_segments[..., 0, :]
    doa_seg = jnp.take_along_axis(
        path_segments, num_active[..., None, None], axis=-2
    ).squeeze(axis=-2)
    k_d, _ = normalize(dod_seg)
    k_a, _ = normalize(-doa_seg)

    # [num_tx num_rx num_paths]
    fields_chunk = compute_received_fields(paths, mesh, frequency, solver=solver)
    delay_chunk, fields_chunk = compute_cir(paths, fields_chunk)

    return (
        paths.objects[..., 1:-1],
        paths.interaction_types,
        paths.vertices[..., 1:-1, :],
        k_d,
        k_a,
        fields_chunk,
        delay_chunk,
        paths.mask,
    )


def export(
    *,
    paths: TracedPaths | Iterable[TracedPaths],
    scene: Scene,
    radio_materials: Mapping[str, Material] | None = None,
    frequency: Float[ArrayLike, ""],
    include_primitives: bool = False,
    zenith: bool = True,
    polarization: (
        Literal["V", "H"]
        | Float[ArrayLike, "3"]
        | tuple[
            Literal["V", "H"] | Float[ArrayLike, "3"],
            Literal["V", "H"] | Float[ArrayLike, "3"],
        ]
    ) = "V",
) -> DeepMIMO[Array]:
    """
    Export a Ray Tracing simulation to the DeepMIMO format.

    .. note::
        The current implementation assumes far-field propagation in free space and isotropic antennas.

    Args:
        paths: The geometrical paths.

            You can provide paths with different numbers of interactions by passing an iterable.

            E.g., the return value of :meth:`Scene.trace_paths<differt.geometry.Scene.trace_paths>`.

        scene: The scene that was used to compute the paths.
        radio_materials: The list of materials in the scene.

            If not provided, :data:`materials<differt.em._material.materials>` will be used.
        frequency: The operating frequency (in Hz).
        include_primitives: If :data:`True`, include the primitive indices in the output.
        zenith: If :data:`True` (default), ``aoa_el`` and ``aod_el`` store zenith
            (polar) angles in ``[0, 180]`` degrees (measured from ``+z``, matching
            Sionna RT). If :data:`False`, they store elevation angles
            ``90 - zenith`` in ``[-90, 90]`` degrees (measured from the XY-plane,
            matching DeepMIMO v4).
        polarization: The antennas polarization.
            Can be either ``"V"`` (vertical, z-axis up), ``"H"`` (horizontal, x-axis up),
            a 3D unit vector, or a tuple of ``(tx_polarization, rx_polarization)``.

    Returns:
        The exported DeepMIMO data as JAX arrays.

    Raises:
        ValueError: If the scene does not contain information about face materials.
    """
    if scene.mesh.face_materials is None:
        msg = "Scene must contain information about face materials."
        raise ValueError(msg)
    if radio_materials is None:
        radio_materials = materials

    if isinstance(polarization, tuple) and len(polarization) == 2:  # ruff: ignore[magic-value-comparison]
        tx_polarization, rx_polarization = polarization
    else:
        tx_polarization = rx_polarization = polarization

    solver = GeometricFieldSolver(
        tx_polarization=tx_polarization,
        rx_polarization=rx_polarization,
        radio_materials=radio_materials,
    )

    paths_iter = [paths] if isinstance(paths, TracedPaths) else paths
    del paths

    tx_pos = scene.transmitters.reshape(-1, 3)
    num_tx = tx_pos.shape[0]
    rx_pos = scene.receivers.reshape(-1, 3)
    num_rx = rx_pos.shape[0]

    primitives_chunks: list[Int[Array, "num_tx num_rx num_paths order"]] = []
    inter_chunks: list[Int[Array, "num_tx num_rx num_paths order"]] = []
    inter_pos_chunks: list[Float[Array, "num_tx num_rx num_paths order 3"]] = []
    k_d_chunks: list[Float[Array, "num_tx num_rx num_paths 3"]] = []
    k_a_chunks: list[Float[Array, "num_tx num_rx num_paths 3"]] = []
    a_chunks: list[Complex[Array, "num_tx num_rx num_paths"]] = []
    delay_chunks: list[Float[Array, "num_tx num_rx num_paths"]] = []
    mask_chunks: list[Bool[Array, "num_tx num_rx num_paths"]] = []

    for paths in paths_iter:
        # Reshape any batch of tx and rx positions into the expected shape
        paths = paths.reshape(num_tx, num_rx, -1)  # ruff: ignore[redefined-loop-name]

        (
            objects_slice,
            inter_slice,
            inter_pos_slice,
            k_d_chunk,
            k_a_chunk,
            fields_chunk,
            delay_chunk,
            mask_chunk,
        ) = _process_chunk(paths, scene.mesh, frequency, solver)

        if include_primitives:
            primitives_chunks.append(objects_slice)
        inter_chunks.append(inter_slice)
        inter_pos_chunks.append(inter_pos_slice)
        k_d_chunks.append(k_d_chunk)
        k_a_chunks.append(k_a_chunk)
        a_chunks.append(fields_chunk)
        delay_chunks.append(delay_chunk)
        mask_chunks.append(mask_chunk)

    if not inter_chunks:
        a_all = jnp.zeros((num_tx, num_rx, 0), dtype=complex)
        k_d = jnp.zeros((num_tx, num_rx, 0, 3), dtype=float)
        k_a = jnp.zeros_like(k_d)
        delay = jnp.zeros((num_tx, num_rx, 0), dtype=float)
        primitives = (
            jnp.zeros((num_tx, num_rx, 0, 0), dtype=int) if include_primitives else None
        )
        inter = jnp.zeros((num_tx, num_rx, 0, 0), dtype=int)
        inter_pos = jnp.zeros((num_tx, num_rx, 0, 0, 3), dtype=float)
        mask = jnp.zeros((num_tx, num_rx, 0), dtype=bool)
    else:
        max_order = max(chunk.shape[3] for chunk in inter_chunks)

        def _pad_4d(chunks: list[Any], fill_value: Any) -> Any:
            """Pad a list of 4D+ chunks to ``max_order`` along axis 3 and concatenate.

            Returns:
                Concatenated array padded to ``max_order`` along axis 3.
            """
            padded = [
                jnp.pad(
                    c,
                    (
                        (0, 0),
                        (0, 0),
                        (0, 0),
                        (0, max_order - c.shape[3]),
                        *([(0, 0)] * (c.ndim - 4)),
                    ),
                    constant_values=fill_value,
                )
                if c.shape[3] < max_order
                else c
                for c in chunks
            ]
            return jnp.concatenate(padded, axis=2)

        primitives = (
            _pad_4d(primitives_chunks, InteractionType.NONE)
            if include_primitives
            else None
        )
        inter = _pad_4d(inter_chunks, InteractionType.NONE)
        inter_pos = _pad_4d(inter_pos_chunks, 0.0)
        k_d = jnp.concatenate(k_d_chunks, axis=-2)
        k_a = jnp.concatenate(k_a_chunks, axis=-2)
        a_all = jnp.concatenate(a_chunks, axis=-1)
        delay = jnp.concatenate(delay_chunks, axis=-1)
        mask = jnp.concatenate(mask_chunks, axis=-1)

    power = compute_received_power(a_all)
    phase = jnp.angle(a_all, deg=True)

    _, aoa_el, aoa_az = jnp.split(
        cartesian_to_spherical(k_a),
        3,
        axis=-1,
    )
    aoa_az = jnp.rad2deg(aoa_az).squeeze(axis=-1)
    aoa_el = jnp.rad2deg(aoa_el).squeeze(axis=-1)
    _, aod_el, aod_az = jnp.split(
        cartesian_to_spherical(k_d),
        3,
        axis=-1,
    )
    aod_az = jnp.rad2deg(aod_az).squeeze(axis=-1)
    aod_el = jnp.rad2deg(aod_el).squeeze(axis=-1)
    if not zenith:
        aoa_el = 90.0 - aoa_el
        aod_el = 90.0 - aod_el

    return DeepMIMO(
        power=power,
        phase=phase,
        delay=delay,
        aoa_az=aoa_az,
        aoa_el=aoa_el,
        aod_az=aod_az,
        aod_el=aod_el,
        inter=inter,
        inter_pos=inter_pos,
        rx_pos=rx_pos,
        tx_pos=tx_pos,
        mask=mask,
        primitives=primitives,
    )


def _is_jax_dtype(dm: DeepMIMO[ArrayType]) -> TypeGuard[DeepMIMO[Array]]:
    return isinstance(dm.power, Array)
