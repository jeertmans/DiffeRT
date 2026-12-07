from collections.abc import Mapping
from typing import Any, Literal, TypedDict, Unpack, overload

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Complex, Float

from differt.geometry._mesh import Mesh
from differt.geometry._paths import TracedPaths

from ._constants import c, z_0
from ._interaction_type import InteractionType
from ._material import Material
from ._solvers import AbstractFieldSolver, GeometricFieldSolver
from ._wavefront import WavefrontState

_WavefrontRadii = (
    Float[ArrayLike, "*#batch"]
    | tuple[Float[ArrayLike, "*#batch"], Float[ArrayLike, "*#batch"]]
    | tuple[
        Float[ArrayLike, "*#batch"],
        Float[ArrayLike, "*#batch 3"],
        Float[ArrayLike, "*#batch"],
        Float[ArrayLike, "*#batch 3"],
    ]
    | WavefrontState
    | None
)


class _GeometricFieldSolverKwargs(TypedDict, total=False):
    tx_polarization: Any
    rx_polarization: Any
    radio_materials: Mapping[str, Material] | None
    tx_wavefront_radii: _WavefrontRadii
    interaction_matrices: Mapping[InteractionType | int, Any] | None
    wavefront_radii: _WavefrontRadii


@overload
def compute_received_fields(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[ArrayLike, "*#batch"] | None = None,
    *,
    solver: Literal["geometric"] = "geometric",
    **solver_kwargs: Unpack[_GeometricFieldSolverKwargs],
) -> Complex[Array, "*batch"]: ...


@overload
def compute_received_fields(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[ArrayLike, "*#batch"] | None = None,
    *,
    solver: AbstractFieldSolver,
    wavefront_radii: _WavefrontRadii = None,
) -> Complex[Array, "*batch"]: ...


def compute_received_fields(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[ArrayLike, "*#batch"] | None = None,
    *,
    solver: AbstractFieldSolver | Literal["geometric"] = "geometric",
    **solver_kwargs: Any,
) -> Complex[Array, "*batch"]:
    """
    Compute the received complex fields for each path.

    This is a convenience wrapper around a :class:`AbstractFieldSolver`,
    defaulting to :class:`GeometricFieldSolver<differt.em.GeometricFieldSolver>`.
    Pass a custom ``solver`` instance to customize how fields are computed,
    e.g., to add support for path interaction types beyond
    :attr:`InteractionType.REFLECTION<differt.em.InteractionType.REFLECTION>`.

    Args:
        paths: The paths.
        mesh: The triangle mesh of the scene.
        frequency: The operating frequency (or frequencies) in Hz.

            May be omitted (left to :data:`None`) when ``solver``'s
            (or the ``tx_polarization`` solver keyword argument's)
            ``tx_polarization`` is an :class:`AbstractAntenna<differt.em.AbstractAntenna>`
            instance, in which case its own
            :attr:`~differt.em.AbstractAntenna.frequency` is used instead.
        solver: The field solver configuration or string shortcut.

            Defaults to a plain :class:`GeometricFieldSolver<differt.em.GeometricFieldSolver>`.
        **solver_kwargs: Parameters passed to the solver configuration when
            it is instantiated from a string shortcut (see
            :class:`GeometricFieldSolver`'s attributes, e.g.,
            ``tx_polarization``, ``rx_polarization``, ``radio_materials``,
            ``tx_wavefront_radii``, ``interaction_matrices``, or
            per-call ``wavefront_radii``). Not allowed when ``solver`` is already
            a solver instance, except for ``wavefront_radii``.

    Returns:
        The received complex fields.
    """
    wavefront_radii = solver_kwargs.pop("wavefront_radii", None)
    solver, frequency = _resolve_solver_and_frequency(solver, frequency, solver_kwargs)
    if wavefront_radii is not None and hasattr(solver, "compute_fields"):
        return solver.compute_fields(
            paths, mesh, frequency, wavefront_radii=wavefront_radii
        )
    return solver.compute_fields(paths, mesh, frequency)


def _resolve_solver_and_frequency(
    solver: AbstractFieldSolver | Literal["geometric"],
    frequency: Float[ArrayLike, "*#batch"] | None,
    solver_kwargs: dict[str, Any],
) -> tuple[AbstractFieldSolver, Float[Array, "*#batch"]]:
    """
    Resolve a solver shortcut and operating frequency.

    Shared by :func:`compute_received_fields` and
    :meth:`TracedFields.from_paths<differt.em.TracedFields.from_paths>`.

    Returns:
        The resolved ``(solver, frequency)``.

    Raises:
        ValueError: If ``solver`` is an unknown string shortcut, if
            ``solver_kwargs`` is used together with a solver instance, or
            if ``frequency`` is omitted and cannot be derived from an
            :class:`AbstractAntenna<differt.em.AbstractAntenna>` instance.
    """
    if isinstance(solver, str):
        if solver == "geometric":
            solver = GeometricFieldSolver(**solver_kwargs)
        else:
            msg = f"Unknown solver: {solver}"
            raise ValueError(msg)
    elif solver_kwargs:
        msg = "solver_kwargs cannot be used when a solver instance is provided."
        raise ValueError(msg)

    if frequency is None:
        tx_polarization = getattr(solver, "tx_polarization", None)
        frequency = getattr(tx_polarization, "frequency", None)
        if frequency is None:
            msg = (
                "'frequency' must be provided explicitly, unless "
                "'tx_polarization' is an 'AbstractAntenna' instance."
            )
            raise ValueError(msg)

    return solver, jnp.asarray(frequency)


@jax.jit(static_argnames=("coherent", "axis"))
def compute_received_power(
    fields: Complex[Array, "*batch"],
    z_0: Float[ArrayLike, ""] | float = z_0,
    coherent: bool = True,
    axis: int | None = None,
) -> Float[Array, "..."]:
    """
    Compute the received power from the received fields (in dBW).

    Args:
        fields: The complex received fields.
        z_0: The reference impedance.
        coherent: Whether to sum coherently (vector sum of fields before power)
            or non-coherent (power sum of individual fields).
            Only active if ``axis`` is not None.
        axis: The axis along which to sum the fields. If None, no sum is performed.

    Returns:
        The received power in dBW.
    """

    def _abs_sq(x: Complex[Array, "..."]) -> Float[Array, "..."]:
        """Compute |x|^2 without sqrt for NaN-free reverse-mode gradients at 0.

        Returns:
            Squared magnitude of ``x``.
        """
        xr = jnp.real(x)
        xi = jnp.imag(x)
        return xr * xr + xi * xi

    if axis is not None:
        if coherent:
            summed_fields = jnp.sum(fields, axis=axis)
            power = _abs_sq(summed_fields) / z_0
        else:
            power = jnp.sum(_abs_sq(fields) / z_0, axis=axis)
    else:
        power = _abs_sq(fields) / z_0
    is_pos = power > 0.0
    safe_power = jnp.where(is_pos, power, jnp.ones_like(power))
    return jnp.where(is_pos, 10.0 * jnp.log10(safe_power), -jnp.inf)


@jax.jit
def compute_cir(
    paths: TracedPaths,
    fields: Complex[Array, "*batch"],
) -> tuple[Float[Array, "*batch"], Complex[Array, "*batch"]]:
    """
    Compute the Channel Impulse Response (CIR) as (delay, fields) pairs.

    Args:
        paths: The paths.
        fields: The complex received fields.

    Returns:
        A tuple of (delay, fields) where delay and fields have the same shape.
    """
    path_segments = jnp.diff(paths.vertices, axis=-2)
    lengths = jnp.linalg.norm(path_segments, axis=-1).sum(axis=-1)
    delay = lengths / c
    return delay, fields


def _resolve_geometric_solver(
    solver: GeometricFieldSolver | None,
    solver_kwargs: dict[str, Any],
) -> GeometricFieldSolver:
    """
    Resolve a ``GeometricFieldSolver`` instance.

    Shared by :func:`transition_matrix`, :func:`reflection_matrix`,
    :func:`diffraction_matrix`, :func:`scattering_matrix`,
    :func:`transmission_matrix`, and :func:`ris_matrix`.

    Returns:
        The resolved solver.

    Raises:
        ValueError: If ``solver_kwargs`` is used together with a solver instance.
    """
    if solver is None:
        return GeometricFieldSolver(**solver_kwargs)
    if solver_kwargs:
        msg = "solver_kwargs cannot be used when a solver instance is provided."
        raise ValueError(msg)
    return solver


def transition_matrix(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[ArrayLike, "*#batch"],
    *,
    solver: GeometricFieldSolver | None = None,
    **solver_kwargs: Any,
) -> Complex[Array, "*batch order 2 2"]:
    """
    Compute the per-bounce transition matrix for each interaction along each path.

    This is a convenience wrapper around :meth:`GeometricFieldSolver.transition_matrices<differt.em.GeometricFieldSolver.transition_matrices>`.

    Args:
        paths: The paths.
        mesh: The triangle mesh of the scene.
        frequency: The operating frequency (or frequencies) in Hz.
        solver: The field solver instance, or None to instantiate a default :class:`GeometricFieldSolver<differt.em.GeometricFieldSolver>`.
        **solver_kwargs: Keyword arguments passed to :class:`GeometricFieldSolver` when ``solver`` is None.

    Returns:
        One 2x2 transition matrix per bounce.
    """
    solver = _resolve_geometric_solver(solver, solver_kwargs)
    return solver.transition_matrices(paths, mesh, frequency)


def reflection_matrix(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[ArrayLike, "*#batch"],
    *,
    solver: GeometricFieldSolver | None = None,
    **solver_kwargs: Any,
) -> Complex[Array, "*batch order 2 2"]:
    """
    Compute the per-bounce reflection transition matrix for each path bounce.

    Args:
        paths: The paths.
        mesh: The triangle mesh of the scene.
        frequency: The operating frequency (or frequencies) in Hz.
        solver: The field solver instance, or None.
        **solver_kwargs: Keyword arguments passed to :class:`GeometricFieldSolver` when ``solver`` is None.

    Returns:
        One 2x2 reflection matrix per bounce.
    """
    solver = _resolve_geometric_solver(solver, solver_kwargs)
    return solver.reflection_matrix(paths, mesh, frequency)


def diffraction_matrix(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[ArrayLike, "*#batch"],
    *,
    solver: GeometricFieldSolver | None = None,
    **solver_kwargs: Any,
) -> Complex[Array, "*batch order 2 2"]:
    """
    Compute the per-bounce diffraction transition matrix for each path bounce.

    Args:
        paths: The paths.
        mesh: The triangle mesh of the scene.
        frequency: The operating frequency (or frequencies) in Hz.
        solver: The field solver instance, or None.
        **solver_kwargs: Keyword arguments passed to :class:`GeometricFieldSolver` when ``solver`` is None.

    Returns:
        One 2x2 diffraction matrix per bounce.
    """
    solver = _resolve_geometric_solver(solver, solver_kwargs)
    return solver.diffraction_matrix(paths, mesh, frequency)


def scattering_matrix(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[ArrayLike, "*#batch"],
    *,
    solver: GeometricFieldSolver | None = None,
    **solver_kwargs: Any,
) -> Complex[Array, "*batch order 2 2"]:
    """
    Compute the per-bounce diffuse scattering transition matrix for each path bounce.

    Args:
        paths: The paths.
        mesh: The triangle mesh of the scene.
        frequency: The operating frequency (or frequencies) in Hz.
        solver: The field solver instance, or None.
        **solver_kwargs: Keyword arguments passed to :class:`GeometricFieldSolver` when ``solver`` is None.

    Returns:
        One 2x2 diffuse scattering matrix per bounce.
    """
    solver = _resolve_geometric_solver(solver, solver_kwargs)
    return solver.scattering_matrix(paths, mesh, frequency)


def transmission_matrix(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[ArrayLike, "*#batch"],
    *,
    solver: GeometricFieldSolver | None = None,
    **solver_kwargs: Any,
) -> Complex[Array, "*batch order 2 2"]:
    """
    Compute the per-bounce transmission transition matrix for each path bounce.

    Args:
        paths: The paths.
        mesh: The triangle mesh of the scene.
        frequency: The operating frequency (or frequencies) in Hz.
        solver: The field solver instance, or None.
        **solver_kwargs: Keyword arguments passed to :class:`GeometricFieldSolver` when ``solver`` is None.

    Returns:
        One 2x2 transmission matrix per bounce.
    """
    solver = _resolve_geometric_solver(solver, solver_kwargs)
    return solver.transmission_matrix(paths, mesh, frequency)


def ris_matrix(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[ArrayLike, "*#batch"],
    *,
    solver: GeometricFieldSolver | None = None,
    **solver_kwargs: Any,
) -> Complex[Array, "*batch order 2 2"]:
    """
    Compute the per-bounce RIS (Reconfigurable Intelligent Surface) transition matrix.

    Args:
        paths: The paths.
        mesh: The triangle mesh of the scene.
        frequency: The operating frequency (or frequencies) in Hz.
        solver: The field solver instance, or None.
        **solver_kwargs: Keyword arguments passed to :class:`GeometricFieldSolver` when ``solver`` is None.

    Returns:
        One 2x2 RIS matrix per bounce.
    """
    solver = _resolve_geometric_solver(solver, solver_kwargs)
    return solver.ris_matrix(paths, mesh, frequency)
