import abc
from collections.abc import Mapping
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Bool, Complex, Float, Inexact, Int

from differt.geometry._mesh import Mesh
from differt.geometry._paths import TracedPaths
from differt.geometry._utils import normalize
from differt.utils import safe_divide

from ._constants import c, epsilon_0
from ._fresnel import reflection_coefficients, slab_coefficients
from ._interaction_type import InteractionType
from ._material import Material, materials
from ._utd import diffraction_coefficients
from ._utils import _spherical_basis, sp_directions, sp_rotation_matrix
from ._wavefront import (
    _ASTIGMATIC_TUPLE_LEN,
    PathWavefront,
    WavefrontState,
    propagate_wavefront,
)

_JONES_VECTOR_DIM = 2
_SIN_BETA_ZERO_TOL = 1e-24


def _diag_sandwich(
    out_rot: Float[Array, "*#batch 2 2"],
    d0: Complex[Array, " *#batch"],
    d1: Complex[Array, " *#batch"],
    in_rot: Float[Array, "*#batch 2 2"],
) -> Complex[Array, "*batch 2 2"]:
    """Compute ``out_rot @ diag(d0, d1) @ in_rot`` without real-complex promotion warnings.

    Returns:
        The complex 2x2 matrix product ``out_rot @ diag(d0, d1) @ in_rot``.
    """
    d_re = jnp.stack((jnp.real(d0), jnp.real(d1)), axis=-1)[..., None]
    d_im = jnp.stack((jnp.imag(d0), jnp.imag(d1)), axis=-1)[..., None]
    re = jnp.matmul(out_rot, d_re * in_rot)
    im = jnp.matmul(out_rot, d_im * in_rot)
    return jax.lax.complex(re, im)


def _angle_on_0_2pi(
    x: Float[Array, " *batch"],
    y: Float[Array, " *batch"],
) -> Float[Array, " *batch"]:
    """Compute angle in ``[0, 2*pi)`` from ``(x, y)`` with finite gradients at ``(0, 0)``.

    Returns:
        Angles wrapped to ``[0, 2 * pi)``.
    """
    is_zero = (x == 0.0) & (y == 0.0)
    x_safe = jnp.where(is_zero, jnp.ones_like(x), x)
    return jnp.mod(jnp.arctan2(y, x_safe), 2.0 * jnp.pi)


def _wavefront_radii(
    tx_wavefront_radii: Float[ArrayLike, "*#batch"]
    | tuple[Float[ArrayLike, "*#batch"], Float[ArrayLike, "*#batch"]]
    | tuple[
        Float[ArrayLike, "*#batch"],
        Float[ArrayLike, "*#batch 3"],
        Float[ArrayLike, "*#batch"],
        Float[ArrayLike, "*#batch 3"],
    ]
    | WavefrontState
    | None,
) -> tuple[Float[Array, "*batch"], Float[Array, "*batch"]] | None:
    """
    Split a wavefront-radii argument into its two principal (s- and p-plane) radii.

    A single value describes an isotropic (spherical) wavefront, i.e., both
    principal radii equal that value; a ``(rho_s, rho_p)`` tuple describes a
    general astigmatic wavefront, with each element broadcastable against
    the paths' batch dimensions; :data:`None` describes a planar wavefront
    (this is a static, Python-level choice, not a traced value, so it is
    safe to branch on under :func:`jax.jit`). A ``(rho_s, s_hat, rho_p,
    p_hat)`` 4-tuple, as returned by
    :meth:`AbstractAntenna.wavefront_radii<differt.em.AbstractAntenna.wavefront_radii>`,
    is also accepted, for convenience; ``s_hat``/``p_hat`` are dropped, as
    no formula using this helper's output currently consumes wavefront
    orientation. A :class:`WavefrontState<differt.em.WavefrontState>` instance
    is also accepted.

    Returns:
        The ``(rho_s, rho_p)`` pair of principal radii, or :data:`None`
        for a planar wavefront.
    """
    if tx_wavefront_radii is None:
        return None
    if isinstance(tx_wavefront_radii, WavefrontState):
        return tx_wavefront_radii.radii[..., 0], tx_wavefront_radii.radii[..., 1]
    if isinstance(tx_wavefront_radii, tuple):
        if len(tx_wavefront_radii) == _ASTIGMATIC_TUPLE_LEN:
            rho_s, _s_hat, rho_p, _p_hat = tx_wavefront_radii
        else:
            rho_s, rho_p = tx_wavefront_radii
        return jnp.asarray(rho_s), jnp.asarray(rho_p)
    rho = jnp.asarray(tx_wavefront_radii)
    return rho, rho


@jax.jit
def _get_reflection_coefficients(
    n_r: Complex[Array, "*batch"],
    cos_theta_i: Float[Array, "*batch"],
    thickness: Float[Array, "*batch"],
    wavelength: Float[ArrayLike, "*#batch"],
) -> tuple[Complex[Array, "*batch"], Complex[Array, "*batch"]]:
    """
    Reflection off a slab, or an infinite half-space if ``thickness < 0`` (sentinel).

    Returns:
        The s and p reflection coefficients.
    """
    r_s_inf, r_p_inf = reflection_coefficients(n_r, cos_theta_i)
    (r_s_slab, r_p_slab), _ = slab_coefficients(
        n_r, cos_theta_i, jnp.maximum(thickness, 0.0), wavelength
    )

    use_slab = thickness >= 0.0
    r_s = jnp.where(use_slab, r_s_slab, r_s_inf)
    r_p = jnp.where(use_slab, r_p_slab, r_p_inf)
    return r_s, r_p


def _material_arrays(
    mesh: Mesh,
    radio_materials: Mapping[str, Material],
    frequency: Float[ArrayLike, "*#batch"],
) -> tuple[
    Complex[Array, "*batch num_materials"],
    Float[Array, " num_materials"],
    Bool[Array, "*batch num_materials"],
]:
    """Return per-material complex refractive index, thickness, and invalid-frequency mask.

    The refractive index and invalid-mask arrays have an extra (leading) batch
    dimension if ``frequency`` is not a scalar, since permittivity and
    conductivity are frequency-dependent; thickness is not.
    """
    frequency = jnp.asarray(frequency)
    if not mesh.material_names:
        dtype = jnp.result_type(frequency, jnp.float32)
        cdtype = jnp.complex128 if dtype == jnp.float64 else jnp.complex64
        return (
            jnp.empty((*frequency.shape, 0), dtype=cdtype),
            jnp.empty((0,), dtype=dtype),
            jnp.empty((*frequency.shape, 0), dtype=bool),
        )
    props = [
        radio_materials[mat_name].properties(frequency)
        for mat_name in mesh.material_names
    ]
    eta_r = jnp.stack([p[0] for p in props], axis=-1)
    conductivity = jnp.stack([p[1] for p in props], axis=-1)
    is_invalid = (eta_r < 1.0) | (conductivity < 0.0)
    thickness = jnp.array([
        radio_materials[mat_name].thickness
        if radio_materials[mat_name].thickness is not None
        else -1.0
        for mat_name in mesh.material_names
    ])
    omega = 2.0 * jnp.pi * frequency
    safe_eta_r = jnp.where(is_invalid, 1.0, eta_r)
    safe_cond = jnp.where(is_invalid, 0.0, conductivity)
    epsilon_complex = safe_eta_r - 1j * safe_cond / (omega[..., None] * epsilon_0)
    n_complex = jnp.sqrt(epsilon_complex)
    return n_complex, thickness, is_invalid


def _scattering_properties(
    mesh: Mesh,
    radio_materials: Mapping[str, Material],
) -> tuple[Float[Array, " num_materials"], Float[Array, " num_materials"]]:
    """Return per-material (scattering_coefficient, xpd_coefficient) arrays."""
    scattering_coefficient = jnp.array([
        radio_materials[mat_name].scattering_coefficient
        for mat_name in mesh.material_names
    ])
    xpd_coefficient = jnp.array([
        radio_materials[mat_name].xpd_coefficient for mat_name in mesh.material_names
    ])
    return scattering_coefficient, xpd_coefficient


def _scattering_pattern_values(
    mesh: Mesh,
    radio_materials: Mapping[str, Material],
    k_in: Float[Array, "*batch order 3"],
    k_out: Float[Array, "*batch order 3"],
    obj_normals: Float[Array, "*batch order 3"],
    mat_indices: Int[Array, "*batch order"],
) -> Float[Array, "*batch order"]:
    """Evaluate each material's (possibly distinct) scattering pattern on the shared per-bounce geometry, then select the per-bounce value.

    Each material may define its own
    :attr:`Material.scattering_pattern<differt.em._material.Material.scattering_pattern>`
    callable, so (unlike a plain per-material scalar) this cannot be
    reduced to a single array lookup: every material's pattern is
    evaluated on the full per-bounce geometry, then the result for the
    material actually hit at each bounce is selected.

    Returns:
        The per-bounce scattering pattern value.
    """
    f_s_per_material = jnp.stack(
        [
            jnp.asarray(
                radio_materials[mat_name].scattering_pattern(k_in, k_out, obj_normals)
            )
            for mat_name in mesh.material_names
        ],
        axis=-1,
    )
    return jnp.take_along_axis(f_s_per_material, mat_indices[..., None], axis=-1)[
        ..., 0
    ]


def _take_material_property(
    prop: Inexact[ArrayLike, "*#batch num_materials"]
    | Bool[ArrayLike, "*#batch num_materials"],
    mat_indices: Int[Array, "*batch order"],
) -> Array:
    """Gather a per-material property array at the given per-bounce material indices.

    Unlike a plain :func:`jax.numpy.take`, this correctly broadcasts a
    ``prop`` array that carries its own (e.g., frequency-dependent) batch
    dimension against the paths' batch dimension, before selecting one
    value per bounce.

    Returns:
        The gathered per-bounce property array.
    """
    prop_arr = jnp.asarray(prop)
    batch = jnp.broadcast_shapes(prop_arr.shape[:-1], mat_indices.shape[:-1])
    order = mat_indices.shape[-1]
    num_mats = prop_arr.shape[-1]
    prop_b = jnp.broadcast_to(prop_arr[..., None, :], (*batch, order, num_mats))
    idx_b = jnp.broadcast_to(mat_indices, (*batch, order))
    gathered = jnp.take_along_axis(prop_b, idx_b[..., None], axis=-1)
    return gathered[..., 0]


def _active_path_mask(paths: TracedPaths) -> Bool[Array, " *batch"]:
    """Return a boolean mask of active paths for runtime validation checks."""
    return paths.mask > 0.0 if paths.mask.dtype != jnp.bool_ else paths.mask


def _surface_interaction_geometry(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[Array, "*#batch"],
    radio_materials: Mapping[str, Material],
    *,
    mat_arrays: tuple[
        Complex[Array, "*#batch num_materials"],
        Float[Array, " num_materials"],
        Bool[Array, "*#batch num_materials"],
    ]
    | None = None,
    k: Float[Array, "*batch num_segments 3"] | None = None,
    interaction_type: InteractionType | None = None,
) -> tuple[
    Float[Array, "*batch num_segments 3"],
    Float[Array, "*batch order 3"],
    Float[Array, "*batch order 3"],
    Complex[Array, "*batch order"],
    Float[Array, "*batch order"],
    Float[Array, "*batch order"],
    Float[Array, "*#batch"],
    Int[Array, "*batch order"],
    Int[Array, "*batch order"],
]:
    """
    Shared per-bounce geometry/material extraction for surface interactions.

    Returns:
        A tuple of ``(k, k_in, obj_normals, n_r_val, thickness_val, cos_theta_i,
        wavelength, obj_indices, mat_indices)``.

    Raises:
        ValueError: If the mesh does not contain face materials.
    """
    if mesh.face_materials is None:
        msg = "Mesh must contain face materials to compute surface interactions."
        raise ValueError(msg)

    n_complex, thickness, is_invalid_mat = (
        _material_arrays(mesh, radio_materials, frequency)
        if mat_arrays is None
        else mat_arrays
    )

    obj_indices = jnp.clip(paths.objects[..., 1:-1], 0, max(mesh.num_triangles - 1, 0))
    mat_indices = jnp.take(mesh.face_materials, obj_indices, axis=0)
    obj_normals = jnp.take(mesh.normals, obj_indices, axis=0)

    if k is None:
        path_segments = jnp.diff(paths.vertices, axis=-2)
        k, _ = normalize(path_segments, keepdims=True)
    k_in = k[..., :-1, :]

    n_r_val = _take_material_property(n_complex, mat_indices)
    invalid_val = _take_material_property(is_invalid_mat, mat_indices)
    active_bounces = _active_path_mask(paths)[..., None] & (
        paths.interaction_types == interaction_type
        if interaction_type is not None
        else paths.interaction_types != InteractionType.NONE
    )
    n_r_val = eqx.error_if(
        n_r_val,
        jnp.any(invalid_val & active_bounces),
        "Material electrical properties are out of their valid frequency range "
        "(relative permittivity < 1 or conductivity < 0) for an active interaction.",
    )
    thickness_val = jnp.take(thickness, mat_indices, axis=0)
    cos_theta_i = jnp.sum(obj_normals * -k_in, axis=-1)
    wavelength = c / frequency

    return (
        k,
        k_in,
        obj_normals,
        n_r_val,
        thickness_val,
        cos_theta_i,
        wavelength,
        obj_indices,
        mat_indices,
    )


# The '*_matrix_core' functions below are the pure-array, JIT-compiled
# counterparts of 'GeometricFieldSolver.reflection_matrix'/'diffraction_matrix'/
# 'scattering_matrix'/'transmission_matrix': each corresponding method only
# ever calls its 'radio_materials'-touching helper(s) (above) eagerly, to
# extract concrete per-bounce property arrays, then delegates the actual
# (materials-independent) physics to one of these. This keeps 'radio_materials'
# (a plain, mutable 'Mapping', not a JAX pytree) from ever needing to cross a
# JIT boundary -- unlike the surrounding paths/mesh/frequency (and the
# already-extracted arrays), which are ordinary, safely-jittable pytrees.


@eqx.filter_jit
def _reflection_matrix_core(
    k: Float[Array, "*batch num_segments 3"],
    k_in: Float[Array, "*batch order 3"],
    obj_normals: Float[Array, "*batch order 3"],
    n_r_val: Complex[Array, "*batch order"],
    thickness_val: Float[Array, "*batch order"],
    cos_theta_i: Float[Array, "*batch order"],
    wavelength: Float[Array, "*#batch"],
    s_val: Float[Array, "*batch order"],
    theta_hat: Float[Array, "*batch num_segments 3"] | None = None,
    phi_hat: Float[Array, "*batch num_segments 3"] | None = None,
) -> Complex[Array, "*batch order 2 2"]:
    """
    Pure-array core of :meth:`GeometricFieldSolver.reflection_matrix`.

    Returns:
        One transition matrix per bounce.
    """
    k_out = k[..., 1:, :]

    (e_i_s, e_i_p), (e_r_s, e_r_p) = sp_directions(k_in, k_out, obj_normals)

    r_s, r_p = _get_reflection_coefficients(
        n_r_val, cos_theta_i, thickness_val, wavelength[..., None]
    )

    specular_factor = jnp.sqrt(jnp.clip(1.0 - s_val**2, 0.0, 1.0))
    r_s, r_p = r_s * specular_factor, r_p * specular_factor

    if theta_hat is None or phi_hat is None:
        theta_hat, phi_hat = _spherical_basis(k)
    theta_in, phi_in = theta_hat[..., :-1, :], phi_hat[..., :-1, :]
    theta_out, phi_out = theta_hat[..., 1:, :], phi_hat[..., 1:, :]

    in_rot = sp_rotation_matrix(theta_in, phi_in, e_i_s, e_i_p)
    out_rot = sp_rotation_matrix(e_r_s, e_r_p, theta_out, phi_out)

    return _diag_sandwich(out_rot, r_s, r_p, in_rot)


@eqx.filter_jit
def _scattering_matrix_core(
    k: Float[Array, "*batch num_segments 3"],
    k_in: Float[Array, "*batch order 3"],
    k_out: Float[Array, "*batch order 3"],
    obj_normals: Float[Array, "*batch order 3"],
    n_r_val: Complex[Array, "*batch order"],
    thickness_val: Float[Array, "*batch order"],
    cos_theta_i: Float[Array, "*batch order"],
    wavelength: Float[Array, "*#batch"],
    s_val: Float[Array, "*batch order"],
    xpd_val: Float[Array, "*batch order"],
    f_s: Float[Array, "*batch order"],
    triangle_vertices: Float[Array, "*batch order 3 3"],
    theta_hat: Float[Array, "*batch num_segments 3"] | None = None,
    phi_hat: Float[Array, "*batch num_segments 3"] | None = None,
) -> Complex[Array, "*batch order 2 2"]:
    """
    Pure-array core of :meth:`GeometricFieldSolver.scattering_matrix`.

    Returns:
        One transition matrix per bounce.
    """
    r_s, r_p = _get_reflection_coefficients(
        n_r_val, cos_theta_i, thickness_val, wavelength[..., None]
    )
    gamma_s, gamma_p = jnp.abs(r_s), jnp.abs(r_p)

    edge_1 = triangle_vertices[..., 1, :] - triangle_vertices[..., 0, :]
    edge_2 = triangle_vertices[..., 2, :] - triangle_vertices[..., 0, :]
    triangle_area = 0.5 * jnp.linalg.norm(jnp.cross(edge_1, edge_2), axis=-1)

    # Effective illuminated cross-section includes cos(theta_i); the 1/(s_in * s_out)
    # spherical spreading is supplied by propagate_wavefront / spreading_factor.
    cos_theta_i_pos = jnp.clip(cos_theta_i, 0.0, 1.0)
    radicand = jnp.maximum(f_s * cos_theta_i_pos * triangle_area, 0.0)
    rad_zero = radicand <= 0.0
    amplitude = s_val * jnp.where(
        rad_zero,
        jnp.zeros_like(radicand),
        jnp.sqrt(jnp.where(rad_zero, jnp.ones_like(radicand), radicand)),
    )
    a_s, a_p = amplitude * gamma_s, amplitude * gamma_p

    # Independent incident and scattered planes of incidence (non-specular k_out).
    (e_i_s, e_i_p), _ = sp_directions(k_in, k_in, obj_normals)
    (e_r_s, e_r_p), _ = sp_directions(k_out, k_out, obj_normals)

    if theta_hat is None or phi_hat is None:
        theta_hat, phi_hat = _spherical_basis(k)
    theta_in, phi_in = theta_hat[..., :-1, :], phi_hat[..., :-1, :]
    theta_out, phi_out = theta_hat[..., 1:, :], phi_hat[..., 1:, :]

    in_rot = sp_rotation_matrix(theta_in, phi_in, e_i_s, e_i_p)
    out_rot = sp_rotation_matrix(e_r_s, e_r_p, theta_out, phi_out)

    xpd_clamped = jnp.clip(xpd_val, 0.0, 1.0)
    sin_x = jnp.sqrt(jnp.where(xpd_clamped <= 0.0, 1.0, xpd_clamped))
    sin_x = jnp.where(xpd_clamped <= 0.0, 0.0, sin_x)
    cos_x = jnp.sqrt(jnp.where(xpd_clamped >= 1.0, 1.0, 1.0 - xpd_clamped))
    cos_x = jnp.where(xpd_clamped >= 1.0, 0.0, cos_x)
    j_xpd = jnp.stack(
        [jnp.stack([cos_x, -sin_x], axis=-1), jnp.stack([sin_x, cos_x], axis=-1)],
        axis=-2,
    )

    real_mat = jnp.matmul(
        out_rot,
        jnp.matmul(j_xpd, jnp.stack((a_s, a_p), axis=-1)[..., None] * in_rot),
    )
    return jax.lax.complex(real_mat, jnp.zeros_like(real_mat))


@eqx.filter_jit
def _transmission_matrix_core(
    paths: TracedPaths,
    k: Float[Array, "*batch num_segments 3"],
    k_in: Float[Array, "*batch order 3"],
    obj_normals: Float[Array, "*batch order 3"],
    n_r_val: Complex[Array, "*batch order"],
    thickness_val: Float[Array, "*batch order"],
    cos_theta_i: Float[Array, "*batch order"],
    wavelength: Float[Array, "*#batch"],
    theta_hat: Float[Array, "*batch num_segments 3"] | None = None,
    phi_hat: Float[Array, "*batch num_segments 3"] | None = None,
) -> Complex[Array, "*batch order 2 2"]:
    """
    Pure-array core of :meth:`GeometricFieldSolver.transmission_matrix`.

    Returns:
        One transition matrix per bounce.
    """
    is_transmission = (
        paths.interaction_types == InteractionType.TRANSMISSION
    ) & _active_path_mask(paths)[..., None]
    thickness_val = eqx.error_if(
        thickness_val,
        jnp.any((thickness_val < 0.0) & is_transmission),
        "Materials used in a TRANSMISSION interaction must have a finite "
        "'thickness' set (e.g., Material(..., thickness=0.1)); materials "
        "default to an infinite half-space (thickness=None), which is "
        "meaningless for transmission.",
    )
    thickness_val = jnp.maximum(thickness_val, 0.0)

    (e_i_s, e_i_p), _ = sp_directions(k_in, k_in, obj_normals)

    _, (t_s, t_p) = slab_coefficients(
        n_r_val, cos_theta_i, thickness_val, wavelength[..., None]
    )

    if theta_hat is None or phi_hat is None:
        theta_hat, phi_hat = _spherical_basis(k)
    theta_in, phi_in = theta_hat[..., :-1, :], phi_hat[..., :-1, :]

    in_rot = sp_rotation_matrix(theta_in, phi_in, e_i_s, e_i_p)
    out_rot = sp_rotation_matrix(e_i_s, e_i_p, theta_in, phi_in)

    return _diag_sandwich(out_rot, t_s, t_p, in_rot)


@eqx.filter_jit
def _diffraction_matrix_core(
    paths: TracedPaths,
    mesh: Mesh,
    frequency: Float[Array, "*#batch"],
    n_complex: Complex[Array, "*#freq_batch num_materials"],
    thickness: Float[Array, " num_materials"],
    is_invalid_mat: Bool[Array, "*#freq_batch num_materials"],
    resolved_tx_wf: Float[ArrayLike, "*#batch"]
    | tuple[Float[ArrayLike, "*#batch"], Float[ArrayLike, "*#batch"]]
    | tuple[
        Float[ArrayLike, "*#batch"],
        Float[ArrayLike, "*#batch 3"],
        Float[ArrayLike, "*#batch"],
        Float[ArrayLike, "*#batch 3"],
    ]
    | WavefrontState
    | None,
    k: Float[Array, "*batch num_segments 3"] | None = None,
    s: Float[Array, "*batch num_segments 1"] | None = None,
    theta_hat: Float[Array, "*batch num_segments 3"] | None = None,
    phi_hat_sph: Float[Array, "*batch num_segments 3"] | None = None,
    pw: PathWavefront | None = None,
) -> Complex[Array, "*batch order 2 2"]:
    """
    Pure-array core of :meth:`GeometricFieldSolver.diffraction_matrix`.

    Returns:
        One transition matrix per bounce.
    """
    n0_he, nn_he, e_hat_he, primn_he = mesh._wedge_static_geometry()  # ruff: ignore[private-member-access]
    wedge_angles_he = mesh.wedge_angles

    max_he = max(3 * mesh.num_triangles - 1, 0)
    half_edge_idx = jnp.clip(paths.objects[..., 1:-1], 0, max_he)
    prim0_idx, local_edge_idx = (
        half_edge_idx // 3,
        half_edge_idx % 3,
    )

    n0 = n0_he[prim0_idx, local_edge_idx]
    nn = nn_he[prim0_idx, local_edge_idx]
    e_hat = e_hat_he[prim0_idx, local_edge_idx]
    prim0 = prim0_idx
    primn = primn_he[prim0_idx, local_edge_idx]
    wedge_n = wedge_angles_he[prim0_idx, local_edge_idx]

    if k is None or s is None:
        path_segments = jnp.diff(paths.vertices, axis=-2)
        k, s = normalize(path_segments, keepdims=True)
    k_in = k[..., :-1, :]
    k_out = k[..., 1:, :]
    s_seg = s[..., 0]

    # Orient the 0-/n-face labeling per bounce, based on the
    # incident ray's propagation direction, so that the 0-face is the
    # one actually illuminated by the incident ray.
    swap = jnp.sum(k_in * n0, axis=-1) > 0.0
    n0, nn = jnp.where(swap[..., None], nn, n0), jnp.where(swap[..., None], n0, nn)
    e_hat = jnp.where(swap[..., None], -e_hat, e_hat)
    prim0, primn = jnp.where(swap, primn, prim0), jnp.where(swap, prim0, primn)

    t0_hat, _ = normalize(jnp.cross(n0, e_hat))

    ki_dot_e = jnp.sum(k_in * e_hat, axis=-1, keepdims=True)
    ki_proj, _ = normalize(k_in - ki_dot_e * e_hat)
    ko_dot_e = jnp.sum(k_out * e_hat, axis=-1, keepdims=True)
    ko_proj, _ = normalize(k_out - ko_dot_e * e_hat)

    # Smooth atan2-based angles in [0, 2*pi) avoiding arccos/sign discontinuities.
    phi_prime = _angle_on_0_2pi(
        -jnp.sum(ki_proj * t0_hat, axis=-1),
        -jnp.sum(ki_proj * n0, axis=-1),
    )
    phi = _angle_on_0_2pi(
        jnp.sum(ko_proj * t0_hat, axis=-1),
        jnp.sum(ko_proj * n0, axis=-1),
    )

    cos_beta_0_sq = jnp.clip(jnp.sum(k_in * e_hat, axis=-1) ** 2, 0.0, 1.0)
    sin_beta_0_sq = jnp.maximum(1.0 - cos_beta_0_sq, 0.0)
    sin_zero = sin_beta_0_sq <= _SIN_BETA_ZERO_TOL
    sin_beta_0 = jnp.where(
        sin_zero,
        jnp.zeros_like(sin_beta_0_sq),
        jnp.sqrt(jnp.where(sin_zero, jnp.ones_like(sin_beta_0_sq), sin_beta_0_sq)),
    )

    # Cumulative distance from each bounce j to the next DIFFRACTION/SCATTERING
    # bounce (or RX if none follows), matching multi-bounce UTD propagation.
    order = paths.order
    s_after_list: list[Float[Array, " *batch"]] = [s_seg[..., order]] * order
    running_s = s_seg[..., order]
    for j in range(order - 1, -1, -1):
        s_after_list[j] = running_s
        kind_j = paths.interaction_types[..., j]
        resets_j = (kind_j == InteractionType.DIFFRACTION) | (
            kind_j == InteractionType.SCATTERING
        )
        running_s = jnp.where(resets_j, s_seg[..., j], running_s + s_seg[..., j])
    s_after_arr = jnp.stack(s_after_list, axis=-1)

    if pw is None:
        pw = propagate_wavefront(paths, mesh, resolved_tx_wf)
    rho_1_i = pw.incident_radii[..., 0]
    rho_2_i = pw.incident_radii[..., 1]
    rho_e_i = pw.incident_radii[..., 2]

    # Formulate L using curvatures kappa = 1/rho (McNamara Eq. 6.25), handling
    # planar, spherical, astigmatic, and multi-bounce chains uniformly.
    c1 = safe_divide(1.0, rho_1_i)
    c2 = safe_divide(1.0, rho_2_i)
    ce = safe_divide(1.0, rho_e_i)
    denominator = (1.0 + s_after_arr * c1) * (1.0 + s_after_arr * c2)
    numerator = s_after_arr * (1.0 + s_after_arr * ce)
    L = safe_divide(numerator, denominator) * sin_beta_0_sq  # ruff: ignore[non-lowercase-variable-in-function]

    mat0_idx = jnp.take(mesh.face_materials, prim0, axis=0)
    matn_idx = jnp.take(mesh.face_materials, primn, axis=0)
    n_r_o = _take_material_property(n_complex, mat0_idx)
    n_r_n = _take_material_property(n_complex, matn_idx)
    invalid_o = _take_material_property(is_invalid_mat, mat0_idx)
    invalid_n = _take_material_property(is_invalid_mat, matn_idx)
    active_diff = (
        paths.interaction_types == InteractionType.DIFFRACTION
    ) & _active_path_mask(paths)[..., None]
    n_r_o = eqx.error_if(
        n_r_o,
        jnp.any((invalid_o | invalid_n) & active_diff),
        "Material electrical properties are out of their valid frequency range "
        "(relative permittivity < 1 or conductivity < 0) for an active diffraction.",
    )
    d_o = jnp.take(thickness, mat0_idx, axis=0)
    d_n = jnp.take(thickness, matn_idx, axis=0)

    k_freq = 2.0 * jnp.pi * frequency[..., None] / c
    wavenumber = jnp.broadcast_to(
        k_freq, jnp.broadcast_shapes(k_freq.shape, wedge_n.shape)
    )
    D_s, D_h = diffraction_coefficients(  # ruff: ignore[non-lowercase-variable-in-function]
        wavenumber,
        wedge_n,
        phi_prime,
        phi,
        L,
        sin_beta_0=sin_beta_0,
        n_r_o=n_r_o,
        n_r_n=n_r_n,
        d_o=d_o,
        d_n=d_n,
    )

    phi_hat_prime, _ = normalize(jnp.cross(k_in, e_hat))
    tau_hat_prime, _ = normalize(jnp.cross(phi_hat_prime, k_in))
    phi_hat_d, _ = normalize(jnp.cross(k_out, e_hat))
    phi_hat_d = -phi_hat_d
    tau_hat_d, _ = normalize(jnp.cross(phi_hat_d, k_out))

    if theta_hat is None or phi_hat_sph is None:
        theta_hat, phi_hat_sph = _spherical_basis(k)
    theta_in, phi_in = theta_hat[..., :-1, :], phi_hat_sph[..., :-1, :]
    theta_out, phi_out = theta_hat[..., 1:, :], phi_hat_sph[..., 1:, :]

    # McNamara Eq. (6.16): E^d_{beta_0} = -D_s E^i_{beta_0'}, E^d_{phi} = -D_h E^i_{phi'}.
    in_rot = sp_rotation_matrix(theta_in, phi_in, tau_hat_prime, phi_hat_prime)
    out_rot = sp_rotation_matrix(tau_hat_d, phi_hat_d, theta_out, phi_out)

    return _diag_sandwich(out_rot, -D_s, -D_h, in_rot)


class AbstractFieldSolver(eqx.Module):
    """
    Abstract base class for all EM field solvers.

    A field solver computes the received complex field(s) from a set of
    paths (however they were obtained) and the geometry/materials they
    interacted with.

    This mirrors the path solver hierarchy
    (:class:`AbstractPathSolver<differt.geometry.AbstractPathSolver>`):
    subclasses are expected to target a specific kind of paths, e.g.,
    :class:`GeometricFieldSolver` for
    :class:`TracedPaths<differt.geometry.TracedPaths>`, or, in the future,
    a solver for :class:`LaunchedPaths<differt.geometry.LaunchedPaths>`.
    """

    @abc.abstractmethod
    def compute_fields(
        self,
        paths: Any,
        mesh: Mesh,
        frequency: Float[ArrayLike, "*#batch"],
    ) -> Complex[Array, "*batch"]:
        """
        Compute the received complex fields for the given paths.

        Solver-specific configuration (e.g., antenna polarization, radio
        materials) belongs on the solver instance itself, as attributes,
        rather than as extra arguments here -- see, e.g.,
        :class:`GeometricFieldSolver`'s attributes.

        Args:
            paths: The paths.
            mesh: The triangle mesh of the scene.
            frequency: The operating frequency (or frequencies) in Hz.

        Returns:
            The received complex fields.
        """


class GeometricFieldSolver(AbstractFieldSolver):
    r"""
    Computes fields for :class:`TracedPaths<differt.geometry.TracedPaths>`.

    This solver combines a transmitter excitation, one 2x2 dyadic
    transition (Jones) matrix per interaction along each path, and a
    receiver projection, following Geometrical Optics (GO) and the
    Uniform Theory of Diffraction (UTD), see :mod:`differt.em`.

    To support an additional :class:`InteractionType`, subclass this
    solver, override the matching ``*_matrix`` method (e.g.,
    :meth:`diffraction_matrix`), and add the corresponding member to
    :attr:`supported_interaction_types`. Both steps are required: the
    latter is what lets :meth:`transition_matrices` stay
    :func:`jax.jit`-compatible, as it decides, from a plain Python
    (i.e., non-traced) set, which of the ``*_matrix`` methods to call,
    rather than branching on the (traced) contents of
    :attr:`TracedPaths.interaction_types<differt.geometry.TracedPaths.interaction_types>`.

    Solver-specific configuration (:attr:`tx_polarization`,
    :attr:`rx_polarization`, :attr:`radio_materials`,
    :attr:`tx_wavefront_radii`) lives on the solver instance itself, as
    plain attributes -- mirroring
    :class:`AbstractPathSolver<differt.geometry.AbstractPathSolver>` and
    its subclasses (e.g.,
    :class:`ExhaustivePathTracer<differt.geometry.ExhaustivePathTracer>`)
    -- rather than being passed as keyword arguments at call time; every
    ``*_matrix`` method, :meth:`transition_matrices`,
    :meth:`compute_fields`, and :meth:`spreading_factor` therefore only
    take ``(paths, mesh, frequency)`` (the per-call data), reading their
    configuration from ``self``.

    Examples:
        .. code-block:: python

            from differt.em import (
                GeometricFieldSolver,
                InteractionType,
                compute_received_fields,
            )


            class MyFieldSolver(GeometricFieldSolver):
                supported_interaction_types = frozenset({
                    InteractionType.REFLECTION,
                    InteractionType.DIFFRACTION,
                })

                def diffraction_matrix(
                    self, paths, mesh, frequency
                ): ...  # your implementation, using 'self.radio_materials' etc.


            fields = compute_received_fields(
                paths, mesh, frequency, solver=MyFieldSolver()
            )

    Note:
        Unlike Sionna RT, which only supports a point source (equivalently,
        a wavefront that is already spherical, with a radius of curvature
        equal to the geometric distance traveled), this solver supports a
        **non-planar** incident wavefront at the transmitter, via the
        :attr:`tx_wavefront_radii` attribute, used internally by
        :meth:`compute_fields`,
        :meth:`transition_matrices`, :meth:`diffraction_matrix`, and
        :meth:`spreading_factor` (all overridable). It accepts either a
        single value, for an isotropic (spherical) wavefront, a
        ``(rho_s, rho_p)`` tuple, for a general **astigmatic** wavefront
        with unequal principal radii along the s- and p-planes, or
        :data:`None`, for a **planar** wavefront: a chain of flat-mirror
        reflections and/or transmissions leaves both principal radii
        unchanged (only the *total* path length, plus each of
        ``rho_s``/``rho_p``, matters, regardless of order), since neither
        interaction does anything but fold the ray direction (for a flat
        mirror) or leave it unchanged (for a thin transmitting slab).

        An astigmatic ``tx_wavefront_radii`` combined with at most one
        diffraction interaction anywhere along the path is **not**
        currently supported (and raises at runtime, via
        :func:`equinox.error_if`): computing the diffraction point's
        edge-fixed radius of curvature would require tracking the
        wavefront's principal-axis orientation along the path, not just
        its two radii. For a single *isotropic* radius (or a planar
        wavefront), the existing behavior is unchanged: the UTD distance
        parameter and the post-diffraction (cylindrical) spreading factor
        both use the *cumulative* path length up to the diffraction
        point, plus ``tx_wavefront_radii``. This also only tracks the
        wavefront up to the first diffraction: a path with a diffraction
        bounce followed by further interactions would, in general, need
        to track the diffracted wavefront's curvature onward, since
        diffraction turns even an initially-spherical wavefront
        astigmatic; :func:`L_i<differt.em.L_i>` already accepts the
        general astigmatic case (``rho_1_i``, ``rho_2_i``, ``rho_e_i``)
        for whoever wants to extend :meth:`diffraction_matrix` that far.
        Sionna RT has no equivalent feature to compare against;
        ``tx_wavefront_radii``'s correctness instead rests on the
        geometric argument above (also checked against the equivalent of
        physically moving the transmitter back by
        ``tx_wavefront_radii``, see the test suite).

        When :attr:`tx_polarization` is set to an
        :class:`AbstractAntenna<differt.em.AbstractAntenna>` instance, its own
        :meth:`AbstractAntenna.wavefront_radii<differt.em.AbstractAntenna.wavefront_radii>`
        is used *instead of* :attr:`tx_wavefront_radii`.
    """

    supported_interaction_types: ClassVar[frozenset[InteractionType]] = frozenset({
        InteractionType.REFLECTION,
        InteractionType.DIFFRACTION,
        InteractionType.TRANSMISSION,
        InteractionType.SCATTERING,
    })
    """The interaction types handled by :meth:`transition_matrices`.

    Subclasses adding support for a new interaction type must add the
    corresponding member here, in addition to overriding the matching
    ``*_matrix`` method.
    """

    tx_polarization: Any = "V"
    """The transmitter antenna polarization or pattern.

    Either ``"V"``, ``"H"``, a Jones vector, or an
    :class:`AbstractAntenna<differt.em.AbstractAntenna>` (that provides ``.fields(...)``
    and ``.wavefront_radii(...)``).

    To model different antennas across a scene, pass a single antenna
    instance whose array fields carry their own batch dimension,
    broadcastable against the paths' batch dimensions -- either one
    antenna model shared by every transmitter, or one antenna model per
    transmitter (:class:`AbstractAntenna<differt.em.AbstractAntenna>` is a
    :class:`equinox.Module`, so this works out of the box).

    When this is an :class:`AbstractAntenna<differt.em.AbstractAntenna>` instance, its
    :meth:`AbstractAntenna.wavefront_radii<differt.em.AbstractAntenna.wavefront_radii>`
    is used *instead of* :attr:`tx_wavefront_radii` (which only serves as
    a fallback for a plain polarization string/vector, since those carry
    no wavefront-curvature information of their own); its
    :attr:`~BaseAntenna.frequency` is also used by
    :func:`compute_received_fields<differt.em.compute_received_fields>`
    when no ``frequency`` is passed explicitly.
    """
    rx_polarization: Any = "V"
    """The receiver antenna polarization or pattern. See :attr:`tx_polarization`."""
    radio_materials: Mapping[str, Material] | None = None
    """The mapping of material properties.

    Defaults to :data:`materials<differt.em._material.materials>` when
    left to :data:`None`.
    """
    tx_wavefront_radii: (
        Float[ArrayLike, "*#batch"]
        | tuple[Float[ArrayLike, "*#batch"], Float[ArrayLike, "*#batch"]]
        | WavefrontState
        | None
    ) = 0.0
    r"""The radius (or radii) of curvature of the incident wavefront at the transmitter.

    For a non-planar (near-field) source. This is a distance, and ``0``
    and :data:`None` are its two opposite limits, *not* two ways of
    saying the same thing: ``0`` (the default) is the near-distance
    limit, an ideal point source located exactly at the transmitter,
    matching Sionna RT's implicit assumption; :data:`None` is the
    far-distance limit (:math:`\rho_0 \to \infty`), an ideal plane wave,
    e.g., a source far enough away that its curvature is negligible --
    see :class:`AbstractFarFieldAntenna<differt.em.AbstractFarFieldAntenna>`. Either of
    those, a single finite value (spherical wavefront), or a
    ``(rho_s, rho_p)`` tuple (astigmatic wavefront, with unequal
    principal radii along the s- and p-planes) may be passed. Ignored when
    :attr:`tx_polarization` is an :class:`AbstractAntenna<differt.em.AbstractAntenna>`
    instance -- see :attr:`tx_polarization`.
    """
    interaction_matrices: (
        Mapping[
            InteractionType | int,
            Any,
        ]
        | None
    ) = eqx.field(default=None, static=True)
    """Optional mapping of custom interaction matrix functions.

    Keyed by :class:`~differt.em.InteractionType` (or integer). Overrides or
    extends the built-in interaction matrix methods (such as
    :meth:`reflection_matrix`, :meth:`diffraction_matrix`, :meth:`scattering_matrix`,
    :meth:`transmission_matrix`, :meth:`ris_matrix`) without subclassing.
    """

    @property
    def _radio_materials(self) -> Mapping[str, Material]:
        """:attr:`radio_materials`, falling back to :data:`materials<differt.em._material.materials>`."""
        return self.radio_materials if self.radio_materials is not None else materials

    def _resolve_tx_wavefront_radii(
        self,
        paths: TracedPaths,
    ) -> (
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
    ):
        """
        Resolve the effective wavefront radius (or radii) for the given paths.

        Uses ``self.tx_polarization.wavefront_radii(k_hat)`` (with
        ``k_hat`` the direction of each path's first segment) whenever
        :attr:`tx_polarization` is an :class:`AbstractAntenna<differt.em.AbstractAntenna>`
        (or, more precisely, provides a ``wavefront_radii`` method),
        falling back to :attr:`tx_wavefront_radii` otherwise.

        Returns:
            The value to pass to :func:`_wavefront_radii`.
        """
        if hasattr(self.tx_polarization, "wavefront_radii"):
            path_segments = jnp.diff(paths.vertices, axis=-2)
            k_hat = normalize(path_segments, keepdims=True)[0][..., 0, :]
            return self.tx_polarization.wavefront_radii(k_hat)
        return self.tx_wavefront_radii

    def reflection_matrix(
        self,
        paths: TracedPaths,
        mesh: Mesh,
        frequency: Float[ArrayLike, "*#batch"],
    ) -> Complex[Array, "*batch order 2 2"]:
        """
        Compute the per-bounce reflection transition matrix, for every bounce.

        The reflection coefficients are obtained from
        :func:`reflection_coefficients<differt.em.reflection_coefficients>`
        (or the thin-slab variant thereof, when the material has a
        finite thickness), then expressed in the local (theta, phi)
        spherical basis of the incoming and outgoing ray segments.

        Args:
            paths: The paths.
            mesh: The triangle mesh of the scene.
            frequency: The operating frequency (or frequencies) in Hz.

        Returns:
            One transition matrix per bounce.
        """
        frequency = jnp.asarray(frequency)
        (
            k,
            k_in,
            obj_normals,
            n_r_val,
            thickness_val,
            cos_theta_i,
            wavelength,
            _obj_indices,
            mat_indices,
        ) = _surface_interaction_geometry(
            paths,
            mesh,
            frequency,
            self._radio_materials,
            interaction_type=InteractionType.REFLECTION,
        )

        # If the material also has a nonzero 'scattering_coefficient' (S),
        # a fraction S^2 of the reflected power is diverted to diffuse
        # scattering (see 'scattering_matrix'); reduce the specular
        # amplitude accordingly to conserve energy between the two.
        scattering_coefficient, _ = _scattering_properties(mesh, self._radio_materials)
        s_val = _take_material_property(scattering_coefficient, mat_indices)

        return _reflection_matrix_core(
            k, k_in, obj_normals, n_r_val, thickness_val, cos_theta_i, wavelength, s_val
        )

    def diffraction_matrix(
        self,
        paths: TracedPaths,
        mesh: Mesh,
        frequency: Float[ArrayLike, "*#batch"],
    ) -> Complex[Array, "*batch order 2 2"]:
        r"""
        Compute the per-bounce diffraction transition matrix, for every bounce.

        Implements the Uniform Theory of Diffraction (UTD), via
        :func:`diffraction_coefficients<differt.em.diffraction_coefficients>`,
        for a wedge formed by two adjacent mesh faces. The convention for a
        ``DIFFRACTION`` bounce is that :attr:`TracedPaths.objects
        <differt.geometry.TracedPaths.objects>` holds a flat *half-edge*
        index ``3 * triangle_index + local_edge_index`` (``local_edge_index``
        being 0, 1, or 2), matching Sionna RT's own wedge addressing and
        :attr:`Mesh.wedge_angles<differt.geometry.Mesh.wedge_angles>`'s
        ``(num_triangles, 3)`` shape — unlike ``REFLECTION``/``TRANSMISSION``,
        which index a plain *triangle*. This (rather than
        :attr:`Mesh.diffraction_edges<differt.geometry.Mesh.diffraction_edges>`,
        which deduplicates shared edges via a non-:func:`jax.jit`-compatible
        :func:`~jax.numpy.unique`) keeps this method :func:`jax.jit`-compatible.

        The wedge-face reflection coefficients (used for the shadow- and
        reflection-boundary terms) use the same finite-thickness slab model
        as :meth:`reflection_matrix`, matching Sionna RT's dielectric-wedge
        diffraction model.

        The transmitter's non-planar wavefront (:attr:`tx_wavefront_radii`,
        or the value returned by
        :meth:`AbstractAntenna.wavefront_radii<differt.em.AbstractAntenna.wavefront_radii>`
        when :attr:`tx_polarization` is an
        :class:`AbstractAntenna<differt.em.AbstractAntenna>`) only affects a
        ``DIFFRACTION`` bounce that is the *first* interaction along a
        path; see the note in :class:`GeometricFieldSolver`. :data:`None`
        (a planar wavefront, the :math:`\rho_0 \to \infty` limit) uses the
        well-known plane-wave-incidence distance parameter formula, rather
        than evaluating the general one at :math:`\rho_0 \to \infty` (which
        would give a 0/0 division); an astigmatic ``(rho_s, rho_p)`` tuple
        (or a :class:`~differt.em.WavefrontState`) is instead handled via
        curvature transport through :func:`propagate_wavefront<differt.em.propagate_wavefront>`
        -- see :meth:`spreading_factor`.

        Args:
            paths: The paths.
            mesh: The triangle mesh of the scene.
            frequency: The operating frequency (or frequencies) in Hz.

        Returns:
            One transition matrix per bounce.

        Raises:
            ValueError: If the mesh does not contain face materials.
        """
        if mesh.face_materials is None:
            msg = "Mesh must contain face materials to compute diffraction."
            raise ValueError(msg)

        frequency = jnp.asarray(frequency)
        n_complex, thickness, is_invalid_mat = _material_arrays(
            mesh, self._radio_materials, frequency
        )
        resolved_tx_wf = self._resolve_tx_wavefront_radii(paths)

        return _diffraction_matrix_core(
            paths,
            mesh,
            frequency,
            n_complex,
            thickness,
            is_invalid_mat,
            resolved_tx_wf,
        )

    def scattering_matrix(
        self,
        paths: TracedPaths,
        mesh: Mesh,
        frequency: Float[ArrayLike, "*#batch"],
    ) -> Complex[Array, "*batch order 2 2"]:
        r"""
        Compute the per-bounce diffuse scattering transition matrix, for every bounce.

        Implements a Lambertian rough-surface scattering model, following
        Degli-Esposti's directive model (as also used by Sionna RT's
        ``RadioMaterial``), adapted to DiffeRT's exact/deterministic path
        model:

        .. warning::

            Sionna RT's scattering model is defined in terms of a Monte
            Carlo ray-tube solid angle :math:`\Omega`, which has no
            equivalent for a single, deterministic point-to-point path.
            This method instead uses the solid angle subtended by the
            scattering triangle, as seen from the next path vertex,
            :math:`\mathrm{d}A / s^2`, as a geometrically-motivated
            substitute (:math:`\mathrm{d}A` being the triangle's area and
            :math:`s` the distance to the next vertex). This is a
            physically-motivated but distinct adaptation: because Sionna
            RT's model is stochastic, this method should **not** be
            expected to numerically match its output for a single path,
            only in a statistical (many-samples) sense.

        Given the specular reflection coefficients :math:`r_s, r_p`
        (:meth:`reflection_matrix`, ignoring the scattering-coefficient
        energy reduction) and the incident and scattered directions
        :math:`\hat{k}_i, \hat{k}_o`, the per-polarization scattered
        amplitude is:

        .. math::
            a_{s,p} = S \sqrt{f_s(\hat{k}_i, \hat{k}_o, \hat{n}) \frac{\mathrm{d}A}{s^2}} \, |r_{s,p}|,

        where :math:`S` is
        :attr:`Material.scattering_coefficient<differt.em._material.Material.scattering_coefficient>`
        and :math:`f_s` is the material's
        :attr:`Material.scattering_pattern<differt.em._material.Material.scattering_pattern>`
        (normalized so that its integral over the hemisphere is 1),
        which defaults to
        :class:`LambertianPattern<differt.em._material.LambertianPattern>`,
        :math:`f_s(\hat{k}_i, \hat{k}_o, \hat{n}) = \max(\hat{n}\cdot\hat{k}_o, 0) / \pi`.
        A custom (e.g., directive) pattern can be set per-material by
        subclassing
        :class:`AbstractScatteringPattern<differt.em._material.AbstractScatteringPattern>`.
        A final rotation mixes the s and p channels according to
        :attr:`Material.xpd_coefficient<differt.em._material.Material.xpd_coefficient>`.

        Args:
            paths: The paths.
            mesh: The triangle mesh of the scene.
            frequency: The operating frequency (or frequencies) in Hz.

        Returns:
            One transition matrix per bounce.
        """
        frequency = jnp.asarray(frequency)
        (
            k,
            k_in,
            obj_normals,
            n_r_val,
            thickness_val,
            cos_theta_i,
            wavelength,
            obj_indices,
            mat_indices,
        ) = _surface_interaction_geometry(
            paths,
            mesh,
            frequency,
            self._radio_materials,
            interaction_type=InteractionType.SCATTERING,
        )
        k_out = k[..., 1:, :]

        scattering_coefficient, xpd_coefficient = _scattering_properties(
            mesh, self._radio_materials
        )
        s_val = _take_material_property(scattering_coefficient, mat_indices)
        xpd_val = _take_material_property(xpd_coefficient, mat_indices)
        f_s = _scattering_pattern_values(
            mesh, self._radio_materials, k_in, k_out, obj_normals, mat_indices
        )
        triangle_vertices = jnp.take(mesh.triangle_vertices, obj_indices, axis=0)

        return _scattering_matrix_core(
            k,
            k_in,
            k_out,
            obj_normals,
            n_r_val,
            thickness_val,
            cos_theta_i,
            wavelength,
            s_val,
            xpd_val,
            f_s,
            triangle_vertices,
        )

    def transmission_matrix(
        self,
        paths: TracedPaths,
        mesh: Mesh,
        frequency: Float[ArrayLike, "*#batch"],
    ) -> Complex[Array, "*batch order 2 2"]:
        """
        Compute the per-bounce transmission transition matrix, for every bounce.

        This is a **thin-surface** transmission model: the transmitting
        object is treated as a single dielectric slab whose thickness is
        read from :attr:`Material.thickness<differt.em._material.Material.thickness>`
        (accounting for multiple internal reflections in closed form, per
        ITU-R P.2040-3 eq. 43b/44), evaluated at the incidence angle and
        combined coherently. This matches Sionna RT's
        ``RadioMaterial``/``ITURadioMaterial`` transmission model, and, as
        in Sionna RT, the ray direction is **not** bent by refraction (the
        wall is assumed thin enough that the geometric deflection is
        negligible); only the field amplitude/phase are affected.

        This is a deliberate simplification, not an architectural
        constraint: a **volumetric** transmission model, where the
        effective thickness is instead derived from where a ray enters and
        exits a solid object's geometry (rather than from a fixed
        per-material property), can be added later as a sibling
        implementation, by overriding this method in a subclass.

        Args:
            paths: The paths.
            mesh: The triangle mesh of the scene.
            frequency: The operating frequency (or frequencies) in Hz.

        Returns:
            One transition matrix per bounce.
        """
        frequency = jnp.asarray(frequency)
        k, k_in, obj_normals, n_r_val, thickness_val, cos_theta_i, wavelength, _, _ = (
            _surface_interaction_geometry(
                paths,
                mesh,
                frequency,
                self._radio_materials,
                interaction_type=InteractionType.TRANSMISSION,
            )
        )

        return _transmission_matrix_core(
            paths, k, k_in, obj_normals, n_r_val, thickness_val, cos_theta_i, wavelength
        )

    def ris_matrix(
        self,
        paths: TracedPaths,
        mesh: Mesh,
        frequency: Float[ArrayLike, "*#batch"],
    ) -> Complex[Array, "*batch order 2 2"]:
        """
        Compute the per-bounce RIS (Reconfigurable Intelligent Surface) transition matrix.

        .. warning::

            Not implemented yet. Subclasses can override this method to provide custom RIS physics.

        Args:
            paths: The paths.
            mesh: The triangle mesh of the scene.
            frequency: The operating frequency (or frequencies) in Hz.

        Raises:
            NotImplementedError: Unconditionally, as RIS modeling is reserved for future implementation.
        """
        msg = "RIS matrix computation is not implemented yet. Override 'ris_matrix' in a subclass."
        raise NotImplementedError(msg)

    def _transition_matrices_with_context(
        self,
        paths: TracedPaths,
        mesh: Mesh,
        frequency: Float[Array, "*#batch"],
        *,
        k: Float[Array, "*batch num_segments 3"] | None = None,
        s: Float[Array, "*batch num_segments 1"] | None = None,
        theta_hat: Float[Array, "*batch num_segments 3"] | None = None,
        phi_hat: Float[Array, "*batch num_segments 3"] | None = None,
        pw: PathWavefront | None = None,
        resolved_tx_wf: Any = None,
        has_resolved_wf: bool = False,
    ) -> Complex[Array, "*batch order 2 2"]:
        """Compute per-bounce transition matrices reusing precomputed ray geometry and materials.

        Returns:
            Per-bounce 2x2 Jones transition matrices.
        """
        interaction_types = paths.interaction_types
        custom = self.interaction_matrices or {}
        hooks: dict[InteractionType | int, Any] = {
            InteractionType.REFLECTION: self.reflection_matrix,
            InteractionType.DIFFRACTION: self.diffraction_matrix,
            InteractionType.SCATTERING: self.scattering_matrix,
            InteractionType.TRANSMISSION: self.transmission_matrix,
            InteractionType.RIS: self.ris_matrix,
        }
        supported = self.supported_interaction_types
        if custom:
            hooks.update(custom)
            supported = supported | frozenset(custom.keys())

        dtype = jnp.result_type(paths.vertices, frequency)
        cdtype = jnp.complex128 if dtype == jnp.float64 else jnp.complex64
        batch = jnp.broadcast_shapes(interaction_types.shape[:-1], frequency.shape)
        mat = jnp.broadcast_to(
            jnp.eye(2, dtype=cdtype), (*batch, interaction_types.shape[-1], 2, 2)
        )
        covered = jnp.zeros(interaction_types.shape, dtype=bool)

        cls = type(self)
        default_builtins = {
            InteractionType.REFLECTION: (
                InteractionType.REFLECTION not in custom
                and cls.reflection_matrix is GeometricFieldSolver.reflection_matrix
            ),
            InteractionType.DIFFRACTION: (
                InteractionType.DIFFRACTION not in custom
                and cls.diffraction_matrix is GeometricFieldSolver.diffraction_matrix
            ),
            InteractionType.SCATTERING: (
                InteractionType.SCATTERING not in custom
                and cls.scattering_matrix is GeometricFieldSolver.scattering_matrix
            ),
            InteractionType.TRANSMISSION: (
                InteractionType.TRANSMISSION not in custom
                and cls.transmission_matrix is GeometricFieldSolver.transmission_matrix
            ),
        }
        is_traced_types = isinstance(interaction_types, jax.core.Tracer)
        if is_traced_types:
            active_supported = supported
        else:
            present_codes = {int(x) for x in np.unique(np.asarray(interaction_types))}
            active_supported = frozenset(
                it for it in supported if int(it) in present_codes
            )

        uses_any_default = any(
            default_builtins.get(it, False) for it in active_supported
        )

        mat_arrays = None
        scat_props = None
        if uses_any_default and mesh.face_materials is not None and mesh.material_names:
            mat_arrays = _material_arrays(mesh, self._radio_materials, frequency)
            if (
                InteractionType.REFLECTION in active_supported
                and default_builtins[InteractionType.REFLECTION]
            ) or (
                InteractionType.SCATTERING in active_supported
                and default_builtins[InteractionType.SCATTERING]
            ):
                scat_props = _scattering_properties(mesh, self._radio_materials)
            if k is None or s is None:
                path_segments = jnp.diff(paths.vertices, axis=-2)
                k, s = normalize(path_segments, keepdims=True)
            if theta_hat is None or phi_hat is None:
                theta_hat, phi_hat = _spherical_basis(k)

        for interaction_type in active_supported:
            if (
                mat_arrays is not None
                and k is not None
                and s is not None
                and theta_hat is not None
                and phi_hat is not None
                and default_builtins.get(interaction_type)
            ):
                if (
                    interaction_type == InteractionType.REFLECTION
                    and scat_props is not None
                ):
                    (
                        _,
                        k_in,
                        obj_normals,
                        n_r_val,
                        thickness_val,
                        cos_theta_i,
                        wavelength,
                        _,
                        mat_indices,
                    ) = _surface_interaction_geometry(
                        paths,
                        mesh,
                        frequency,
                        self._radio_materials,
                        mat_arrays=mat_arrays,
                        k=k,
                        interaction_type=InteractionType.REFLECTION,
                    )
                    s_val = _take_material_property(scat_props[0], mat_indices)
                    type_mat = _reflection_matrix_core(
                        k,
                        k_in,
                        obj_normals,
                        n_r_val,
                        thickness_val,
                        cos_theta_i,
                        wavelength,
                        s_val,
                        theta_hat=theta_hat,
                        phi_hat=phi_hat,
                    )
                elif (
                    interaction_type == InteractionType.SCATTERING
                    and scat_props is not None
                ):
                    (
                        _,
                        k_in,
                        obj_normals,
                        n_r_val,
                        thickness_val,
                        cos_theta_i,
                        wavelength,
                        obj_indices,
                        mat_indices,
                    ) = _surface_interaction_geometry(
                        paths,
                        mesh,
                        frequency,
                        self._radio_materials,
                        mat_arrays=mat_arrays,
                        k=k,
                        interaction_type=InteractionType.SCATTERING,
                    )
                    k_out = k[..., 1:, :]
                    s_val = _take_material_property(scat_props[0], mat_indices)
                    xpd_val = _take_material_property(scat_props[1], mat_indices)
                    f_s = _scattering_pattern_values(
                        mesh,
                        self._radio_materials,
                        k_in,
                        k_out,
                        obj_normals,
                        mat_indices,
                    )
                    triangle_vertices = jnp.take(
                        mesh.triangle_vertices, obj_indices, axis=0
                    )
                    type_mat = _scattering_matrix_core(
                        k,
                        k_in,
                        k_out,
                        obj_normals,
                        n_r_val,
                        thickness_val,
                        cos_theta_i,
                        wavelength,
                        s_val,
                        xpd_val,
                        f_s,
                        triangle_vertices,
                        theta_hat=theta_hat,
                        phi_hat=phi_hat,
                    )
                elif interaction_type == InteractionType.TRANSMISSION:
                    (
                        _,
                        k_in,
                        obj_normals,
                        n_r_val,
                        thickness_val,
                        cos_theta_i,
                        wavelength,
                        _,
                        _,
                    ) = _surface_interaction_geometry(
                        paths,
                        mesh,
                        frequency,
                        self._radio_materials,
                        mat_arrays=mat_arrays,
                        k=k,
                        interaction_type=InteractionType.TRANSMISSION,
                    )
                    type_mat = _transmission_matrix_core(
                        paths,
                        k,
                        k_in,
                        obj_normals,
                        n_r_val,
                        thickness_val,
                        cos_theta_i,
                        wavelength,
                        theta_hat=theta_hat,
                        phi_hat=phi_hat,
                    )
                else:
                    # InteractionType.DIFFRACTION
                    wf = (
                        resolved_tx_wf
                        if has_resolved_wf
                        else self._resolve_tx_wavefront_radii(paths)
                    )
                    type_mat = _diffraction_matrix_core(
                        paths,
                        mesh,
                        frequency,
                        mat_arrays[0],
                        mat_arrays[1],
                        mat_arrays[2],
                        wf,
                        k=k,
                        s=s,
                        theta_hat=theta_hat,
                        phi_hat_sph=phi_hat,
                        pw=pw,
                    )
            else:
                type_mat = hooks[interaction_type](paths, mesh, frequency)

            is_type = interaction_types == interaction_type
            mat = jnp.where(is_type[..., None, None], type_mat, mat)
            covered = covered | is_type

        is_padding = interaction_types == InteractionType.NONE
        unsupported = covered | is_padding
        return eqx.error_if(
            mat,
            ~jnp.all(unsupported),
            "TracedPaths contains an interaction type that this GeometricFieldSolver "
            "does not support (i.e., not listed in 'supported_interaction_types' or "
            "'interaction_matrices'). Override the matching '*_matrix' method, add "
            "the corresponding InteractionType to 'supported_interaction_types' in a "
            "subclass, or provide it via 'interaction_matrices'.",
        )

    def transition_matrices(
        self,
        paths: TracedPaths,
        mesh: Mesh,
        frequency: Float[ArrayLike, "*#batch"],
    ) -> Complex[Array, "*batch order 2 2"]:
        """
        Compute one transition matrix per bounce, dispatching on the bounce's interaction type.

        Only interaction types listed in :attr:`supported_interaction_types`
        are ever dispatched to (a plain Python, non-traced, check), so
        overriding one of the ``*_matrix`` methods without adding the type
        here has no effect. Any bounce whose interaction type is not covered
        raises at runtime (works under :func:`jax.jit` too).

        Args:
            paths: The paths.
            mesh: The triangle mesh of the scene.
            frequency: The operating frequency (or frequencies) in Hz.

        Returns:
            One transition matrix per bounce.
        """
        return self._transition_matrices_with_context(
            paths, mesh, jnp.asarray(frequency)
        )

    def compute_fields(
        self,
        paths: TracedPaths,
        mesh: Mesh,
        frequency: Float[ArrayLike, "*#batch"],
        *,
        wavefront_radii: (
            Float[ArrayLike, "*#batch"]
            | tuple[Float[ArrayLike, "*#batch"], Float[ArrayLike, "*#batch"]]
            | WavefrontState
            | None
        ) = None,
    ) -> Complex[Array, "*batch"]:
        """
        Compute the received complex fields for each path.

        Reads :attr:`tx_polarization`, :attr:`rx_polarization`,
        :attr:`radio_materials`, and :attr:`tx_wavefront_radii` from
        ``self`` -- see :class:`GeometricFieldSolver`.

        Args:
            paths: The paths.
            mesh: The triangle mesh of the scene.
            frequency: The operating frequency (or frequencies) in Hz.

                Can be an array broadcastable against ``paths``' batch
                dimensions, e.g., to assign a different frequency to
                different transmitters.
            wavefront_radii: Optional custom wavefront radii or
                :class:`~differt.em.WavefrontState` to use instead of resolving
                from ``self``.

        Returns:
            The received complex fields.
        """
        tx_polarization = self.tx_polarization
        rx_polarization = self.rx_polarization

        frequency = jnp.asarray(frequency)
        wavelength = c / frequency
        dtype = jnp.result_type(paths.vertices, frequency)
        cdtype = jnp.complex128 if dtype == jnp.float64 else jnp.complex64

        path_segments = jnp.diff(paths.vertices, axis=-2)
        k, s = normalize(path_segments, keepdims=True)

        theta_hat_arr, phi_hat_arr = _spherical_basis(k)

        theta_hat_0 = theta_hat_arr[..., 0, :]
        phi_hat_0 = phi_hat_arr[..., 0, :]

        if hasattr(tx_polarization, "fields"):
            r_hat = k[..., 0, :]
            e_init, _ = tx_polarization.fields(tx_polarization.center + r_hat)
            # Strip the unit-sphere propagation phase exp(+j*k*1) from Dipole.fields.
            e_dir = e_init * jnp.exp(-1j * tx_polarization.wavenumber)
            e_theta = jnp.sum(e_dir * theta_hat_0, axis=-1)
            e_phi = jnp.sum(e_dir * phi_hat_0, axis=-1)
            e_field = jnp.stack([e_theta, e_phi], axis=-1)
        elif hasattr(tx_polarization, "polarization_vectors"):
            r_hat = k[..., 0, :]
            s_vec, p_vec = tx_polarization.polarization_vectors(
                tx_polarization.center + r_hat
            )
            e_theta = jnp.sum(s_vec * theta_hat_0, axis=-1) + jnp.sum(
                p_vec * theta_hat_0, axis=-1
            )
            e_phi = jnp.sum(s_vec * phi_hat_0, axis=-1) + jnp.sum(
                p_vec * phi_hat_0, axis=-1
            )
            e_field = jnp.stack([e_theta, e_phi], axis=-1).astype(cdtype)
        elif tx_polarization == "V":
            e_field = jnp.stack(
                [jnp.ones(theta_hat_0.shape[:-1]), jnp.zeros(theta_hat_0.shape[:-1])],
                axis=-1,
            ).astype(cdtype)
        elif tx_polarization == "H":
            e_field = jnp.stack(
                [jnp.zeros(theta_hat_0.shape[:-1]), jnp.ones(theta_hat_0.shape[:-1])],
                axis=-1,
            ).astype(cdtype)
        else:
            p = jnp.asarray(tx_polarization, dtype=cdtype)
            if p.shape[-1] == _JONES_VECTOR_DIM:
                e_field = jnp.broadcast_to(p, (*theta_hat_0.shape[:-1], 2))
            else:
                p_dot_theta = jnp.sum(p * theta_hat_0, axis=-1)
                p_dot_phi = jnp.sum(p * phi_hat_0, axis=-1)
                e_field = jnp.stack([p_dot_theta, p_dot_phi], axis=-1)

        effective_wf = (
            wavefront_radii
            if wavefront_radii is not None
            else self._resolve_tx_wavefront_radii(paths)
        )
        pw = propagate_wavefront(paths, mesh, effective_wf)

        solver = (
            eqx.tree_at(lambda s: s.tx_wavefront_radii, self, wavefront_radii)
            if wavefront_radii is not None
            else self
        )

        if paths.order > 0:
            if type(
                solver
            ).transition_matrices is GeometricFieldSolver.transition_matrices and (
                wavefront_radii is None
                or type(self).diffraction_matrix
                is GeometricFieldSolver.diffraction_matrix
            ):
                j_mat = self._transition_matrices_with_context(
                    paths,
                    mesh,
                    frequency,
                    k=k,
                    s=s,
                    theta_hat=theta_hat_arr,
                    phi_hat=phi_hat_arr,
                    pw=pw,
                    resolved_tx_wf=effective_wf,
                    has_resolved_wf=True,
                )
            else:
                j_mat = solver.transition_matrices(paths, mesh, frequency)

            # Broadcast e_field against any frequency batch dimensions carried by j_mat
            # and apply each 2x2 transition matrix directly to the 2x1 field vector.
            batch_out = jnp.broadcast_shapes(j_mat.shape[:-3], e_field.shape[:-1])
            e_field_vec = jnp.broadcast_to(e_field, (*batch_out, 2))[..., None]
            for j in range(paths.order):
                e_field_vec = jnp.matmul(j_mat[..., j, :, :], e_field_vec)
            e_field = e_field_vec[..., 0]

        theta_hat_last = theta_hat_arr[..., -1, :]
        phi_hat_last = phi_hat_arr[..., -1, :]

        if hasattr(rx_polarization, "fields"):
            k_last = k[..., -1, :]
            e_rx, _ = rx_polarization.fields(rx_polarization.center - k_last)
            e_rx_dir = e_rx * jnp.exp(-1j * rx_polarization.wavenumber)
            u_theta = jnp.sum(e_rx_dir * theta_hat_last, axis=-1)
            u_phi = jnp.sum(e_rx_dir * phi_hat_last, axis=-1)
            u = jnp.stack([u_theta, u_phi], axis=-1)
        elif hasattr(rx_polarization, "polarization_vectors"):
            k_last = k[..., -1, :]
            s_vec, p_vec = rx_polarization.polarization_vectors(
                rx_polarization.center - k_last
            )
            u_theta = jnp.sum(s_vec * theta_hat_last, axis=-1) + jnp.sum(
                p_vec * theta_hat_last, axis=-1
            )
            u_phi = jnp.sum(s_vec * phi_hat_last, axis=-1) + jnp.sum(
                p_vec * phi_hat_last, axis=-1
            )
            u = jnp.stack([u_theta, u_phi], axis=-1).astype(cdtype)
        elif rx_polarization == "V":
            u = jnp.stack(
                [
                    jnp.ones(theta_hat_last.shape[:-1], dtype=dtype),
                    jnp.zeros(theta_hat_last.shape[:-1], dtype=dtype),
                ],
                axis=-1,
            )
        elif rx_polarization == "H":
            u = jnp.stack(
                [
                    jnp.zeros(theta_hat_last.shape[:-1], dtype=dtype),
                    -jnp.ones(theta_hat_last.shape[:-1], dtype=dtype),
                ],
                axis=-1,
            )
        else:
            p = jnp.asarray(rx_polarization)
            if p.shape[-1] == _JONES_VECTOR_DIM:
                u = jnp.broadcast_to(p, (*theta_hat_last.shape[:-1], 2))
            else:
                p_dot_theta = jnp.sum(p * theta_hat_last, axis=-1)
                p_dot_phi = jnp.sum(p * phi_hat_last, axis=-1)
                u = jnp.stack([p_dot_theta, p_dot_phi], axis=-1)

        a_r = jnp.sum(jnp.conj(u) * e_field, axis=-1)

        s_tot = s.sum(axis=-2)[..., 0]
        if type(solver).spreading_factor is GeometricFieldSolver.spreading_factor:
            spreading_factor = pw.spreading_factor
        else:
            spreading_factor = solver.spreading_factor(
                paths, mesh=mesh, wavefront_radii=wavefront_radii
            )

        # Apply Gouy phase advance (+pi/2 per caustic crossing under e^{+jwt}).
        gouy_table = jnp.array([1.0 + 0j, 1j, -1.0 + 0j, -1j], dtype=cdtype)
        gouy_phase = gouy_table[pw.caustic_crossings & 3]

        if isinstance(effective_wf, WavefrontState):
            is_spherical = (
                (~effective_wf.is_planar[..., 0])
                & (~effective_wf.is_planar[..., 1])
                & (effective_wf.radii[..., 0] == effective_wf.radii[..., 1])
            )
            extra_distance = jnp.where(is_spherical, effective_wf.radii[..., 0], 0.0)
        else:
            radii = _wavefront_radii(effective_wf)
            if radii is not None:
                extra_distance = jnp.where(radii[0] == radii[1], radii[0], 0.0)
            else:
                extra_distance = 0.0
        phase_val = -2.0 * jnp.pi * frequency * (s_tot + extra_distance) / c
        phase_shift = jax.lax.complex(jnp.cos(phase_val), jnp.sin(phase_val))

        a_r = a_r * spreading_factor * gouy_phase * phase_shift
        a = a_r * (wavelength / (4 * jnp.pi))

        if paths.mask.dtype == jnp.bool_:
            return jnp.where(paths.mask, a, jnp.zeros_like(a))
        is_pos = paths.mask > 0.0
        return jnp.where(is_pos, a * paths.mask, jnp.zeros_like(a))

    def spreading_factor(
        self,
        paths: TracedPaths,
        mesh: Mesh | None = None,
        *,
        wavefront_radii: (
            Float[ArrayLike, "*#batch"]
            | tuple[Float[ArrayLike, "*#batch"], Float[ArrayLike, "*#batch"]]
            | WavefrontState
            | None
        ) = None,
    ) -> Float[Array, "*batch"]:
        r"""
        Compute the wavefront spreading factor for each path.

        Reads :attr:`tx_wavefront_radii` (or the value returned by
        :meth:`AbstractAntenna.wavefront_radii<differt.em.AbstractAntenna.wavefront_radii>`
        when :attr:`tx_polarization` is an
        :class:`AbstractAntenna<differt.em.AbstractAntenna>`) from ``self``, or
        uses ``wavefront_radii`` if provided explicitly.

        For a path with no diffraction interaction, this is the general
        astigmatic-ray-tube spreading factor,
        :math:`1/\sqrt{(\rho_s+L)(\rho_p+L)}`, where :math:`L` is the
        total path length and :math:`\rho_s`, :math:`\rho_p` are the
        wavefront's two principal radii of curvature at the transmitter
        (plus :attr:`tx_wavefront_radii`, for a non-planar source); this is
        exact for any chain of flat-mirror reflections and/or
        transmissions, regardless of how many interactions the path has,
        since neither changes a wavefront's principal radii (only a flat
        mirror's image-method folds the ray direction). If
        :attr:`tx_wavefront_radii` is :data:`None` (a planar wavefront), this
        is instead exactly ``1`` (a plane wave does not spread at all).

        For a path containing a diffraction interaction, the wavefront
        becomes cylindrical past the diffraction point, and the spreading
        factor becomes :math:`1/\sqrt{\rho^i s(\rho^i+s)}`, where
        :math:`\rho^i` is the incident wavefront's radius of curvature at
        the diffraction point (the cumulative path length before it, plus
        :attr:`tx_wavefront_radii` if it is the first interaction) and
        :math:`s` is the path length after it, matching Sionna RT's model
        when :attr:`tx_wavefront_radii` is left at its default of ``0``. For
        a planar wavefront, this is instead :math:`1/\sqrt{s}`, the
        classic cylindrical-spreading law for an edge illuminated by a
        plane wave (:math:`\rho^i \to \infty` independently of :math:`s`,
        unlike the amplitude, which would incorrectly vanish if this
        limit were taken naively). For general astigmatic wavefronts,
        the spreading factor is evaluated using Kouyoumjian-Pathak / McNamara
        curvature transport via :func:`propagate_wavefront<differt.em.propagate_wavefront>`.

        Args:
            paths: The paths.
            mesh: The scene triangle mesh, required when evaluating general
                astigmatic wavefronts combined with diffraction.
            wavefront_radii: Optional custom wavefront configuration to override
                ``self``.

        Returns:
            The spreading factor for each path.
        """
        effective_wf = (
            wavefront_radii
            if wavefront_radii is not None
            else self._resolve_tx_wavefront_radii(paths)
        )
        resolved_mesh = mesh if mesh is not None else Mesh.empty()
        return propagate_wavefront(paths, resolved_mesh, effective_wf).spreading_factor
