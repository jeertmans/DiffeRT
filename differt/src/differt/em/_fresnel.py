import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Complex, Float, Inexact

from differt.utils import safe_divide


def _causal_sqrt(z: Complex[Array, " *batch"]) -> Complex[Array, " *batch"]:
    """Compute the causal complex square root with Im(w) <= 0 and finite grad at 0.

    Returns:
        The causal square root of ``z``.
    """
    is_zero = z == 0.0
    z_safe = jnp.where(is_zero, jnp.ones_like(z), z)
    w = jnp.where(is_zero, jnp.zeros_like(z), jnp.sqrt(z_safe))
    # For e^{+jwt} time convention, evanescent waves (Re(z) < 0, Im(z) == 0)
    # must select the negative-imaginary branch so exp(-j*k*z) decays.
    flip = (jnp.real(z) < 0.0) & (jnp.imag(z) == 0.0)
    return jnp.where(flip, -w, w)


@eqx.filter_jit
def refractive_index(
    epsilon_r: Inexact[ArrayLike, " *#batch"],
    mu_r: Inexact[ArrayLike, " *#batch"] | None = None,
) -> Inexact[Array, " *batch"]:
    r"""
    Compute the refractive index corresponding to relative permittivity and relative permeability.

    The refractive index :math:`n` is simply defined as

    .. math::
        n = \sqrt{\epsilon_r\mu_r},

    where :math:`\epsilon_r` is the relative permittivity, and :math:`\mu_r` is the relative permeability.

    Args:
        epsilon_r: The relative permittivity.
        mu_r: The relative permeability. If not provided,
            a value of 1 is used.

    Returns:
        The refractive index.

        The output dtype will only be complex if any of the provided arguments
        has a complex dtype.

    .. seealso::

        :func:`fresnel_coefficients`

        :func:`reflection_coefficients`

        :func:`refraction_coefficients`
    """
    return jnp.sqrt(epsilon_r if mu_r is None else epsilon_r * mu_r)


@jax.jit
def fresnel_coefficients(
    n_r: Inexact[ArrayLike, " *#batch"],
    cos_theta_i: Float[ArrayLike, " *#batch"],
) -> tuple[
    tuple[Complex[Array, " *batch"], Complex[Array, " *batch"]],
    tuple[Complex[Array, " *batch"], Complex[Array, " *batch"]],
]:
    r"""
    Compute the Fresnel reflection and refraction coefficients at an interface.

    The Snell's law describes the relationship between the angle of incidence
    and refraction:

    .. math::
        n_i\sin\theta_i = n_t\sin\theta_t,

    where :math:`n` is the refraction index, :math:`\theta` is the angle between the ray path
    and the normal to the interface, and :math:`i` and :math:`t` indicate,
    respectively, the first (i.e., incidence) and the second (i.e., transmission)
    media.

    The s and p reflection coefficients are:

    .. math::
        r_s = \frac{n_i\cos\theta_i - n_t\cos\theta_t}{n_i\cos\theta_i + n_t\cos\theta_t},

    and

    .. math::
        r_p = \frac{n_t\cos\theta_i - n_i\cos\theta_t}{n_t\cos\theta_i + n_i\cos\theta_t}.

    The s and p refraction coefficients are:

    .. math::
        t_s = \frac{2n_i\cos\theta_i}{n_i\cos\theta_i + n_t\cos\theta_t},

    and

    .. math::
        t_p = \frac{2n_i\cos\theta_i}{n_t\cos\theta_i + n_i\cos\theta_t}.

    Then, we define :math:`n_r \triangleq \frac{n_t}{n_i}` and rewrite the four coefficients as:

    .. math::
        r_s &= \frac{\cos\theta_i - n_r\cos\theta_t}{\cos\theta_i + n_r\cos\theta_t},\\
        r_p &= \frac{n_r^2\cos\theta_i - n_r\cos\theta_t}{n_r^2\cos\theta_i + n_r\cos\theta_t},\\
        t_s &= \frac{2\cos\theta_i}{\cos\theta_i + n_r\cos\theta_t},\\
        t_p &= \frac{2n_r\cos\theta_i}{n_r^2\cos\theta_i + n_r\cos\theta_t},

    where :math:`n_t\cos\theta_t` is obtained from:

    .. math::
        n_r\cos\theta_t = \sqrt{n_r^2 + \cos^2\theta_i - 1}.

    Args:
        n_r: The relative refractive index.

            This is the ratio of the refractive index of the second
            medium over the refractive index of the first medium.
        cos_theta_i: The (cosine of the) angle of incidence.

    Returns:
        The reflection and refraction coefficients for s and p polarizations.

    .. seealso::

        :func:`reflection_coefficients`

        :func:`refraction_coefficients`

        :func:`refractive_index`

    Examples:
        .. plot::

            The following example reproduces the air-to-glass Fresnel coefficients.
            The Brewster angle (defined by :math:`r_p=0`) is indicated by the vertical
            red line.

            >>> from differt.em import fresnel_coefficients
            >>>
            >>> n = 1.5  # Air to glass
            >>> theta = jnp.linspace(0, jnp.pi / 2)
            >>> cos_theta = jnp.cos(theta)
            >>> (r_s, r_p), (t_s, t_p) = jax.tree.map(
            ...     jnp.real,
            ...     fresnel_coefficients(n, cos_theta)
            ... )  # Here Fresnel coefficients are purely real numbers
            >>> theta_d = jnp.rad2deg(theta)
            >>> theta_b = jnp.rad2deg(jnp.arctan(n))
            >>> plt.plot(theta_d, r_s, "b:", label=r"$r_s$")  # doctest: +SKIP
            >>> plt.plot(theta_d, r_p, "r:", label=r"$r_p$")  # doctest: +SKIP
            >>> plt.plot(theta_d, t_s, "b-", label=r"$t_s$")  # doctest: +SKIP
            >>> plt.plot(theta_d, t_p, "r-", label=r"$t_p$")  # doctest: +SKIP
            >>> plt.axvline(theta_b, color="r", linestyle="--")  # doctest: +SKIP
            >>> plt.xlabel("Angle of incidence (°)")  # doctest: +SKIP
            >>> plt.ylabel("Amplitude")  # doctest: +SKIP
            >>> plt.xlim(0, 90)  # doctest: +SKIP
            >>> plt.ylim(-1.0, 1.0)  # doctest: +SKIP
            >>> plt.title("Fresnel coefficients")  # doctest: +SKIP
            >>> plt.legend()  # doctest: +SKIP
            >>> plt.tight_layout()  # doctest: +SKIP

        .. plot::

            The following example produces the same but glass-to-air interface.
            The critical angle (total internal reflection) is indicated by the vertical
            black line.

            >>> from differt.em import fresnel_coefficients
            >>>
            >>> n = 1 / 1.5  #  Glass to air
            >>> theta = jnp.linspace(0, jnp.pi / 2, 300)
            >>> cos_theta = jnp.cos(theta)
            >>> (r_s, r_p), (t_s, t_p) = jax.tree.map(
            ...     lambda x: jnp.where(jnp.imag(x) == 0, jnp.real(x), jnp.inf),
            ...     fresnel_coefficients(n, cos_theta)
            ... )  # Here Fresnel coefficients are purely real numbers before
            ...    # the critical angle. After the critical angle, they become complex.
            >>> theta_d = jnp.rad2deg(theta)
            >>> theta_b = jnp.rad2deg(jnp.arctan(n))
            >>> theta_c = jnp.rad2deg(jnp.arcsin(n))
            >>> plt.plot(theta_d, r_s, "b:", label=r"$r_s$")  # doctest: +SKIP
            >>> plt.plot(theta_d, r_p, "r:", label=r"$r_p$")  # doctest: +SKIP
            >>> plt.plot(theta_d, t_s, "b-", label=r"$t_s$")  # doctest: +SKIP
            >>> plt.plot(theta_d, t_p, "r-", label=r"$t_p$")  # doctest: +SKIP
            >>> plt.axvline(theta_b, color="r", linestyle="--")  # doctest: +SKIP
            >>> plt.axvline(theta_c, color="k", linestyle="--")  # doctest: +SKIP
            >>> plt.xlabel("Angle of incidence (°)")  # doctest: +SKIP
            >>> plt.ylabel("Amplitude")  # doctest: +SKIP
            >>> plt.xlim(0, 90)  # doctest: +SKIP
            >>> plt.ylim(-0.5, 3.0)  # doctest: +SKIP
            >>> plt.title("Fresnel coefficients")  # doctest: +SKIP
            >>> plt.legend()  # doctest: +SKIP
            >>> plt.tight_layout()  # doctest: +SKIP
    """
    # Fresnel coefficients are only defined for theta in [-pi/2, pi/2]
    cos_theta_i = jnp.abs(jnp.asarray(cos_theta_i))
    n_r_squared = jax.lax.integer_pow(n_r, 2)
    cos_theta_i_squared = jax.lax.integer_pow(cos_theta_i, 2)
    n_r_squared_cos_theta_i = n_r_squared * cos_theta_i
    dtype = jnp.result_type(n_r, cos_theta_i)
    c_dtype = (
        jnp.complex128 if dtype in {jnp.float64, jnp.complex128} else jnp.complex64
    )
    n_r_cos_theta_t = _causal_sqrt(
        (n_r_squared + cos_theta_i_squared - 1).astype(c_dtype)
    )
    two_cos_theta_i = 2 * cos_theta_i

    r_s = safe_divide(
        cos_theta_i - n_r_cos_theta_t,
        cos_theta_i + n_r_cos_theta_t,
    )
    t_s = safe_divide(
        two_cos_theta_i,
        cos_theta_i + n_r_cos_theta_t,
    )
    r_p = safe_divide(
        n_r_squared_cos_theta_i - n_r_cos_theta_t,
        n_r_squared_cos_theta_i + n_r_cos_theta_t,
    )
    t_p = safe_divide(
        n_r * two_cos_theta_i,
        n_r_squared_cos_theta_i + n_r_cos_theta_t,
    )

    return (r_s, r_p), (t_s, t_p)


@jax.jit
def reflection_coefficients(
    n_r: Inexact[ArrayLike, " *#batch"],
    cos_theta_i: Float[ArrayLike, " *#batch"],
) -> tuple[Complex[Array, " *batch"], Complex[Array, " *batch"]]:
    r"""
    Compute the Fresnel reflection coefficients at an interface.

    Args:
        n_r: The relative refractive index.

            This is the ratio of the refractive index of the second
            medium over the refractive index of the first medium.
        cos_theta_i: The (cosine of the) angle of incidence.

    Returns:
        The reflection coefficients for s and p polarizations.

    .. seealso::

        :func:`fresnel_coefficients`

        :func:`refraction_coefficients`

        :func:`refractive_index`

    Examples:
        .. plot::
           :context: reset

           The following example shows how to compute interference
           patterns from line of sight and reflection on a glass
           ground.

           >>> from differt.em import (
           ...     Dipole,
           ...     c,
           ...     z_0,
           ...     fspl,
           ...     poynting_vector,
           ...     reflection_coefficients,
           ...     sp_directions,
           ... )
           >>> from differt.geometry import image_method, normalize

           The first step is to define the antenna and the geometry of the scene.
           Here, we place a dipole antenna above the origin, and generate a
           ``num_positions`` number of positions along the horizontal line,
           where we will evaluate the EM fields.

           >>> tx_position = jnp.array([0.0, 2.0, 0.0])
           >>> rx_position = jnp.array([0.0, 2.0, 0.0])
           >>> num_positions = 1000
           >>> # [num_positions 3]
           >>> x = jnp.logspace(0, 3, num_positions)  # From close to very far
           >>> rx_positions = (
           ...     jnp.tile(rx_position, (num_positions, 1)).at[..., 0].add(x)
           ... )
           >>> ant = Dipole(2.4e9)  # 2.4 GHz
           >>> A_e = ant.aperture  # Effective aperture
           >>> plt.xscale("symlog", linthresh=1e-1)  # doctest: +SKIP
           >>> plt.plot(
           ...     [tx_position[0]],
           ...     [tx_position[1]],
           ...     "o",
           ...     label="TX",
           ... )  # doctest: +SKIP
           >>> plt.plot(
           ...     rx_positions[::50, 0],
           ...     rx_positions[::50, 1],
           ...     "o",
           ...     label="RXs",
           ... )  # doctest: +SKIP
           >>> plt.axhline(color="k", label="Ground")  # doctest: +SKIP
           >>> plt.xlabel("x-axis (m)")  # doctest: +SKIP
           >>> plt.ylabel("y-axis (m)")  # doctest: +SKIP
           >>> plt.legend()  # doctest: +SKIP
           >>> plt.tight_layout()  # doctest: +SKIP

        .. plot::
           :context: close-figs

           Next, we compute the EM fields from the direct (line-of-sight) path.
           We also plot the free-space path loss (see :func:`fspl<differt.em.fspl>` :cite:`fspl`)
           as a reference.

           >>> # [num_positions 3]
           >>> E_los, B_los = ant.fields(rx_positions - tx_position)
           >>> # [num_positions]
           >>> P_los = A_e * jnp.linalg.norm(poynting_vector(E_los, B_los), axis=-1)
           >>> plt.semilogx(
           ...     x,
           ...     10 * jnp.log10(P_los / ant.reference_power),
           ...     label=r"$P_\text{los}$",
           ... )  # doctest: +SKIP
           >>> _, d = normalize(rx_positions - tx_position, keepdims=True)
           >>> plt.semilogx(
           ...     x,
           ...     -fspl(d, ant.frequency, dB=True),
           ...     "k-.",
           ...     label="FSPL",
           ... )  # doctest: +SKIP

           After, the :func:`image_method<differt.geometry.image_method>`
           function is used to compute the reflection points.

           >>> ground_vertex = jnp.array([0.0, 0.0, 0.0])
           >>> ground_normal = jnp.array([0.0, 1.0, 0.0])
           >>> # [num_positions 3]
           >>> reflection_points = image_method(
           ...     tx_position,
           ...     rx_positions,
           ...     ground_vertex[None, ...],
           ...     ground_normal[None, ...],
           ... ).squeeze(axis=-2)  # Squeeze because only one reflection
           >>> # [num_positions 3], [num_positions 1]
           >>> k_i, s_i = normalize(reflection_points - tx_position, keepdims=True)
           >>> k_r, s_r = normalize(rx_positions - reflection_points, keepdims=True)
           >>> # [num_positions 1]
           >>> l = jnp.linalg.norm(rx_positions - tx_position, axis=-1, keepdims=True)
           >>> tau = (s_i + s_r - l) / c  # Delay between two paths
           >>> tau = tau.squeeze(axis=-1)

           We then compute the EM fields at those points, and use the Fresnel
           reflection coefficients to compute the reflected fields.

           >>> # [num_positions 3]
           >>> E_i, B_i = ant.fields(reflection_points - tx_position, t=-tau)
           >>> # [num_positions 1]
           >>> cos_theta = jnp.sum(ground_normal * -k_i, axis=-1, keepdims=True)
           >>> n_r = 1.5  # Air to glass
           >>> # [num_positions 1]
           >>> r_s, r_p = reflection_coefficients(n_r, cos_theta)

           To apply the coefficients correctly, we must determine the polarization
           directions of both the incident and the reflected fields.

           .. important::

              Reflection coefficients are returned based on s and p directions.
              As a result, we need to first determine those local directions, and
              apply the corresponding reflection coefficients to the projection
              of the fields onto those directions
              :cite:`utd-mcnamara{eq. 3.3-3.8 and 3.39, p. 70 and 77}`.

           >>> # [num_positions 3]
           >>> (e_i_s, e_i_p), (e_r_s, e_r_p) = sp_directions(k_i, k_r, ground_normal)

           We then transform XYZ-components into local s and p components.

           >>> # [num_positions 1]
           >>> E_i_s = jnp.sum(E_i * e_i_s, axis=-1, keepdims=True)
           >>> E_i_p = jnp.sum(E_i * e_i_p, axis=-1, keepdims=True)
           >>> B_i_s = jnp.sum(B_i * e_i_s, axis=-1, keepdims=True)
           >>> B_i_p = jnp.sum(B_i * e_i_p, axis=-1, keepdims=True)

           Then, we apply reflection coefficients to the local s and p components.

           >>> # [num_positions 1]
           >>> E_r_s = r_s * E_i_s
           >>> E_r_p = r_p * E_i_p
           >>> B_r_s = r_s * B_i_s
           >>> B_r_p = r_p * B_i_p

           And we project back to XYZ-components.

           >>> E_r = E_r_s * e_r_s + E_r_p * e_r_p
           >>> B_r = B_r_s * e_r_s + B_r_p * e_r_p

           Finally, we apply the spreading factor and phase shift due to the propagation
           from the reflection points to the receiver :cite:`utd-mcnamara{eq. 3.1, p. 63}`.

           >>> spreading_factor = s_i / (
           ...     s_i + s_r
           ... )  # We assume that the radii of curvature are equal to 's_i'
           >>> phase_shift = jnp.exp(1j * s_r * ant.wavenumber)
           >>> E_r *= spreading_factor * phase_shift
           >>> B_r *= spreading_factor * phase_shift
           >>> P_r = A_e * jnp.linalg.norm(poynting_vector(E_r, B_r), axis=-1)
           >>> plt.semilogx(
           ...     x,
           ...     10 * jnp.log10(P_r / ant.reference_power),
           ...     "--",
           ...     label=r"$P_\text{reflection}$",
           ... )  # doctest: +SKIP

           We also plot the total field, to better observe the interference pattern.

           >>> E_tot = E_los + E_r
           >>> B_tot = B_los + B_r
           >>> P_tot = A_e * jnp.linalg.norm(poynting_vector(E_tot, B_tot), axis=-1)
           >>> plt.semilogx(
           ...     x,
           ...     10 * jnp.log10(P_tot / ant.reference_power),
           ...     "-.",
           ...     label=r"$P_\text{total}$",
           ... )  # doctest: +SKIP
           >>> plt.xlabel("Distance to transmitter on x-axis (m)")  # doctest: +SKIP
           >>> plt.ylabel("Gain (dB)")  # doctest: +SKIP
           >>> plt.legend()  # doctest: +SKIP
           >>> plt.tight_layout()  # doctest: +SKIP

        From the above figure, it is clear that the ground-reflection creates an interference
        pattern in the received power. Moreover, we can clearly observe the Brewster angle
        at a distance of 6 m. This can verified by computing the Brewster angle from the
        relative refractive index, and matching it to the corresponding distance.

        >>> brewster_angle = jnp.arctan(n_r)
        >>> print(f"Brewster angle: {jnp.rad2deg(brewster_angle):.1f}°")
        Brewster angle: 56.3°
        >>> cos_distance = jnp.abs(jnp.cos(brewster_angle) - cos_theta)
        >>> distance = x[jnp.argmin(cos_distance)]
        >>> print(f"Corresponding distance: {distance:.1f} m")
        Corresponding distance: 6.0 m

        Two common approximations are used when estimating the path loss, see :ref:`coherence`.
        The first one is to assume that the wavefronts are planar, and the
        second one is to assume that small-scale fading is negligible, or
        incorrectly modeled, and that the received power can be computed
        by non-coherent summation of each path.

        .. plot::
           :context: close-figs

           >>> plt.semilogx(
           ...     x,
           ...     10 * jnp.log10(P_tot / ant.reference_power),
           ...     "-.",
           ...     color="green",
           ...     label="Exact",
           ... )  # doctest: +SKIP
           >>> P_tot_pw = A_e * jnp.sum(jnp.abs(E_tot) ** 2, axis=-1) / z_0
           >>> plt.semilogx(
           ...     x,
           ...     10 * jnp.log10(P_tot_pw / ant.reference_power),
           ...     ":",
           ...     color="red",
           ...     label="Plane-wave",
           ... )  # doctest: +SKIP
           >>> P_tot_nc = A_e * (
           ...     jnp.linalg.norm(  # Power from LOS path
           ...         poynting_vector(E_los, B_los),
           ...         axis=-1,
           ...     )
           ...     + jnp.linalg.norm(  # Power from reflection path
           ...         poynting_vector(E_r, B_r),
           ...         axis=-1,
           ...     )
           ... )
           >>> plt.semilogx(
           ...     x,
           ...     10 * jnp.log10(P_tot_nc / ant.reference_power),
           ...     ":",
           ...     color="purple",
           ...     label="Non-coherent",
           ... )  # doctest: +SKIP
           >>> plt.xlabel("Distance to transmitter on x-axis (m)")  # doctest: +SKIP
           >>> plt.ylabel("Gain (dB)")  # doctest: +SKIP
           >>> plt.legend()  # doctest: +SKIP
           >>> plt.tight_layout()  # doctest: +SKIP

        The plane-wave approximation is relatively good for large distances, but
        it can be off by several dBs for short distances, as shown below.

        .. plot::
           :context:

           >>> plt.xlim([1, 10])  # doctest: +SKIP
           >>> plt.ylim([-65, -35])  # doctest: +SKIP
    """
    return fresnel_coefficients(n_r, cos_theta_i)[0]


@jax.jit
def slab_coefficients(
    n_r: Inexact[ArrayLike, " *#batch"],
    cos_theta_i: Float[ArrayLike, " *#batch"],
    thickness: Float[ArrayLike, " *#batch"],
    wavelength: Float[ArrayLike, " *#batch"],
) -> tuple[
    tuple[Complex[Array, " *batch"], Complex[Array, " *batch"]],
    tuple[Complex[Array, " *batch"], Complex[Array, " *batch"]],
]:
    r"""
    Compute the Fresnel reflection and transmission coefficients of a finite-thickness dielectric slab.

    Unlike :func:`fresnel_coefficients`, which assumes a single interface
    between two infinite half-spaces, this function accounts for the
    coherent sum of all internal multiple reflections inside a slab of
    the given ``thickness`` (e.g., a wall), following
    :cite:`itu-r-2040{eq. 43-44}`:

    .. math::
        q &= \frac{2\pi d}{\lambda}\sqrt{n_r^2 - \sin^2\theta_i},\\
        R &= r\frac{1 - e^{-2jq}}{1 - r^2e^{-2jq}},\\
        T &= (1 - r^2)\frac{e^{-jq}}{1 - r^2e^{-2jq}},

    where :math:`r` is the (single-interface) Fresnel reflection
    coefficient returned by :func:`reflection_coefficients`, :math:`d` is
    the ``thickness``, and :math:`\lambda` is the ``wavelength``. The
    same formula is used independently for the s and p polarizations.

    This matches the transmission and (dielectric wedge face) diffraction
    models used in Sionna RT's ``RadioMaterial``.

    Args:
        n_r: The relative refractive index.

            This is the ratio of the refractive index of the slab
            over the refractive index of the surrounding medium.
        cos_theta_i: The (cosine of the) angle of incidence.
        thickness: The thickness of the slab.
        wavelength: The wavelength, in the same unit as ``thickness``.

    Returns:
        The reflection and transmission coefficients for s and p
        polarizations.

    .. seealso::

        :func:`fresnel_coefficients`
    """
    r_s_inf, r_p_inf = reflection_coefficients(n_r, cos_theta_i)

    eta = jax.lax.integer_pow(jnp.asarray(n_r), 2)
    sin_theta_i_sqr = 1.0 - jax.lax.integer_pow(jnp.asarray(cos_theta_i), 2)
    dtype = jnp.result_type(eta, sin_theta_i_sqr)
    c_dtype = (
        jnp.complex128 if dtype in {jnp.float64, jnp.complex128} else jnp.complex64
    )
    a = _causal_sqrt((eta - sin_theta_i_sqr).astype(c_dtype))

    q = (2.0 * jnp.pi * thickness / wavelength) * a
    exp_j_q = jnp.exp(-1j * q)
    exp_j_2q = jnp.exp(-2j * q)

    r_s = safe_divide(r_s_inf * (1.0 - exp_j_2q), 1.0 - r_s_inf**2 * exp_j_2q)
    r_p = safe_divide(r_p_inf * (1.0 - exp_j_2q), 1.0 - r_p_inf**2 * exp_j_2q)
    t_s = safe_divide((1.0 - r_s_inf**2) * exp_j_q, 1.0 - r_s_inf**2 * exp_j_2q)
    t_p = safe_divide((1.0 - r_p_inf**2) * exp_j_q, 1.0 - r_p_inf**2 * exp_j_2q)

    return (r_s, r_p), (t_s, t_p)


@eqx.filter_jit
def refraction_coefficients(
    n_r: Inexact[ArrayLike, " *#batch"],
    cos_theta_i: Float[ArrayLike, " *#batch"],
) -> tuple[Complex[Array, " *batch"], Complex[Array, " *batch"]]:
    r"""
    Compute the Fresnel refraction coefficients at an interface.

    Args:
        n_r: The relative refractive index.

            This is the ratio of the refractive index of the second
            medium over the refractive index of the first medium.
        cos_theta_i: The (cosine of the) angle of incidence.

    Returns:
        The refraction coefficients for s and p polarizations.

    .. seealso::

        :func:`fresnel_coefficients`

        :func:`reflection_coefficients`

        :func:`refractive_index`
    """
    return fresnel_coefficients(n_r, cos_theta_i)[1]
