from __future__ import annotations

import importlib.util
import types
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import wraps
from threading import RLock
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    LiteralString,
    ParamSpec,
    Protocol,
    TypeVar,
    get_args,
    no_type_check,
    runtime_checkable,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, MutableMapping

    from matplotlib.figure import Figure as MplFigure
    from mpl_toolkits.mplot3d import Axes3D
    from plotly.graph_objects import Figure
    from vispy.scene.canvas import SceneCanvas as Canvas
    from vispy.scene.widgets.viewbox import ViewBox

    T = TypeVar("T", Canvas, MplFigure, Figure)
else:
    T = TypeVar("T")

BackendName = Literal["vispy", "matplotlib", "plotly"]
P = ParamSpec("P")


@dataclass(frozen=True, slots=True)
class _Defaults:
    backend: BackendName = field(default="vispy")
    kwargs: dict[str, Any] = field(default_factory=dict)


@no_type_check
@dataclass(slots=True)
class _Config:
    lock: RLock = field(default_factory=RLock)
    defaults: _Defaults = field(default_factory=_Defaults)

    def set_defaults(self, /, **defaults: Any) -> None:
        with self.lock:
            self.defaults = replace(self.defaults, **defaults)

    @contextmanager
    def with_defaults(self, /, **defaults: Any) -> Generator[None, None, None]:
        with self.lock:
            old_defaults = self.defaults
            try:
                self.defaults = replace(self.defaults, **defaults)
                yield
            finally:
                self.defaults = old_defaults

    @contextmanager
    def with_updated_defaults(
        self, /, backend: BackendName, **kwargs: Any
    ) -> Generator[None, None, None]:
        """Atomically merge ``kwargs`` with current default kwargs for the duration of the context."""
        with self.lock:
            old_defaults = self.defaults
            try:
                merged_kwargs = {**self.defaults.kwargs, **kwargs}
                self.defaults = replace(
                    self.defaults, backend=backend, kwargs=merged_kwargs
                )
                yield
            finally:
                self.defaults = old_defaults


# Immutables

SUPPORTED_BACKENDS: tuple[BackendName, ...] = get_args(BackendName)
"""The list of supported backends."""

# Mutables

config = _Config()
"""Mutable config object with mutability of default values guarded by a lock."""


def get_backend(backend: str | None = None) -> BackendName:
    """
    Return the name of the backend to use.

    If :data:`None` is provided, then the default
    backend is returned. Otherwise, the backend corresponding to
    value of ``backend``.

    Args:
        backend: The name of the backend to use, or
            :data:`None` to use the current default.

            The name is case insensitive.

    Returns:
        The name of the backend to use.

    Raises:
        ValueError: If the backend is not supported.
        ImportError: If the backend is not installed.
    """
    if backend is None:
        return config.defaults.backend

    backend = backend.lower()

    if backend not in SUPPORTED_BACKENDS:
        msg = (
            f"The backend '{backend}' is not supported. "
            f"We currently support: {', '.join(SUPPORTED_BACKENDS)}."
        )
        raise ValueError(
            msg,
        )
    if importlib.util.find_spec(backend) is None:
        msg = f"Could not find backend '{backend}', did you install it?"
        raise ImportError(msg)

    return backend


def set_defaults(backend: str | None = None, **kwargs: Any) -> BackendName:
    """
    Set default backend and keyword arguments for future plotting utilities.

    Previous defaults are ignored. To merge new defaults with the existing ones,
    use :func:`update_defaults`.

    Args:
        backend: The name of the backend to be passed to
            :func:`get_backend`.
        kwargs: Keyword arguments that will be passed to the
            corresponding ``process_*_kwargs`` function, and
            plot utilities.

    Returns:
        The name of the (new) default backend.

    Examples:
        The following example shows how to set the default plotting backend
        and other plotting defaults.

        >>> import differt.plotting as dplt
        >>>
        >>> @dplt.dispatch
        ... def my_plot(*args, **kwargs):
        ...     pass
        >>>
        >>> @my_plot.register("vispy")
        ... def _(*args, **kwargs):
        ...     dplt.process_vispy_kwargs(kwargs)
        ...     print(f"Using vispy backend with {args = }, {kwargs = }")
        >>>
        >>> @my_plot.register("matplotlib")
        ... def _(*args, **kwargs):
        ...     dplt.process_matplotlib_kwargs(kwargs)
        ...     print(f"Using matplotlib backend with {args = }, {kwargs = }")
        >>>
        >>> my_plot()  # When not specified, use default backend
        Using vispy backend with args = (), kwargs = {}
        >>>
        >>> dplt.set_defaults("matplotlib")  # We can change the default backend
        'matplotlib'
        >>> my_plot()  # So that now it defaults to 'matplotlib'
        Using matplotlib backend with args = (), kwargs = {}
        >>>
        >>> dplt.set_defaults(
        ...     "matplotlib", color="red"
        ... )  # We can also specify additional defaults
        'matplotlib'
        >>> my_plot()  # So that now it defaults to 'matplotlib' and color='red'
        Using matplotlib backend with args = (), kwargs = {'color': 'red'}
        >>> my_plot(
        ...     backend="vispy"
        ... )  # Of course, the 'vispy' backend is still available
        Using vispy backend with args = (), kwargs = {'color': 'red'}
        >>> my_plot(
        ...     backend="vispy", color="green"
        ... )  # And we can also override any default
        Using vispy backend with args = (), kwargs = {'color': 'green'}
        >>> dplt.set_defaults("vispy")  # Reset all defaults
        'vispy'
    """
    backend = get_backend(backend)

    config.set_defaults(backend=backend, kwargs=kwargs)
    return backend


def set_backend(backend: str) -> None:
    """
    Set default backend for future plotting utilities.

    Args:
        backend: The name of the backend to be passed to
            :func:`get_backend`.

    Examples:
        The following example shows how to set the default plotting backend.

        >>> import differt.plotting as dplt
        >>>
        >>> dplt.set_backend("matplotlib")  # We can change the default backend
        >>> dplt.get_backend()  # So that now it defaults to 'matplotlib'
        'matplotlib'
        >>> dplt.set_backend("vispy")  # Reset to 'vispy'
        >>> dplt.get_backend()
        'vispy'
    """
    set_defaults(backend=backend)


def update_defaults(backend: str | None = None, **kwargs: Any) -> BackendName:
    """
    Update default backend and keyword arguments for future plotting utilities.

    Like :func:`set_defaults`, but it merges the provided keyword arguments with the existing defaults. Context managers, such as :func:`use`, use this to temporarily change the defaults without losing previous values, which allows for the nesting of multiple context managers.

    Args:
        backend: The name of the backend to be passed to
            :func:`get_backend`.
        kwargs: Keyword arguments that will be passed to the
            corresponding ``process_*_kwargs`` function, and
            plot utilities.

    Returns:
        The name of the (new) default backend.
    """
    backend = get_backend(backend)

    with config.lock:
        merged_kwargs = {**config.defaults.kwargs, **kwargs}
        config.set_defaults(backend=backend, kwargs=merged_kwargs)
    return backend


@contextmanager
def use(
    backend: str | None = None, **kwargs: Any
) -> Generator[BackendName, None, None]:
    """
    Create a context manager that updates plotting defaults and returns the current default backend.

    When exiting the context, the previous default backend
    and default keyword arguments are set back.

    Args:
        backend: The name of the backend to be passed to
            :func:`get_backend`.
        kwargs: Keywords arguments passed to
            :func:`update_defaults`.

    Yields:
        The name of the default backend used in this context.

    Examples:
        The following example shows how to set plot defaults in a context.

        >>> import differt.plotting as dplt
        >>>
        >>> @dplt.dispatch
        ... def my_plot(*args, **kwargs):
        ...     pass
        >>>
        >>> @my_plot.register("vispy")
        ... def _(*args, **kwargs):
        ...     dplt.process_vispy_kwargs(kwargs)
        ...     print(f"Using vispy backend with {args = }, {kwargs = }")
        >>>
        >>> @my_plot.register("plotly")
        ... def _(*args, **kwargs):
        ...     dplt.process_plotly_kwargs(kwargs)
        ...     print(f"Using plotly backend with {args = }, {kwargs = }")
        >>>
        >>> my_plot()  # When not specified, use default backend
        Using vispy backend with args = (), kwargs = {}
        >>> with (
        ...     dplt.use()
        ... ):  # No parameters = reset defaults (except the default backend)
        ...     my_plot()
        Using vispy backend with args = (), kwargs = {}
        >>> with dplt.use("plotly"):  # We can change the default backend
        ...     my_plot()  # So that now it defaults to 'matplotlib'
        Using plotly backend with args = (), kwargs = {}
        >>>
        >>> with dplt.use(
        ...     "plotly", color="black"
        ... ):  # We can also specify additional defaults
        ...     my_plot()
        Using plotly backend with args = (), kwargs = {'color': 'black'}
    """
    backend = get_backend(backend)

    with config.with_updated_defaults(backend=backend, **kwargs):
        yield backend


@runtime_checkable
class _Dispatcher(Protocol[P, T]):
    registry: types.MappingProxyType[str, Callable[P, T]]

    def __call__(
        self,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T: ...
    def register(
        self,
        backend: str,
    ) -> Callable[[Callable[P, T]], Callable[P, T]]: ...


def dispatch(fun: Callable[P, T]) -> _Dispatcher[P, T]:
    """
    Transform a function into a backend dispatcher for plot functions.

    Args:
        fun: The callable that will register future dispatch
            functions for each backend implementation.

    Returns:
        A callable that can register backend implementations with ``register``.

    Notes:
        Only the functions registered with ``register`` will be called.
        The ``fun`` argument wrapped inside :func:`dispatch` is
        only used for documentation, but never called.

    Examples:
        The following example shows how one can implement plotting
        utilities on different backends for a given plot.

        >>> import differt.plotting as dplt
        >>>
        >>> @dplt.dispatch
        ... def plot_line(vertices, color):
        ...     pass
        >>>
        >>> @plot_line.register("matplotlib")
        ... def _(vertices, color):
        ...     print("Using matplotlib backend")
        >>>
        >>> @plot_line.register("plotly")
        ... def _(vertices, color):
        ...     print("Using plotly backend")
        >>>
        >>> plot_line(
        ...     _,
        ...     _,
        ...     backend="matplotlib",
        ... )
        Using matplotlib backend
        >>>
        >>> plot_line(
        ...     _,
        ...     _,
        ...     backend="plotly",
        ... )
        Using plotly backend
        >>>
        >>> plot_line(
        ...     _,
        ...     _,
        ...     backend="vispy",
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        NotImplementedError: No backend implementation for 'vispy'
        >>>
        >>> # The default backend is VisPy so unimplemented too.
        >>> plot_line(_, _)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        NotImplementedError: No backend implementation for 'vispy'
        >>>
        >>> @plot_line.register("numpy")  # doctest: +IGNORE_EXCEPTION_DETAIL
        ... def _(vertices, color):
        ...     pass
        Traceback (most recent call last):
        ValueError: Unsupported backend 'numpy', allowed values are: ...
    """
    registry: dict[str, Callable[P, T]] = {}

    def register(
        backend: str,
    ) -> Callable[[Callable[P, T]], Callable[P, T]]:
        """
        Return a wrapper that will call the decorated function for the specified backend.

        Args:
            backend: The name of backend for which the decorated
                function will be called.

        Returns:
            A wrapper to be put before the backend-specific implementation.

        Raises:
            ValueError: If the backend is not supported.
        """
        backend = backend.lower()
        if backend not in SUPPORTED_BACKENDS:
            msg = (
                f"Unsupported backend '{backend}', "
                f"allowed values are: {', '.join(SUPPORTED_BACKENDS)}."
            )
            raise ValueError(
                msg,
            )

        # TODO: fixme when https://github.com/astral-sh/ty/issues/2507 is closed
        @no_type_check
        def _wrapper_(impl: Callable[P, T]) -> Callable[P, T]:
            """Actually register the backend implementation."""  # ruff: ignore[docstring-missing-returns]

            @wraps(impl)
            def __wrapper__(*args: P.args, **kwargs: P.kwargs) -> T:  # ruff: ignore[dunder-function-name]
                try:
                    return impl(*args, **kwargs)
                except ImportError as e:
                    msg = (
                        "An import error occurred when dispatching "
                        f"plot utility to backend '{backend}'. "
                        "Did you correctly install it?"
                    )
                    raise ImportError(
                        msg,
                    ) from e

            registry[backend] = __wrapper__

            return __wrapper__

        return _wrapper_

    @wraps(fun)
    def wrapper(
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        # We cannot add keyword argument to the signature, because ParamSpec does not
        #  allow parameters between
        # *args: P.args and **kwargs: P.kwargs.
        backend_opt = kwargs.pop("backend", None)
        if backend_opt is not None and not isinstance(backend_opt, str):
            msg = "Argument 'backend' must be a string."
            raise TypeError(msg)
        backend = get_backend(backend_opt)

        try:
            return registry[backend](*args, **kwargs)
        except KeyError:
            msg = f"No backend implementation for '{backend}'"
            raise NotImplementedError(
                msg,
            ) from None

    wrapper.register = register  # type: ignore[ty:unresolved-attribute]
    wrapper.registry = types.MappingProxyType(registry)  # type: ignore[ty:unresolved-attribute]
    return wrapper  # type: ignore[ty:invalid-return-type]


def view_from_canvas(canvas: Canvas) -> ViewBox:
    """
    Return the view from the specified canvas.

    If the canvas does not have any view, create one and
    return it.

    This utility is used by :func:`process_vispy_kwargs`.

    Args:
        canvas: The canvas that draws the contents of the scene.

    Returns:
        The view on which contents are displayed.
    """
    from vispy.scene.cameras.turntable import (  # ruff: ignore[import-outside-top-level]
        TurntableCamera,
    )
    from vispy.scene.widgets.viewbox import (  # ruff: ignore[import-outside-top-level]
        ViewBox,
    )

    def default_view() -> ViewBox:
        view = canvas.central_widget.add_view()
        view.camera = TurntableCamera()
        view.camera.depth_value = 1e3
        return view

    return (
        next(
            (
                child
                for child in canvas.central_widget.children
                if isinstance(child, ViewBox)
            ),
            None,
        )
        or default_view()
    )


def process_vispy_kwargs(
    kwargs: MutableMapping[str, Any],
) -> tuple[Canvas, ViewBox]:
    """
    Process keyword arguments passed to some VisPy plotting utility.

    Args:
        kwargs: A mutable mapping of keyword arguments passed to VisPy plotting.

            .. warning::

                The keys specified below will be removed from the mapping.

    Keyword Args:
        canvas (:class:`SceneCanvas<vispy.scene.canvas.SceneCanvas>`):
            The canvas that draws contents of the scene. If not provided,
            will try to access canvas from ``view`` (if supplied).
        view (:class:`Viewbox<vispy.scene.widgets.viewbox.ViewBox>`):
            The view on which contents are displayed. If not provided,
            will try to get a view from ``canvas``
            (if supplied and has at least one view in its children).

    Warning:
        When supplying both ``canvas`` and ``view``, user
        must ensure that ``view in canvas.central_widget.children``
        evaluates to :data:`True`.

    Returns:
        The canvas and view used to display contents.
    """
    from vispy import scene  # ruff: ignore[import-outside-top-level]

    for key, value in config.defaults.kwargs.items():
        kwargs.setdefault(key, value)

    maybe_view = kwargs.pop("view", None)
    canvas = (
        kwargs.pop("canvas", None)
        or (maybe_view.parent.canvas if maybe_view else None)
        or scene.SceneCanvas(keys="interactive", bgcolor="white")
    )

    view = maybe_view or view_from_canvas(canvas)

    return canvas, view


def process_matplotlib_kwargs(
    kwargs: MutableMapping[str, Any],
) -> tuple[MplFigure, Axes3D]:
    """
    Process keyword arguments passed to some Matplotlib plotting utility.

    Args:
        kwargs: A mutable mapping of keyword arguments passed to
            Matplotlib plotting.

            .. warning::

                The keys specified below will be removed from the mapping.

    Keyword Args:
        figure (:class:`Figure<matplotlib.figure.Figure>`):
            The figure that draws contents of the scene. If not provided,
            will try to access figure from ``ax`` (if supplied).
        ax (:class:`Axes3D<mpl_toolkits.mplot3d.axes3d.Axes3D>`):
            The view on which contents are displayed. If not provided,
            will try to get axes from ``figure``
            (if supplied). The default axes will use a 3D projection.

    Warning:
        When supplying both ``figure`` and ``ax``, user
        must ensure that ``ax in figure.axes``
        evaluates to :data:`True`.

    Returns:
        The figure and axes used to display contents.
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]
    from mpl_toolkits.mplot3d import Axes3D  # ruff: ignore[import-outside-top-level]

    for key, value in config.defaults.kwargs.items():
        kwargs.setdefault(key, value)

    maybe_ax = kwargs.pop("ax", None)
    figure = (
        kwargs.pop("figure", None)
        or (maybe_ax.get_figure() if maybe_ax else None)
        or plt.figure()
    )

    def current_ax3d() -> Axes3D | None:
        if len(figure.axes) > 0:
            ax = figure.gca()
            if isinstance(ax, Axes3D):
                return ax
        return None

    def new_ax3d() -> Axes3D:
        return figure.add_subplot(projection="3d")

    ax = maybe_ax or current_ax3d() or new_ax3d()

    return figure, ax


def process_plotly_kwargs(
    kwargs: MutableMapping[str, Any],
) -> Figure:
    """
    Process keyword arguments passed to some Plotly plotting utility.

    Args:
        kwargs: A mutable mapping of keyword arguments passed to
            Plotly plotting.

            .. warning::

                The keys specified below will be removed from the mapping.

    Keyword Args:
        figure (:class:`Figure<plotly.graph_objects.Figure>`):
            The figure that draws contents of the scene.

    Returns:
        The figure used to display contents.
    """
    import plotly.graph_objects as go  # ruff: ignore[import-outside-top-level]

    for key, value in config.defaults.kwargs.items():
        kwargs.setdefault(key, value)

    fig = kwargs.pop("figure", None) or go.Figure()
    fig.update_scenes(aspectmode="data")
    return fig


def process_kwargs(
    kwargs: MutableMapping[str, Any],
    backend: LiteralString | None = None,
) -> tuple[BackendName, Canvas | MplFigure | Figure, dict[str, Any]]:
    """
    Process keyword arguments passed to some plotting utility.

    Args:
        kwargs: A mutable mapping of keyword arguments passed to corresponding plotting backend.

            .. warning::

                Depending on the backend, some keys will be removed from the mapping.
        backend: The name of the backend to be passed to
            :func:`get_backend`.

    Returns:
        The name of the backend, the corresponding canvas or figure, and backend-specific keyword arguments.

    .. seealso::

        :func:`process_vispy_kwargs`

        :func:`process_matplotlib_kwargs`

        :func:`process_plotly_kwargs`

    """
    backend = get_backend(backend)

    if backend == "vispy":
        canvas, view = process_vispy_kwargs(kwargs)
        backend_kwargs = {"canvas": canvas, "view": view}
        canvas_or_fig = canvas
    elif backend == "matplotlib":
        figure, ax = process_matplotlib_kwargs(kwargs)
        backend_kwargs = {"figure": figure, "ax": ax}
        canvas_or_fig = figure
    else:
        figure = process_plotly_kwargs(kwargs)
        backend_kwargs = {"figure": figure}
        canvas_or_fig = figure

    return backend, canvas_or_fig, backend_kwargs


@contextmanager
def reuse(
    backend: LiteralString | None = None, pass_all_kwargs: bool = False, **kwargs: Any
) -> Generator[Canvas | MplFigure | Figure, None, None]:
    """Create a context manager that will automatically reuse the current canvas / figure.

    Args:
        backend: The name of the backend to be passed to
            :func:`get_backend`.
        pass_all_kwargs: Whether to pass all keyword arguments
            to :func:`update_defaults` or just the backend-specific ones,
            i.e., the ones that are returned by :func:`process_kwargs`.
        kwargs: Keywords arguments passed to
            :func:`update_defaults`.

    Yields:
        The canvas or figure that is reused for this context.

    Examples:
        The following example shows how the same figure is reused
        for multiple plots.

        .. plotly::

            >>> from differt.plotting import draw_image, reuse
            >>>
            >>> x = np.linspace(-1.0, +1.0, 100)
            >>> y = np.linspace(-4.0, +4.0, 200)
            >>> X, Y = np.meshgrid(x, y)
            >>>
            >>> with reuse(backend="plotly") as fig:  # doctest: +SKIP
            ...     for z0, w in enumerate(jnp.linspace(0, 10 * jnp.pi, 5)):
            ...         Z = np.cos(w * X) * np.sin(w * Y)
            ...         draw_image(Z, x=x, y=y, z0=z0)  # TODO: fix colorbar
            >>> fig  # doctest: +SKIP
    """
    backend, canvas_or_fig, backend_kwargs = process_kwargs(kwargs, backend=backend)

    kwargs = {**backend_kwargs, **kwargs} if pass_all_kwargs else backend_kwargs

    with config.with_updated_defaults(backend=backend, **kwargs):
        yield canvas_or_fig
