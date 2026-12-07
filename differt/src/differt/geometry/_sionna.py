# /// script
# dependencies = [
#   "filelock>=3.15.4",
#   "requests>=2.32.0",
#   "tqdm>=4.66.2",
# ]
# ///

import sys
import tarfile
import tempfile
import warnings
from collections.abc import Iterator
from pathlib import Path

import requests
from filelock import FileLock
from tqdm.auto import tqdm

SIONNA_SCENES_FOLDER = Path(__file__).parent / "scenes"


def _download_archive(
    url: str,
    *,
    timeout: float | tuple[float, float] | None,
    chunk_size: int,
    progress: bool,
    leave: bool,
) -> Path:
    """Stream an archive URL into a temporary file on disk.

    Returns:
        Path to the downloaded temporary archive.
    """
    response = requests.get(url, stream=True, timeout=timeout)
    try:
        if hasattr(response, "raise_for_status"):
            response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as f:
            tmp_path = Path(f.name)
            with tqdm(
                desc="Downloading Sionna's repository archive...",
                total=total or None,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024,
                disable=not progress,
                leave=leave,
            ) as bar:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        size = f.write(chunk)
                        bar.update(size)
        return tmp_path
    finally:
        if hasattr(response, "close"):
            response.close()


def _extract_archive(
    tmp_path: Path,
    folder: Path,
    normalized_scenes_folder: str,
) -> None:
    """Extract the requested subfolder from a downloaded tar archive."""

    def members(tar: tarfile.TarFile) -> Iterator[tarfile.TarInfo]:
        for member in tar.getmembers():
            if (
                normalized_scenes_folder
                and (index := member.path.find(normalized_scenes_folder)) >= 0
            ):
                rel = member.path[index + len(normalized_scenes_folder) :].lstrip("/")
                if not rel:
                    continue
                member.path = rel
                yield member
            elif not normalized_scenes_folder:
                yield member

    with tarfile.open(tmp_path) as tar:
        # tarfile added 'filter' parameter for security reasons.
        if (
            sys.version_info >= (3, 12)
            or (sys.version_info.minor == 11 and sys.version_info.micro >= 4)
            or (sys.version_info.minor == 10 and sys.version_info.micro >= 12)
        ):
            tar.extractall(path=folder, members=members(tar), filter="data")
        else:  # pragma: no cover
            msg = (
                "You are using an old version of Python that doesn't include the 'filter' "
                "parameter in 'tarfile.TarFile.extractall'. This can be a security issue, and we "
                "recommend upgrading to a newer version of Python: 3.12, 3.11.4, or 3.10.12."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
            tar.extractall(path=folder, members=members(tar))  # ruff: ignore[tarfile-unsafe-members]


def download_sionna_scenes(
    branch_or_tag: str = "main",
    repo: str = "NVlabs/sionna-rt",
    scenes_folder: str = "src/sionna/rt/scenes/",
    *,
    folder: str | Path = SIONNA_SCENES_FOLDER,
    cached: bool = True,
    chunk_size: int = 1024,
    progress: bool = True,
    leave: bool = False,
    timeout: float | tuple[float, float] | None = None,
) -> None:
    """
    Download the scenes from Sionna, and store them in the given folder.

    If cached is :data:`False` and folder exists, then it will
    raise an error if not empty: please clear it first!

    Warning:
        Older Python versions (i.e., <3.12, <3.11.4, and <3.10.12) do not
        provide the ``filter`` parameter in :meth:`tarfile.TarFile.extractall`,
        which can be considered a security risk. This function will raise a
        warning if the current Python version is one of these versions.

    Args:
        branch_or_tag: The branch or tag version of the Sionna repository.
        repo: The repository ``{owner}/{name}`` on GitHub from which to download the scenes.

            E.g., you can change this if you want to use a fork instead.
        scenes_folder: The folder where the scenes are stored in the
            repository.
        folder: Where to extract the scene files, i.e., the content
            of ``sionna/rt/scenes/``.
        cached: Whether to avoid downloading again if the target folder
            already exists.
        chunk_size: The chunk size, in bytes, used when downloading
            the data.
        progress: Whether to output a progress bar when downloading.
        leave: If ``progress`` is :data:`True`, whether to leave
            the progress bar upon completion.
        timeout: How many seconds to wait before giving up on the download,
            see :func:`requests.request`.
    """
    if isinstance(folder, str):
        folder = Path(folder)
    folder = folder.resolve()

    if cached and folder.exists():
        return

    folder.parent.mkdir(parents=True, exist_ok=True)
    normalized_scenes_folder = scenes_folder.strip("/")
    if normalized_scenes_folder:
        normalized_scenes_folder += "/"

    with FileLock(folder.with_name(f"{folder.name}.lock")):
        if folder.exists():
            if cached:
                return

            folder.rmdir()

        url = f"https://codeload.github.com/{repo}/tar.gz/{branch_or_tag}"
        tmp_path: Path | None = None
        try:
            tmp_path = _download_archive(
                url,
                timeout=timeout,
                chunk_size=chunk_size,
                progress=progress,
                leave=leave,
            )
            _extract_archive(tmp_path, folder, normalized_scenes_folder)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)


def list_sionna_scenes(*, folder: str | Path = SIONNA_SCENES_FOLDER) -> list[str]:
    """
    List available Sionna scenes, by name.

    Args:
        folder: Where scene files are stored.

    Returns:
        The list of scene names.
    """
    if isinstance(folder, str):
        folder = Path(folder)

    if not folder.exists():
        return []

    return sorted(
        p.name for p in folder.iterdir() if p.is_dir() and p.name != "__pycache__"
    )


def get_sionna_scene(
    scene_name: str,
    *,
    folder: str | Path = SIONNA_SCENES_FOLDER,
) -> Path:
    """
    Return the path to the given Sionna scene.

    Args:
        scene_name: The name of the scene.
        folder: Where scene files are stored.

    Returns:
        The path to the given ``<scene_name>.xml`` file.

    Raises:
        ValueError: If scene does not exist.
    """
    if isinstance(folder, str):
        folder = Path(folder)

    p = folder / scene_name / f"{scene_name}.xml"

    if not p.exists():
        scenes = list_sionna_scenes(folder=folder)
        if not scenes:
            msg = (
                f"Cannot find {scene_name = }! No scenes were found in '{folder}'. "
                "Did you run 'download_sionna_scenes()' first?"
            )
        else:
            msg = (
                f"Cannot find {scene_name = }! Available scenes are: "
                f"{', '.join(scenes)}."
            )
        raise ValueError(
            msg,
        )

    return p


def main() -> None:  # pragma: no cover
    import argparse  # ruff: ignore[import-outside-top-level]

    parser = argparse.ArgumentParser(
        prog="download-sionna-scenes",
        description="Download Sionna scenes from Sionna's repository.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "ref",
        type=str,
        default="main",
        nargs="?",
        help="branch or tag version of the Sionna repository.",
    )
    parser.add_argument(
        "-r",
        "--repo",
        type=str,
        default="NVlabs/sionna-rt",
        help="the repository '{owner}/{name}' on GitHub from which to download the scenes.",
    )
    parser.add_argument(
        "-s",
        "--scenes-folder",
        type=str,
        default="src/sionna/rt/scenes/",
        help="the folder where the scenes are stored in the repository.",
    )
    parser.add_argument(
        "--folder",
        type=Path,
        default=SIONNA_SCENES_FOLDER,
        help="where to extract the scene files",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="force to clean any existing folder when '--no-cached' is set.",
    )
    parser.add_argument(
        "--cached",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="whether to skip download if folder already exists.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1024,
        help="the chunk size, in bytes, used for displaying progress",
    )
    parser.add_argument(
        "--progress",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="whether to show a progress bar",
    )
    parser.add_argument(
        "--leave",
        action="store_true",
        help="whether to leave the progress bar upon completion",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="how many seconds to wait before giving up on the download",
    )
    args = parser.parse_args()

    def _display_path(path: Path) -> Path:
        try:
            return path.resolve().relative_to(Path.cwd().resolve())
        except ValueError:
            return path

    if args.folder.exists():
        if not args.folder.is_dir():
            msg = f"'{_display_path(args.folder)}' exists and is not a directory."
            parser.error(msg)
        if not args.cached and len(list(args.folder.iterdir())) > 0:
            if not args.force:
                msg = f"'{_display_path(args.folder)}' exists and is not empty, please clean it manually or set '--force'."
                parser.error(msg)

            import shutil  # ruff: ignore[import-outside-top-level]

            shutil.rmtree(args.folder)

    download_sionna_scenes(
        branch_or_tag=args.ref,
        repo=args.repo,
        scenes_folder=args.scenes_folder,
        folder=args.folder,
        cached=args.cached,
        chunk_size=args.chunk_size,
        progress=args.progress,
        leave=args.leave,
        timeout=args.timeout,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
