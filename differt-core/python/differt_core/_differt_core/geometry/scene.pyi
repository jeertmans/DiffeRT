from os import PathLike

from .mesh import Mesh
from .sionna import SionnaScene

class Scene:
    @property
    def mesh(self) -> Mesh: ...
    @property
    def sionna_scene(self) -> SionnaScene: ...
    @classmethod
    def load_xml(cls, file: str | PathLike[str]) -> Scene: ...
