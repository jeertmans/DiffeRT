use std::{
    collections::BTreeMap,
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
    sync::Arc,
};

use indexmap::IndexMap;
use nalgebra::{Matrix4, Vector4};
use numpy::{PyArray1, PyArray2, ToPyArray, ndarray::ArrayView2};
use obj::raw::object::{RawObj, parse_obj};
use ply_rs::{parser, ply};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyType};

#[inline]
fn slice_to_pyarray2<'py, T: numpy::Element, const N: usize>(
    py: Python<'py>,
    data: &[[T; N]],
) -> Bound<'py, PyArray2<T>> {
    // SAFETY: `[T; N]` has the exact same layout and alignment as `N` contiguous `T` values,
    // so `&[[T; N]]` of length `L` is safely reinterpretable as `&[T]` of length `L * N`.
    let flat: &[T] = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * N) };
    ArrayView2::from_shape((data.len(), N), flat)
        .unwrap()
        .to_pyarray(py)
}

/// A lower-level mesh made of triangles.
///
/// This class should not be used directly, prefer its higher-level version
/// :class:`differt.geometry.Mesh` instead.
#[derive(Clone, Debug, Default)]
#[pyclass(subclass)]
pub(crate) struct Mesh {
    vertices: Arc<Vec<[f32; 3]>>,
    triangles: Arc<Vec<[usize; 3]>>,
    face_colors: Option<Arc<Vec<[f32; 3]>>>,
    face_materials: Option<Arc<Vec<isize>>>,
    material_names: Arc<Vec<String>>,
    object_bounds: Option<Arc<Vec<[usize; 2]>>>,
}

struct PlyVertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl ply::PropertyAccess for PlyVertex {
    fn new() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }
    fn set_property(&mut self, key: String, property: ply::Property) {
        match (key.as_ref(), property) {
            ("x", ply::Property::Float(v)) => self.x = v as _,
            ("y", ply::Property::Float(v)) => self.y = v as _,
            ("z", ply::Property::Float(v)) => self.z = v as _,
            ("x", ply::Property::Double(v)) => self.x = v as _,
            ("y", ply::Property::Double(v)) => self.y = v as _,
            ("z", ply::Property::Double(v)) => self.z = v as _,
            (k, property) => {
                log::info!("vertex: unexpected key/value combination: {k}/{property:?}")
            },
        }
    }
}

/// Zero-sized sink used to consume unsupported PLY elements without allocating
/// memory so the underlying stream stays synchronized.
struct PlyIgnore;

impl ply::PropertyAccess for PlyIgnore {
    fn new() -> Self {
        Self
    }
    fn set_property(&mut self, _key: String, _property: ply::Property) {}
}

struct PlyFace {
    inline: [usize; 4],
    len: usize,
    extra: Vec<usize>,
    invalid_index: bool,
}

impl PlyFace {
    #[inline]
    fn push_index(&mut self, idx: usize) {
        if self.len < 4 {
            self.inline[self.len] = idx;
        } else {
            self.extra.push(idx);
        }
        self.len += 1;
    }

    #[inline]
    fn get(&self, i: usize) -> usize {
        if i < 4 {
            self.inline[i]
        } else {
            self.extra[i - 4]
        }
    }

    #[inline]
    fn load_unsigned<T: Copy + Into<usize>>(&mut self, vec: &[T]) {
        self.len = 0;
        self.extra.clear();
        for &x in vec {
            self.push_index(x.into());
        }
    }

    #[inline]
    fn load_signed<T: Copy>(&mut self, vec: &[T], to_usize: fn(T) -> Option<usize>) {
        self.len = 0;
        self.extra.clear();
        for &x in vec {
            match to_usize(x) {
                Some(idx) => self.push_index(idx),
                None => self.invalid_index = true,
            }
        }
    }
}

impl ply::PropertyAccess for PlyFace {
    fn new() -> Self {
        Self {
            inline: [0; 4],
            len: 0,
            extra: Vec::new(),
            invalid_index: false,
        }
    }
    fn set_property(&mut self, key: String, property: ply::Property) {
        match (key.as_ref(), property) {
            ("vertex_indices" | "vertex_index", ply::Property::ListUInt(vec)) => {
                self.len = 0;
                self.extra.clear();
                for &x in &vec {
                    self.push_index(x as usize);
                }
            },
            ("vertex_indices" | "vertex_index", ply::Property::ListInt(vec)) => {
                self.load_signed(&vec, |x| usize::try_from(x).ok());
            },
            ("vertex_indices" | "vertex_index", ply::Property::ListUShort(vec)) => {
                self.load_unsigned(&vec);
            },
            ("vertex_indices" | "vertex_index", ply::Property::ListShort(vec)) => {
                self.load_signed(&vec, |x| usize::try_from(x).ok());
            },
            ("vertex_indices" | "vertex_index", ply::Property::ListUChar(vec)) => {
                self.load_unsigned(&vec);
            },
            ("vertex_indices" | "vertex_index", ply::Property::ListChar(vec)) => {
                self.load_signed(&vec, |x| usize::try_from(x).ok());
            },
            (k, property) => {
                log::info!("face: unexpected key/value combination: {k}/{property:?}")
            },
        }
    }
}

impl Mesh {
    pub fn get_material_index(&mut self, material_name: Option<String>) -> isize {
        if let Some(material_name) = material_name {
            let material_names = Arc::make_mut(&mut self.material_names);
            return material_names
                .iter()
                .position(|name| name == &material_name)
                .unwrap_or_else(|| {
                    let index = material_names.len();
                    material_names.push(material_name);
                    index
                }) as isize;
        }
        -1
    }

    pub(crate) fn clear_materials(&mut self) {
        Arc::make_mut(&mut self.material_names).clear();
        self.face_materials = None;
    }

    pub(crate) fn transform(&mut self, matrix: &Matrix4<f32>) {
        let vertices = Arc::make_mut(&mut self.vertices);
        for v in vertices.iter_mut() {
            let p = matrix * Vector4::new(v[0], v[1], v[2], 1.0);
            if p.w != 0.0 && p.w != 1.0 {
                *v = [p.x / p.w, p.y / p.w, p.z / p.w];
            } else {
                *v = [p.x, p.y, p.z];
            }
        }
    }

    pub(crate) fn set_face_color(&mut self, color: Option<&[f32; 3]>) {
        let num_triangles = self.triangles.len();
        let face_colors = Arc::make_mut(
            self.face_colors
                .get_or_insert_with(|| Arc::new(Vec::with_capacity(num_triangles))),
        );
        face_colors.clear();

        let color = color.unwrap_or(&[0.0, 0.0, 0.0]);
        face_colors.resize(num_triangles, *color);
    }

    pub(crate) fn set_face_material(&mut self, material_name: Option<String>) {
        let material_index = self.get_material_index(material_name);
        let num_triangles = self.triangles.len();
        let face_materials = Arc::make_mut(
            self.face_materials
                .get_or_insert_with(|| Arc::new(Vec::with_capacity(num_triangles))),
        );
        face_materials.clear();
        face_materials.resize(num_triangles, material_index);
    }
}

#[pymethods]
impl Mesh {
    /// :class:`Float[np.ndarray, 'num_vertices 3']<jaxtyping.Float>`: The array of triangle vertices.
    #[getter]
    fn vertices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        slice_to_pyarray2(py, self.vertices.as_slice())
    }

    /// :class:`Int[np.ndarray, 'num_triangles 3']<jaxtyping.Int>`: The array of triangle indices.
    #[getter]
    fn triangles<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<usize>> {
        slice_to_pyarray2(py, self.triangles.as_slice())
    }

    /// :class:`Float[np.ndarray, 'num_triangles 3']<jaxtyping.Float>` | :data:`None`: The array of face colors.
    ///
    /// The array contains the face colors, as RGB triplets,
    /// with a black color used as defaults (if some faces have a color).
    /// This attribute is :data:`None` if all face colors are unset.
    #[getter]
    fn face_colors<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f32>>> {
        self.face_colors
            .as_ref()
            .map(|face_colors| slice_to_pyarray2(py, face_colors.as_slice()))
    }

    /// :class:`Int[np.ndarray, 'num_triangles']<jaxtyping.Int>` | :data:`None`: The array of face materials.
    ///
    /// The array contains the material indices,
    /// with a special placeholder value of ``-1``.
    /// To obtain the name of the material, see :attr:`material_names`.
    /// This attribute is :data:`None` if all face materials are unset.
    #[getter]
    fn face_materials<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<isize>>> {
        self.face_materials
            .as_ref()
            .map(|face_materials| PyArray1::from_slice(py, face_materials.as_slice()))
    }

    /// list[str]: List of material names.
    #[getter]
    fn material_names(&self) -> Vec<String> {
        self.material_names.as_ref().clone()
    }

    /// :class:`Int[np.ndarray, 'num_objects 2']<jaxtyping.Int>` | :data:`None`: The array of object indices.
    ///
    /// If the present mesh contains multiple objects, usually as a result of
    /// appending multiple meshes together, this array contains start and end
    /// indices for each sub mesh.
    #[getter]
    fn object_bounds<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<usize>>> {
        self.object_bounds
            .as_ref()
            .map(|object_bounds| slice_to_pyarray2(py, object_bounds.as_slice()))
    }

    /// Move all the elements of ``other`` into ``self`` and update :attr:`object_bounds`.
    ///
    /// After calling this method, ``other`` will be empty.
    ///
    /// Args:
    ///     other(Mesh): The mesh to be appended to ``self``.
    pub(crate) fn append(&mut self, other: &mut Self) {
        match (&self.face_colors, &other.face_colors) {
            (None, None) => {},
            (Some(_), None) => {
                other.set_face_color(None);
            },
            (None, Some(_)) => {
                self.set_face_color(None);
            },
            _ => {},
        }

        if let (Some(x), Some(y)) = (self.face_colors.as_mut(), other.face_colors.as_mut()) {
            Arc::make_mut(x).append(Arc::make_mut(y));
        }

        match (&self.face_materials, &other.face_materials) {
            (None, None) => {},
            (Some(_), None) => {
                other.set_face_material(None);
            },
            (None, Some(_)) => {
                // 'self' has no material of its own yet: fill placeholder (-1)
                // entries for its existing triangles (same as the 'None' arm
                // of 'set_face_material'), then adopt 'other's material names
                // outright, since 'self' had none. 'other's existing
                // face-material indices already correctly reference the
                // just-adopted names, so they need no remapping.
                self.set_face_material(None);
                self.material_names = std::mem::take(&mut other.material_names);
            },
            (Some(_), Some(_)) => {
                // We need to possibly renumber material indices.
                let self_names = Arc::make_mut(&mut self.material_names);
                let other_names = Arc::make_mut(&mut other.material_names);
                let mut remap: Vec<isize> = vec![0; other_names.len()];

                for (i, material_name) in other_names.drain(..).enumerate() {
                    remap[i] = match self_names.iter().position(|name| name == &material_name) {
                        Some(material_index) => material_index,
                        None => {
                            let material_index = self_names.len();
                            self_names.push(material_name);
                            material_index
                        },
                    } as isize;
                }

                for material_index in Arc::make_mut(other.face_materials.as_mut().unwrap()) {
                    if *material_index >= 0 {
                        *material_index = remap[*material_index as usize];
                    }
                }
            },
        }

        if let (Some(x), Some(y)) = (self.face_materials.as_mut(), other.face_materials.as_mut()) {
            Arc::make_mut(x).append(Arc::make_mut(y));
        }

        let index_offset = self.vertices.len();
        let bound_offset = self.triangles.len();
        Arc::make_mut(&mut self.vertices).append(Arc::make_mut(&mut other.vertices));

        let self_triangles = Arc::make_mut(&mut self.triangles);
        self_triangles.reserve(other.triangles.len());

        for [v0, v1, v2] in other.triangles.iter() {
            self_triangles.push([v0 + index_offset, v1 + index_offset, v2 + index_offset]);
        }

        let new_num_triangles = self_triangles.len();

        let self_bounds = Arc::make_mut(self.object_bounds.get_or_insert_with(|| {
            if bound_offset > 0 {
                Arc::new(vec![[0, bound_offset]])
            } else {
                Arc::new(vec![])
            }
        }));

        if let Some(other_bounds) = other.object_bounds.as_ref() {
            self_bounds.reserve(other_bounds.len());
            for &[start, end] in other_bounds.iter() {
                self_bounds.push([start + bound_offset, end + bound_offset]);
            }
        } else {
            self_bounds.push([bound_offset, new_num_triangles]);
        }

        // Leave `other` in a valid, empty state.
        *other = Self::default();
    }

    /// Load a triangle mesh from a Wavefront .obj file.
    ///
    /// Currently, only vertices and triangles are loaded. Triangle normals
    /// are ignored because they are computed with
    /// :attr:`differt.geometry.Mesh.normals` using
    /// JAX so that they can be differentiated with respect to triangle
    /// vertices.
    ///
    /// Args:
    ///     file (str | os.PathLike[str]): The path to the Wavefront .obj file.
    ///
    /// Returns:
    ///     Mesh: The corresponding mesh containing only triangles.
    #[classmethod]
    #[pyo3(name = "load_obj")]
    pub(crate) fn py_load_obj(cls: &Bound<'_, PyType>, file: PathBuf) -> PyResult<Self> {
        cls.py().allow_threads(|| Self::load_obj(&file))
    }

    /// Load a triangle mesh from a Stanford PLY .ply file.
    ///
    /// Currently, only vertices and triangles are loaded. Triangle normals
    /// are ignored because they are computed with
    /// :attr:`differt.geometry.Mesh.normals` using
    /// JAX so that they can be differentiated with respect to triangle
    /// vertices.
    ///
    /// Args:
    ///     file (str | os.PathLike[str]): The path to the Stanford PLY .ply file.
    ///
    /// Returns:
    ///     Mesh: The corresponding mesh containing only triangles.
    #[classmethod]
    #[pyo3(name = "load_ply")]
    pub(crate) fn py_load_ply(cls: &Bound<'_, PyType>, file: PathBuf) -> PyResult<Self> {
        cls.py().allow_threads(|| Self::load_ply(&file))
    }
}

impl Mesh {
    pub(crate) fn load_obj(file: &Path) -> PyResult<Self> {
        let input = BufReader::new(File::open(file)?);
        let mut obj: RawObj = parse_obj(input).map_err(|err| {
            PyValueError::new_err(format!(
                "An error occurred while reading obj file {file:#?}: {}",
                err
            ))
        })?;

        for material_file in obj.material_libraries.iter_mut() {
            let mut path = file.to_path_buf();
            path.set_file_name(&material_file);
            if let Some(path_str) = path.to_str() {
                *material_file = path_str.to_string();
            }
        }

        Ok(obj.into())
    }

    pub(crate) fn load_ply(file: &Path) -> PyResult<Self> {
        let mut input = BufReader::new(File::open(file)?);

        let vertex_parser = parser::Parser::<PlyVertex>::new();
        let face_parser = parser::Parser::<PlyFace>::new();
        let ignore_parser = parser::Parser::<PlyIgnore>::new();

        let header = vertex_parser.read_header(&mut input).map_err(|err| {
            PyValueError::new_err(format!(
                "An error occurred while reading the header of ply file {file:#?}: {}",
                err
            ))
        })?;

        let mut vertices = Vec::new();
        let mut triangles = Vec::new();

        for (_, element) in &header.elements {
            match element.name.as_ref() {
                "vertex" => {
                    vertices.reserve(element.count);
                    vertices.extend(
                        vertex_parser
                            .read_payload_for_element(&mut input, element, &header)
                            .map_err(|err| {
                                PyValueError::new_err(format!(
                                    "An error occurred while reading the vertex elements of ply \
                                     file {file:#?}: {}",
                                    err
                                ))
                            })?
                            .into_iter()
                            .map(|vertex| [vertex.x, vertex.y, vertex.z]),
                    );
                },
                "face" => {
                    let faces = face_parser
                        .read_payload_for_element(&mut input, element, &header)
                        .map_err(|err| {
                            PyValueError::new_err(format!(
                                "An error occurred while reading the face elements of PLY file \
                                 {file:#?}: {}",
                                err
                            ))
                        })?;
                    triangles.reserve(faces.len());
                    for face in faces {
                        if face.invalid_index {
                            return Err(PyValueError::new_err(format!(
                                "PLY file {file:#?} contains a negative vertex index"
                            )));
                        }
                        if face.len >= 3 {
                            let v0 = face.get(0);
                            for i in 1..(face.len - 1) {
                                triangles.push([v0, face.get(i), face.get(i + 1)]);
                            }
                        } else {
                            log::info!("Skipping a face because it has fewer than 3 vertices.");
                        }
                    }
                },
                name => {
                    log::info!("Unexpected element: {name}, skipping.");
                    // Consume the element payload to keep the stream synchronized.
                    let _ = ignore_parser
                        .read_payload_for_element(&mut input, element, &header)
                        .map_err(|err| {
                            PyValueError::new_err(format!(
                                "An error occurred while skipping unexpected element '{name}' in \
                                 PLY file {file:#?}: {}",
                                err
                            ))
                        })?;
                },
            }
        }

        let num_vertices = vertices.len();
        for &[v0, v1, v2] in &triangles {
            if v0 >= num_vertices || v1 >= num_vertices || v2 >= num_vertices {
                return Err(PyValueError::new_err(format!(
                    "PLY file {file:#?} contains out-of-bounds triangle vertex index ([{v0}, \
                     {v1}, {v2}] for {num_vertices} vertices)"
                )));
            }
        }

        Ok(Self {
            vertices: Arc::new(vertices),
            triangles: Arc::new(triangles),
            ..Default::default()
        })
    }
}

impl From<RawObj> for Mesh {
    fn from(mut raw_obj: RawObj) -> Self {
        use obj::raw::object::Polygon::*;

        let vertices: Vec<[f32; 3]> = raw_obj
            .positions
            .into_iter()
            .map(|(x, y, z, w)| {
                if w != 0.0 && w != 1.0 {
                    [x / w, y / w, z / w]
                } else {
                    [x, y, z]
                }
            })
            .collect();

        let mut triangles = Vec::with_capacity(raw_obj.polygons.len());
        let mut poly_tri_offsets = Vec::with_capacity(raw_obj.polygons.len() + 1);
        poly_tri_offsets.push(0);

        for polygon in raw_obj.polygons {
            match polygon {
                P(v) if v.len() == 3 => {
                    triangles.push([v[0], v[1], v[2]]);
                },
                PT(v) if v.len() == 3 => {
                    triangles.push([v[0].0, v[1].0, v[2].0]);
                },
                PN(v) if v.len() == 3 => {
                    triangles.push([v[0].0, v[1].0, v[2].0]);
                },
                PTN(v) if v.len() == 3 => {
                    triangles.push([v[0].0, v[1].0, v[2].0]);
                },
                _ => {
                    log::info!("Skipping a polygon because it does not have 3 vertices.")
                },
            }
            poly_tri_offsets.push(triangles.len());
        }

        // Remove the empty-name default group for ungrouped polygons so it never
        // triggers a spurious missing-material warning.
        raw_obj.meshes.remove("");

        let mut materials = IndexMap::new();
        for material_file in raw_obj.material_libraries {
            match File::open(&material_file) {
                Ok(file) => {
                    match obj::raw::material::parse_mtl(BufReader::new(file)) {
                        Ok(raw_mat) => {
                            // Sort keys so `material_names` and `face_materials`
                            // are deterministic across processes.
                            let sorted: BTreeMap<_, _> = raw_mat.materials.into_iter().collect();
                            for (material_name, material) in sorted {
                                materials.insert(material_name, material);
                            }
                        },
                        Err(e) => {
                            log::warn!(
                                "An error occurred when parsing MTL file {material_file:#?}: {e}."
                            );
                        },
                    }
                },
                Err(e) => {
                    log::warn!(
                        "An error occurred when trying to read MTL file {material_file:#?}: {e}."
                    );
                },
            }
        }

        let has_mtl = !materials.is_empty();
        let has_named_groups = !raw_obj.meshes.is_empty();

        if has_mtl || has_named_groups {
            let mut face_colors = has_mtl.then(|| vec![[0.0, 0.0, 0.0]; triangles.len()]);
            let mut face_materials = vec![-1isize; triangles.len()];
            let mut material_names = Vec::new();

            for (material_name, material) in materials {
                let material_index = material_names.len() as isize;
                if let Some(group) = raw_obj.meshes.remove(&material_name) {
                    use obj::raw::material::MtlColor;
                    let material_color = if let Some(MtlColor::Rgb(r, g, b)) = material.diffuse {
                        [r, g, b]
                    } else {
                        log::warn!(
                            "Currently, we only support diffuse color in RGB format, but it was \
                             not present."
                        );
                        [0.0, 0.0, 0.0]
                    };
                    for polygon_range in group.polygons {
                        let start = poly_tri_offsets[polygon_range.start];
                        let end = poly_tri_offsets[polygon_range.end];
                        if let Some(colors) = face_colors.as_mut() {
                            colors[start..end].fill(material_color);
                        }
                        face_materials[start..end].fill(material_index);
                    }
                } else {
                    log::warn!(
                        "Material {material_name:#?} was listed in OBJ material libraries, but is \
                         not present in mesh groups."
                    );
                }
                material_names.push(material_name);
            }

            if !raw_obj.meshes.is_empty() {
                let remaining: BTreeMap<_, _> = raw_obj.meshes.into_iter().collect();
                if has_mtl {
                    log::warn!(
                        "Some materials listed in mesh groups were not listed in material \
                         libraries: {}.",
                        remaining.keys().cloned().collect::<Vec<_>>().join(", ")
                    );
                }
                for (material_name, group) in remaining {
                    let material_index = material_names.len() as isize;
                    for polygon_range in group.polygons {
                        let start = poly_tri_offsets[polygon_range.start];
                        let end = poly_tri_offsets[polygon_range.end];
                        face_materials[start..end].fill(material_index);
                    }
                    material_names.push(material_name);
                }
            }

            return Self {
                vertices: Arc::new(vertices),
                triangles: Arc::new(triangles),
                face_colors: face_colors.map(Arc::new),
                face_materials: Some(Arc::new(face_materials)),
                material_names: Arc::new(material_names),
                ..Default::default()
            };
        }

        Self {
            vertices: Arc::new(vertices),
            triangles: Arc::new(triangles),
            ..Default::default()
        }
    }
}

#[cfg(not(tarpaulin_include))]
#[pymodule(gil_used = false)]
pub(crate) fn mesh(m: Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Mesh>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_backfills_placeholder_materials_and_adopts_other_material_names() {
        // 'self' has no material info at all yet (no `set_face_material`
        // call was ever made on it), while 'other' already has its single
        // triangle assigned to material "foo".
        let mut self_mesh = Mesh {
            vertices: Arc::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            triangles: Arc::new(vec![[0, 1, 2]]),
            ..Default::default()
        };
        assert!(self_mesh.face_materials.is_none());
        assert!(self_mesh.material_names.is_empty());

        let mut other_mesh = Mesh {
            vertices: Arc::new(vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]),
            triangles: Arc::new(vec![[0, 1, 2]]),
            ..Default::default()
        };
        other_mesh.set_face_material(Some("foo".to_string()));

        let other_material_names = other_mesh.material_names.clone();
        assert_eq!(other_material_names.as_ref(), &vec!["foo".to_string()]);

        self_mesh.append(&mut other_mesh);

        // 'self' adopted 'other's material names outright (moved via
        // `std::mem::take`), since it previously had none of its own.
        assert_eq!(self_mesh.material_names, other_material_names);
        // 'other' was reset to default empty state.
        assert!(other_mesh.material_names.is_empty());
        assert!(other_mesh.face_materials.is_none());
        assert!(other_mesh.face_colors.is_none());

        // 'self' now has face materials for both its own triangle
        // (backfilled with the -1 placeholder) and 'other's triangle
        // (unchanged, index 0, i.e., "foo").
        let face_materials = self_mesh
            .face_materials
            .expect("face materials should be set after append");
        assert_eq!(face_materials.as_ref(), &vec![-1, 0]);
        assert_eq!(self_mesh.triangles.len(), 2);
    }
}
