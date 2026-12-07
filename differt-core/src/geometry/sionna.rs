use std::{
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use indexmap::IndexMap;
use nalgebra::{Matrix4, Unit, Vector3};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyType},
};
use serde::{Deserialize, de};

/// A scene as loaded from a Sionna-compatible XML file.
///
/// Only a subset of the XML file is actually used.
///
/// This scene acts as a bridge between Sionna and DiffeRT,
/// and is essentially used to quickly load scenes from Sionna
/// and export them as a :class:`Scene<differt.geometry.Scene>`.
///
/// Warning:
///     We are still open to better ways to parse those XML files,
///     please reach out us if you would like to help!
#[pyclass]
#[derive(Debug, Default)]
pub(crate) struct SionnaScene {
    /// dict[str, Material]: A mapping between material IDs and actual materials.
    ///
    /// Currently, only BSDF materials are used.
    pub(crate) materials: IndexMap<String, Material>,
    /// dict[str, Shape]: A mapping between shape IDs and actual shapes.
    ///
    /// Currently, only shapes from files are supported.
    ///
    /// Also, any face normals attribute is ignored, as normals are
    /// recomputed using JAX arrays in the :mod:`differt` module.
    pub(crate) shapes: IndexMap<String, Shape>,
    pub(crate) cached_materials: OnceLock<Py<PyDict>>,
    pub(crate) cached_shapes: OnceLock<Py<PyDict>>,
}

impl Clone for SionnaScene {
    fn clone(&self) -> Self {
        Self {
            materials: self.materials.clone(),
            shapes: self.shapes.clone(),
            cached_materials: OnceLock::new(),
            cached_shapes: OnceLock::new(),
        }
    }
}

impl<'de> Deserialize<'de> for SionnaScene {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        struct SceneVisitor;

        impl<'de> de::Visitor<'de> for SceneVisitor {
            type Value = SionnaScene;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a Sionna/Mitsuba <scene> element")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: de::MapAccess<'de>,
            {
                let mut materials = IndexMap::new();
                let mut shapes = IndexMap::new();

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "bsdf" => {
                            let material: Material = map.next_value()?;
                            match materials.entry(material.id.clone()) {
                                indexmap::map::Entry::Vacant(entry) => {
                                    entry.insert(material);
                                },
                                indexmap::map::Entry::Occupied(_) => {
                                    log::warn!(
                                        "duplicate material ID '{}', the latter was ignored '{:?}'",
                                        material.id,
                                        material
                                    );
                                },
                            }
                        },
                        "shape" => {
                            let shape: Shape = map.next_value()?;
                            match shapes.entry(shape.id.clone()) {
                                indexmap::map::Entry::Vacant(entry) => {
                                    entry.insert(shape);
                                },
                                indexmap::map::Entry::Occupied(_) => {
                                    log::warn!(
                                        "duplicate shape ID '{}', the latter was ignored '{:?}'",
                                        shape.id,
                                        shape
                                    );
                                },
                            }
                        },
                        _ => {
                            let _: de::IgnoredAny = map.next_value()?;
                        },
                    }
                }

                Ok(SionnaScene {
                    materials,
                    shapes,
                    cached_materials: OnceLock::new(),
                    cached_shapes: OnceLock::new(),
                })
            }
        }

        deserializer.deserialize_map(SceneVisitor)
    }
}

/// A basic material, that can be linked to EM properties.
#[pyclass]
#[derive(Clone, Debug, Default)]
pub(crate) struct Material {
    /// str: The material name.
    ///
    /// This can be, e.g., an ITU identifier.
    #[pyo3(get)]
    pub(crate) name: String,
    /// str: The material ID.
    ///
    /// This is used to match the material id used in shapes.
    #[pyo3(get)]
    pub(crate) id: String,
    /// tuple[float, float, float]: The material color, used for plotting.
    ///
    /// The color is obtained from a---possibly-nested---``<rgb>`` element,
    /// or from a ``<string>`` element with a ``type`` attribute. In the latter
    /// case, the color is chosen from a predefined list of colors.
    pub(crate) color: [f32; 3],
    /// typing.Optional[float]: The thickness of the material.
    #[pyo3(get)]
    pub(crate) thickness: Option<f32>,
}

#[pymethods]
impl Material {
    /// tuple[float, float, float]: The material color, used for plotting.
    #[getter]
    fn color(&self) -> (f32, f32, f32) {
        (self.color[0], self.color[1], self.color[2])
    }
}

fn parse_floats(value: &str) -> Result<Vec<f32>, String> {
    value
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<f32>().map_err(|e| e.to_string()))
        .collect()
}

fn deserialize_rgb<'de, D>(deserializer: D) -> Result<[f32; 3], D::Error>
where
    D: de::Deserializer<'de>,
{
    let value = <String>::deserialize(deserializer)?;
    let floats = parse_floats(&value).map_err(de::Error::custom)?;

    match floats.as_slice() {
        [v] => Ok([*v, *v, *v]),
        [r, g, b] => Ok([*r, *g, *b]),
        _ => {
            Err(de::Error::custom(
                "value of <rgb> element must contain one or three floats",
            ))
        },
    }
}

fn itu_material_color(itu_type: &str) -> [f32; 3] {
    match itu_type {
        // Copied from Sionna-RT's code, to match their colors:
        // https://github.com/NVlabs/sionna-rt/blob/main/src/sionna/rt/radio_materials/itu_material.py
        "vacuum" => [0.8, 0.8, 0.8],
        "marble" => [0.701, 0.644, 0.485],
        "concrete" => [0.539, 0.539, 0.539],
        "wood" => [0.266, 0.109, 0.060],
        "metal" => [0.220, 0.220, 0.254],
        "brick" => [0.402, 0.112, 0.087],
        "glass" => [0.168, 0.139, 0.509],
        "floorboard" => [0.539, 0.386, 0.025],
        "ceiling_board" => [0.376, 0.539, 0.117],
        "chipboard" => [0.509, 0.159, 0.323],
        "plasterboard" => [0.051, 0.539, 0.133],
        "plywood" => [0.136, 0.076, 0.539],
        "very_dry_ground" => [0.539, 0.319, 0.223],
        "medium_dry_ground" => [0.539, 0.181, 0.076],
        "wet_ground" => [0.539, 0.027, 0.147],
        "clear_acrylic" => [0.8, 0.9, 0.95],
        "vinyl_tile" => [0.75, 0.75, 0.72],
        "carpet_tile" => [0.32, 0.35, 0.42],
        "asphalt_concrete" => [0.18, 0.18, 0.18],
        other => {
            log::warn!("unknown material type: {other:#?}, using default color, i.e., black");
            [0.0, 0.0, 0.0]
        },
    }
}

impl<'de> Deserialize<'de> for Material {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        #[derive(Debug, Deserialize)]
        struct RgbElem {
            #[serde(rename(deserialize = "@value"), deserialize_with = "deserialize_rgb")]
            color: [f32; 3],
        }

        #[derive(Debug, Deserialize)]
        struct StringElem {
            #[serde(rename = "@name")]
            name: String,
            #[serde(rename = "@value")]
            value: String,
        }

        #[derive(Debug, Deserialize)]
        struct FloatElem {
            #[serde(rename = "@name")]
            name: String,
            #[serde(rename = "@value")]
            value: f32,
        }

        #[derive(Debug, Deserialize)]
        struct NestedBsdf {
            #[serde(rename = "rgb", default)]
            rgb: Option<RgbElem>,
        }

        #[derive(Debug, Default)]
        struct RawBsdf {
            r#type: Option<String>,
            id: Option<String>,
            bsdf: Option<NestedBsdf>,
            rgb: Vec<RgbElem>,
            strings: Vec<StringElem>,
            floats: Vec<FloatElem>,
        }

        struct RawBsdfVisitor;

        impl<'de> de::Visitor<'de> for RawBsdfVisitor {
            type Value = RawBsdf;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a <bsdf> element")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: de::MapAccess<'de>,
            {
                let mut raw = RawBsdf::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "@type" => raw.r#type = Some(map.next_value()?),
                        "@id" => raw.id = Some(map.next_value()?),
                        "bsdf" => raw.bsdf = Some(map.next_value()?),
                        "rgb" => raw.rgb.push(map.next_value()?),
                        "string" => raw.strings.push(map.next_value()?),
                        "float" => raw.floats.push(map.next_value()?),
                        _ => {
                            let _: de::IgnoredAny = map.next_value()?;
                        },
                    }
                }
                Ok(raw)
            }
        }

        let raw = deserializer.deserialize_map(RawBsdfVisitor)?;
        let raw_type = raw
            .r#type
            .ok_or_else(|| de::Error::missing_field("@type"))?;
        let raw_id = raw.id.ok_or_else(|| de::Error::missing_field("@id"))?;

        match raw_type.as_str() {
            "twosided" => {
                let rgb = raw
                    .bsdf
                    .and_then(|b| b.rgb)
                    .or_else(|| raw.rgb.into_iter().next());
                let color = match rgb {
                    Some(RgbElem { color }) => color,
                    None => {
                        log::warn!(
                            "material {:#?} is missing an <rgb> element, using default color, \
                             i.e., black",
                            raw_id
                        );
                        [0.0, 0.0, 0.0]
                    },
                };
                Ok(Material {
                    name: raw_id.strip_prefix("mat-").unwrap_or(&raw_id).to_string(),
                    id: raw_id,
                    color,
                    thickness: None,
                })
            },
            "diffuse" | "radio-material" | "absorber" => {
                let mut thickness: Option<f32> = None;
                for f in raw.floats {
                    if f.name == "thickness" {
                        if thickness.is_some() {
                            return Err(de::Error::custom("duplicate field `thickness`"));
                        }
                        thickness = Some(f.value);
                    }
                }
                let color = match raw.rgb.into_iter().next() {
                    Some(RgbElem { color }) => color,
                    None => {
                        log::warn!(
                            "material {:#?} is missing an <rgb> element, using default color, \
                             i.e., black",
                            raw_id
                        );
                        [0.0, 0.0, 0.0]
                    },
                };
                Ok(Material {
                    name: raw_id.strip_prefix("mat-").unwrap_or(&raw_id).to_string(),
                    id: raw_id,
                    color,
                    thickness,
                })
            },
            "itu-radio-material" => {
                let mut itu_type: Option<String> = None;
                for s in raw.strings {
                    if s.name == "type" {
                        if itu_type.is_some() {
                            return Err(de::Error::custom("duplicate field `type`"));
                        }
                        itu_type = Some(s.value);
                    }
                }
                let itu_type = itu_type.ok_or_else(|| {
                    de::Error::custom("missing field `type` in itu-radio-material")
                })?;

                let mut thickness: Option<f32> = None;
                for f in raw.floats {
                    if f.name == "thickness" {
                        if thickness.is_some() {
                            return Err(de::Error::custom("duplicate field `thickness`"));
                        }
                        thickness = Some(f.value);
                    }
                }

                let color = raw
                    .rgb
                    .into_iter()
                    .next()
                    .map(|r| r.color)
                    .unwrap_or_else(|| itu_material_color(&itu_type));

                Ok(Material {
                    name: format!("itu_{itu_type}"),
                    id: raw_id,
                    color,
                    thickness,
                })
            },
            other => {
                log::warn!(
                    "unsupported BSDF type {other:#?} for material {:#?}, using fallback defaults",
                    raw_id
                );
                let color = raw
                    .rgb
                    .into_iter()
                    .next()
                    .map(|r| r.color)
                    .unwrap_or([0.0, 0.0, 0.0]);
                Ok(Material {
                    name: raw_id.strip_prefix("mat-").unwrap_or(&raw_id).to_string(),
                    id: raw_id,
                    color,
                    thickness: None,
                })
            },
        }
    }
}

/// A shape, that is part of a scene.
#[pyclass]
#[derive(Clone, Debug)]
pub(crate) struct Shape {
    /// str: The type of the shape file.
    ///
    /// E.g., `ply` for Stanford PLY format.
    #[pyo3(get)]
    pub(crate) r#type: String,
    /// str: The shape ID.
    ///
    /// It should be unique (in a given scene).
    #[pyo3(get)]
    pub(crate) id: String,
    /// str: The path to the shape file.
    ///
    /// This path is relative to the scene config file.
    #[pyo3(get)]
    pub(crate) file: String,
    /// str: The material ID attached to this object.
    #[pyo3(get)]
    pub(crate) material_id: String,
    /// Optional 4x4 homogeneous `to_world` transformation matrix.
    pub(crate) to_world: Option<Matrix4<f32>>,
}

fn parse_vec3_attr(
    value: Option<&str>,
    x: Option<f32>,
    y: Option<f32>,
    z: Option<f32>,
    default: f32,
) -> Result<Vector3<f32>, String> {
    if let Some(val) = value {
        let floats = parse_floats(val)?;
        match floats.as_slice() {
            [v] => Ok(Vector3::new(*v, *v, *v)),
            [vx, vy, vz] => Ok(Vector3::new(*vx, *vy, *vz)),
            _ => {
                Err(format!(
                    "expected 1 or 3 floats in vector attribute, got {val:?}"
                ))
            },
        }
    } else {
        Ok(Vector3::new(
            x.unwrap_or(default),
            y.unwrap_or(default),
            z.unwrap_or(default),
        ))
    }
}

fn parse_transform_matrix(steps: Vec<TransformStep>) -> Result<Matrix4<f32>, String> {
    let mut acc = Matrix4::<f32>::identity();
    for step in steps {
        let m = match step {
            TransformStep::Translate { x, y, z, value } => {
                let v = parse_vec3_attr(value.as_deref(), x, y, z, 0.0)?;
                Matrix4::new_translation(&v)
            },
            TransformStep::Scale { x, y, z, value } => {
                let v = parse_vec3_attr(value.as_deref(), x, y, z, 1.0)?;
                Matrix4::new_nonuniform_scaling(&v)
            },
            TransformStep::Rotate { x, y, z, angle } => {
                let axis = Vector3::new(x.unwrap_or(0.0), y.unwrap_or(0.0), z.unwrap_or(0.0));
                let norm = axis.norm();
                if norm == 0.0 {
                    Matrix4::identity()
                } else {
                    let unit_axis = Unit::new_unchecked(axis / norm);
                    Matrix4::from_axis_angle(&unit_axis, angle.to_radians())
                }
            },
            TransformStep::Matrix { value } => {
                let floats = parse_floats(&value)?;
                if floats.len() != 16 {
                    return Err(format!(
                        "<matrix> must contain 16 floats, got {}",
                        floats.len()
                    ));
                }
                Matrix4::from_row_slice(&floats)
            },
            TransformStep::LookAt { origin, target, up } => {
                let o = parse_vec3_attr(Some(&origin), None, None, None, 0.0)?;
                let t = parse_vec3_attr(Some(&target), None, None, None, 0.0)?;
                let u = parse_vec3_attr(up.as_deref(), None, None, None, 0.0)
                    .unwrap_or_else(|_| Vector3::new(0.0, 0.0, 1.0));
                let dir = (t - o).normalize();
                let left = u.cross(&dir).normalize();
                let new_up = dir.cross(&left);
                Matrix4::new(
                    left.x, new_up.x, dir.x, o.x, left.y, new_up.y, dir.y, o.y, left.z, new_up.z,
                    dir.z, o.z, 0.0, 0.0, 0.0, 1.0,
                )
            },
        };
        // Mitsuba composes transform children sequentially: first child applies first.
        acc = m * acc;
    }
    Ok(acc)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum TransformStep {
    Translate {
        #[serde(rename = "@x")]
        x: Option<f32>,
        #[serde(rename = "@y")]
        y: Option<f32>,
        #[serde(rename = "@z")]
        z: Option<f32>,
        #[serde(rename = "@value")]
        value: Option<String>,
    },
    Scale {
        #[serde(rename = "@x")]
        x: Option<f32>,
        #[serde(rename = "@y")]
        y: Option<f32>,
        #[serde(rename = "@z")]
        z: Option<f32>,
        #[serde(rename = "@value")]
        value: Option<String>,
    },
    Rotate {
        #[serde(rename = "@x")]
        x: Option<f32>,
        #[serde(rename = "@y")]
        y: Option<f32>,
        #[serde(rename = "@z")]
        z: Option<f32>,
        #[serde(rename = "@angle", default)]
        angle: f32,
    },
    Matrix {
        #[serde(rename = "@value")]
        value: String,
    },
    LookAt {
        #[serde(rename = "@origin")]
        origin: String,
        #[serde(rename = "@target")]
        target: String,
        #[serde(rename = "@up")]
        up: Option<String>,
    },
}

impl<'de> Deserialize<'de> for Shape {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        #[derive(Debug, Deserialize)]
        struct ShapeString {
            #[serde(rename = "@name")]
            name: String,
            #[serde(rename = "@value")]
            value: String,
        }

        #[derive(Debug, Deserialize)]
        struct ShapeRef {
            #[serde(rename = "@id")]
            id: String,
        }

        #[derive(Debug, Deserialize)]
        struct ShapeTransform {
            #[serde(rename = "@name", default)]
            name: Option<String>,
            #[serde(rename = "$value", default)]
            steps: Vec<TransformStep>,
        }

        #[derive(Debug, Default)]
        struct RawShape {
            r#type: Option<String>,
            id: String,
            strings: Vec<ShapeString>,
            refs: Vec<ShapeRef>,
            transforms: Vec<ShapeTransform>,
        }

        struct RawShapeVisitor;

        impl<'de> de::Visitor<'de> for RawShapeVisitor {
            type Value = RawShape;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a <shape> element")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: de::MapAccess<'de>,
            {
                let mut raw = RawShape::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "@type" => raw.r#type = Some(map.next_value()?),
                        "@id" => raw.id = map.next_value()?,
                        "string" => raw.strings.push(map.next_value()?),
                        "ref" => raw.refs.push(map.next_value()?),
                        "transform" => raw.transforms.push(map.next_value()?),
                        _ => {
                            let _: de::IgnoredAny = map.next_value()?;
                        },
                    }
                }
                Ok(raw)
            }
        }

        let raw = deserializer.deserialize_map(RawShapeVisitor)?;
        let raw_type = raw
            .r#type
            .ok_or_else(|| de::Error::missing_field("@type"))?;

        let mut file = String::new();
        for s in raw.strings {
            if s.name == "filename" {
                file = s.value;
                break;
            }
        }

        let material_id = raw
            .refs
            .into_iter()
            .next()
            .map(|r| r.id)
            .unwrap_or_default();

        let mut to_world: Option<Matrix4<f32>> = None;
        for tf in raw.transforms {
            if tf.name.as_deref().unwrap_or("to_world") == "to_world" && !tf.steps.is_empty() {
                let m = parse_transform_matrix(tf.steps).map_err(de::Error::custom)?;
                to_world = Some(match to_world {
                    Some(prev) => m * prev,
                    None => m,
                });
            }
        }

        Ok(Shape {
            r#type: raw_type,
            id: raw.id,
            file,
            material_id,
            to_world,
        })
    }
}

#[pymethods]
impl SionnaScene {
    /// dict[str, Material]: A mapping between material IDs and actual materials.
    #[getter]
    fn materials<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if let Some(dict) = self.cached_materials.get() {
            return Ok(dict.bind(py).clone());
        }
        let dict = PyDict::new(py);
        for (k, v) in &self.materials {
            dict.set_item(k, v.clone())?;
        }
        let _ = self.cached_materials.set(dict.clone().unbind());
        Ok(dict)
    }

    /// dict[str, Shape]: A mapping between shape IDs and actual shapes.
    #[getter]
    fn shapes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if let Some(dict) = self.cached_shapes.get() {
            return Ok(dict.bind(py).clone());
        }
        let dict = PyDict::new(py);
        for (k, v) in &self.shapes {
            dict.set_item(k, v.clone())?;
        }
        let _ = self.cached_shapes.set(dict.clone().unbind());
        Ok(dict)
    }

    /// Load a Sionna scene from a XML file.
    ///
    /// Args:
    ///     file (os.PathLike[str] | str): The path to the XML file.
    ///
    /// Returns:
    ///     SionnaScene: The corresponding scene.
    #[classmethod]
    #[pyo3(name = "load_xml")]
    pub(crate) fn py_load_xml(cls: &Bound<'_, PyType>, file: PathBuf) -> PyResult<Self> {
        cls.py().allow_threads(|| Self::load_xml(&file))
    }
}

impl SionnaScene {
    pub(crate) fn load_xml(file: &Path) -> PyResult<Self> {
        let input = BufReader::new(File::open(file)?);
        quick_xml::de::from_reader(input).map_err(|err| {
            PyValueError::new_err(format!(
                "An error occurred while reading XML file {file:#?}: {}",
                err
            ))
        })
    }
}

#[cfg(not(tarpaulin_include))]
#[pymodule(gil_used = false)]
pub(crate) fn sionna(m: Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Material>()?;
    m.add_class::<SionnaScene>()?;
    m.add_class::<Shape>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserializes_twosided_material_without_rgb() {
        let xml = r#"
            <bsdf type="twosided" id="mat-wall">
                <bsdf type="diffuse"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "mat-wall");
        assert_eq!(material.name, "wall");
        assert_eq!(material.color, [0.0, 0.0, 0.0]);
        assert_eq!(material.thickness, None);
    }

    #[test]
    fn deserializes_diffuse_material_without_rgb() {
        let xml = r#"
            <bsdf type="diffuse" id="default-bsdf"/>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "default-bsdf");
        assert_eq!(material.name, "default-bsdf");
        assert_eq!(material.color, [0.0, 0.0, 0.0]);
        assert_eq!(material.thickness, None);
    }

    #[test]
    fn deserializes_diffuse_material_with_rgb() {
        let xml = r#"
            <bsdf type="diffuse" id="mat-concrete">
                <rgb value="0.539 0.539 0.539"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "mat-concrete");
        assert_eq!(material.name, "concrete");
        assert_eq!(material.color, [0.539, 0.539, 0.539]);
        assert_eq!(material.thickness, None);
    }

    #[test]
    fn deserializes_twosided_material_with_rgb() {
        let xml = r#"
            <bsdf type="twosided" id="mat-glass">
                <bsdf type="diffuse">
                    <rgb value="0.168 0.139 0.509"/>
                </bsdf>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "mat-glass");
        assert_eq!(material.name, "glass");
        assert_eq!(material.color, [0.168, 0.139, 0.509]);
        assert_eq!(material.thickness, None);
    }

    #[test]
    fn deserializes_twosided_with_nested_diffuse_with_rgb() {
        let xml = r#"
            <bsdf type="twosided" id="mat-wood">
                <bsdf type="diffuse">
                    <rgb value="0.266 0.109 0.060"/>
                </bsdf>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "mat-wood");
        assert_eq!(material.name, "wood");
        assert_eq!(material.color, [0.266, 0.109, 0.060]);
    }

    #[test]
    fn deserializes_itu_marble() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="marble">
                <string name="type" value="marble"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "marble");
        assert_eq!(material.name, "itu_marble");
        assert_eq!(material.color, [0.701, 0.644, 0.485]);
        assert_eq!(material.thickness, None);
    }

    #[test]
    fn deserializes_itu_concrete() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="concrete">
                <string name="type" value="concrete"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "concrete");
        assert_eq!(material.name, "itu_concrete");
        assert_eq!(material.color, [0.539, 0.539, 0.539]);
    }

    #[test]
    fn deserializes_itu_wood() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="wood">
                <string name="type" value="wood"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_wood");
        assert_eq!(material.color, [0.266, 0.109, 0.060]);
    }

    #[test]
    fn deserializes_itu_metal() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="metal">
                <string name="type" value="metal"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_metal");
        assert_eq!(material.color, [0.220, 0.220, 0.254]);
    }

    #[test]
    fn deserializes_itu_brick() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="brick">
                <string name="type" value="brick"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_brick");
        assert_eq!(material.color, [0.402, 0.112, 0.087]);
    }

    #[test]
    fn deserializes_itu_glass() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="glass">
                <string name="type" value="glass"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_glass");
        assert_eq!(material.color, [0.168, 0.139, 0.509]);
    }

    #[test]
    fn deserializes_itu_floorboard() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="floorboard">
                <string name="type" value="floorboard"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_floorboard");
        assert_eq!(material.color, [0.539, 0.386, 0.025]);
    }

    #[test]
    fn deserializes_itu_ceiling_board() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="ceiling">
                <string name="type" value="ceiling_board"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_ceiling_board");
        assert_eq!(material.color, [0.376, 0.539, 0.117]);
    }

    #[test]
    fn deserializes_itu_chipboard() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="chipboard">
                <string name="type" value="chipboard"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_chipboard");
        assert_eq!(material.color, [0.509, 0.159, 0.323]);
    }

    #[test]
    fn deserializes_itu_plasterboard() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="plasterboard">
                <string name="type" value="plasterboard"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_plasterboard");
        assert_eq!(material.color, [0.051, 0.539, 0.133]);
    }

    #[test]
    fn deserializes_itu_plywood() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="plywood">
                <string name="type" value="plywood"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_plywood");
        assert_eq!(material.color, [0.136, 0.076, 0.539]);
    }

    #[test]
    fn deserializes_itu_very_dry_ground() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="ground">
                <string name="type" value="very_dry_ground"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_very_dry_ground");
        assert_eq!(material.color, [0.539, 0.319, 0.223]);
    }

    #[test]
    fn deserializes_itu_medium_dry_ground() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="ground">
                <string name="type" value="medium_dry_ground"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_medium_dry_ground");
        assert_eq!(material.color, [0.539, 0.181, 0.076]);
    }

    #[test]
    fn deserializes_itu_wet_ground() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="ground">
                <string name="type" value="wet_ground"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_wet_ground");
        assert_eq!(material.color, [0.539, 0.027, 0.147]);
    }

    #[test]
    fn deserializes_itu_vacuum() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="vacuum">
                <string name="type" value="vacuum"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_vacuum");
        assert_eq!(material.color, [0.8, 0.8, 0.8]);
    }

    #[test]
    fn deserializes_itu_clear_acrylic() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="acrylic">
                <string name="type" value="clear_acrylic"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_clear_acrylic");
        assert_eq!(material.color, [0.8, 0.9, 0.95]);
    }

    #[test]
    fn deserializes_itu_vinyl_tile() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="vinyl">
                <string name="type" value="vinyl_tile"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_vinyl_tile");
        assert_eq!(material.color, [0.75, 0.75, 0.72]);
    }

    #[test]
    fn deserializes_itu_carpet_tile() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="carpet">
                <string name="type" value="carpet_tile"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_carpet_tile");
        assert_eq!(material.color, [0.32, 0.35, 0.42]);
    }

    #[test]
    fn deserializes_itu_asphalt_concrete() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="asphalt">
                <string name="type" value="asphalt_concrete"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_asphalt_concrete");
        assert_eq!(material.color, [0.18, 0.18, 0.18]);
    }

    #[test]
    fn deserializes_itu_unknown_type() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="unknown">
                <string name="type" value="unknown_material_type"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.name, "itu_unknown_material_type");
        // Unknown types default to black
        assert_eq!(material.color, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn deserializes_itu_thickness() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="window">
                <string name="type" value="glass"/>
                <float name="thickness" value="0.01"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "window");
        assert_eq!(material.name, "itu_glass");
        assert_eq!(material.color, [0.168, 0.139, 0.509]);
        assert_eq!(material.thickness, Some(0.01));
    }

    #[test]
    fn deserializes_itu_material_without_thickness() {
        let xml = r#"
            <bsdf type="itu-radio-material" id="marble">
                <string name="type" value="marble"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "marble");
        assert_eq!(material.name, "itu_marble");
        assert_eq!(material.thickness, None);
    }

    #[test]
    fn deserializes_itu_material_with_duplicate_thickness_errors() {
        // Now that `thickness` is actually deserialized from `<float>`
        // elements (instead of being `#[serde(skip)]`ped), a second
        // `<float name="thickness">` element is recognized as a duplicate
        // of the same field and must be rejected.
        let xml = r#"
            <bsdf type="itu-radio-material" id="window">
                <string name="type" value="glass"/>
                <float name="thickness" value="0.01"/>
                <float name="thickness" value="0.02"/>
            </bsdf>
        "#;

        let result: Result<Material, _> = quick_xml::de::from_str(xml);

        assert!(
            result.is_err(),
            "duplicate <float> (thickness) elements should be rejected, got {result:?}"
        );
    }

    #[test]
    fn deserializes_material_without_mat_prefix() {
        let xml = r#"
            <bsdf type="diffuse" id="simple_name"/>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        // ID without "mat-" prefix should be kept as-is
        assert_eq!(material.id, "simple_name");
        assert_eq!(material.name, "simple_name");
    }

    #[test]
    fn deserializes_material_with_different_prefixes() {
        let xml = r#"
            <bsdf type="diffuse" id="custom-prefix-test"/>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        // Only "mat-" prefix is stripped, others are kept
        assert_eq!(material.id, "custom-prefix-test");
        assert_eq!(material.name, "custom-prefix-test");
    }

    #[test]
    fn deserializes_diffuse_with_zero_rgb() {
        let xml = r#"
            <bsdf type="diffuse" id="black-material">
                <rgb value="0.0 0.0 0.0"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.color, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn deserializes_diffuse_with_max_rgb() {
        let xml = r#"
            <bsdf type="diffuse" id="white-material">
                <rgb value="1.0 1.0 1.0"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.color, [1.0, 1.0, 1.0]);
    }

    #[test]
    fn deserializes_diffuse_with_mixed_rgb_values() {
        let xml = r#"
            <bsdf type="diffuse" id="mixed">
                <rgb value="0.1 0.5 0.9"/>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.color, [0.1, 0.5, 0.9]);
    }

    #[test]
    fn deserializes_twosided_with_multiple_mat_prefixes() {
        let xml = r#"
            <bsdf type="twosided" id="mat-mat-double">
                <bsdf type="diffuse">
                    <rgb value="0.5 0.5 0.5"/>
                </bsdf>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        // Only first "mat-" is stripped
        assert_eq!(material.id, "mat-mat-double");
        assert_eq!(material.name, "mat-double");
    }

    #[test]
    fn deserializes_sionna_real_world_glass() {
        // Real example from simple_street_canyon.xml
        let xml = r#"
            <bsdf type="twosided" id="mat-itu_glass">
                <bsdf type="diffuse">
                    <rgb value="0.212230 0.564711 0.799103"/>
                </bsdf>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "mat-itu_glass");
        assert_eq!(material.name, "itu_glass");
        assert_eq!(material.color[0], 0.212230);
        assert_eq!(material.color[1], 0.564711);
        assert_eq!(material.color[2], 0.799103);
    }

    #[test]
    fn deserializes_sionna_real_world_wood() {
        // Real example from simple_street_canyon.xml
        let xml = r#"
            <bsdf type="twosided" id="mat-itu_wood">
                <bsdf type="diffuse">
                    <rgb value="0.508881 0.168269 0.059511"/>
                </bsdf>
            </bsdf>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "mat-itu_wood");
        assert_eq!(material.name, "itu_wood");
    }

    #[test]
    fn deserializes_osm_buildings_style_diffuse() {
        // Real example pattern from OSM buildings XML
        let xml = r#"
            <bsdf type="diffuse" id="default-bsdf"/>
        "#;

        let material: Material = quick_xml::de::from_str(xml).expect("material should parse");

        assert_eq!(material.id, "default-bsdf");
        // Defaults to black when no RGB
        assert_eq!(material.color, [0.0, 0.0, 0.0]);
    }
}
