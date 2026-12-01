//! VTK XML readers and writers (`.vtp`, `.vti`, `.vtu`, `.vtr`, `.vts`, `.vtm`, `.pvd`, `.pvtp`, `.pvti`, `.pvtu`).
//!
//! Supports `ascii`, `binary` (inline base64, `UInt32`/`UInt64` headers), and `appended`
//! (`raw` `_` offset binary and `base64`), including `vtkZLibDataCompressor` compression.

use crate::error::{IoError, Result};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use paraviz_core::{
    ArrayData, CellType, DataArray, DataSet, FieldData, ImageData, MultiBlockDataSet, PolyData,
    RectilinearGrid, ScalarType, StructuredGrid, UnstructuredGrid,
};
use quick_xml::events::{BytesStart, Event};
use quick_xml::{Reader, XmlVersion};
use std::borrow::Cow;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

mod reader;
mod writer;

pub(crate) use reader::read_inline_vtk_xml;
pub use reader::read_vtk_xml_bytes;
pub use writer::{write_pvd_series, write_vtk_xml, write_vtk_xml_with_format, write_vtm};

/// Encoding mode for writing VTK XML files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VtkXmlFormat {
    Ascii,
    Binary,
    BinaryZlib,
    BinaryCompressed,
    Appended,
    AppendedCompressed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ByteOrder {
    LittleEndian,
    BigEndian,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeaderType {
    UInt32,
    UInt64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrayFormat {
    Ascii,
    Binary,
    Appended,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XmlDataType {
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float32,
    Float64,
}

impl XmlDataType {
    fn from_name(s: &str) -> Result<Self> {
        match s {
            "Int8" => Ok(Self::Int8),
            "UInt8" => Ok(Self::UInt8),
            "Int16" => Ok(Self::Int16),
            "UInt16" => Ok(Self::UInt16),
            "Int32" => Ok(Self::Int32),
            "UInt32" => Ok(Self::UInt32),
            "Int64" => Ok(Self::Int64),
            "UInt64" => Ok(Self::UInt64),
            "Float32" => Ok(Self::Float32),
            "Float64" => Ok(Self::Float64),
            other => Err(IoError::Parse(format!("Unsupported VTK XML type '{other}'"))),
        }
    }

    fn byte_size(self) -> usize {
        match self {
            Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float32 => 4,
            Self::Int64 | Self::UInt64 | Self::Float64 => 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppendedEncoding {
    Raw,
    Base64,
}

struct ExtractedAppended<'a> {
    xml_bytes: Cow<'a, [u8]>,
    encoding: AppendedEncoding,
    data: &'a [u8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XmlSection {
    None,
    PointData,
    CellData,
    FieldData,
    Points,
    Verts,
    Lines,
    Strips,
    Polys,
    Cells,
    Coordinates,
}

// ================================================================================================
// Readers
// ================================================================================================

/// Reads any VTK XML dataset file (`.vtp`, `.vti`, `.vtu`, `.vtr`, `.vts`, `.vtm`, `.pvd`).
pub fn read_vtk_xml(path: impl AsRef<Path>) -> Result<DataSet> {
    let path = path.as_ref();
    let bytes =
        crate::limits::read_file_limited(fs::File::open(path)?, crate::limits::MAX_ALLOC_BYTES)?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    read_vtk_xml_bytes(&bytes, base_dir)
}

/// Reads a `.pvd` collection into one dataset per unique timestep.
pub fn read_pvd_series(path: impl AsRef<Path>) -> Result<Vec<(f64, DataSet)>> {
    read_pvd_index(path.as_ref())?
        .into_iter()
        .map(|frame| Ok((frame.time, frame.load()?)))
        .collect()
}

#[derive(Debug, Clone)]
pub(crate) struct PvdFrame {
    pub(crate) time: f64,
    pieces: Vec<PvdPiece>,
}

#[derive(Debug, Clone)]
pub(crate) struct PvdPiece {
    time: f64,
    group: String,
    part: Option<u32>,
    path: PathBuf,
}

impl PvdFrame {
    pub(crate) fn load(&self) -> Result<DataSet> {
        if let [piece] = self.pieces.as_slice() {
            return crate::read_dataset(&piece.path);
        }
        let mut blocks = MultiBlockDataSet::new();
        let mut names = std::collections::HashSet::new();
        for (index, piece) in self.pieces.iter().enumerate() {
            let part = piece
                .part
                .map_or(index.to_string(), |part| part.to_string());
            let mut label = if piece.group.is_empty() {
                format!("part_{part}")
            } else {
                format!("{}/part_{part}", piece.group)
            };
            while !names.insert(label.clone()) {
                label.push('_');
            }
            blocks.add_block(label, crate::read_dataset(&piece.path)?);
        }
        Ok(DataSet::MultiBlock(blocks))
    }
}

pub(crate) fn parse_pvd_piece(event: &BytesStart<'_>, base_dir: &Path) -> Result<Option<PvdPiece>> {
    let mut time = 0.0f64;
    let mut group = String::new();
    let mut part = None;
    let mut file = None;
    for attr in event.attributes() {
        let attr = attr?;
        let val = attr.normalized_value(XmlVersion::Implicit1_0)?;
        match attr.key.as_ref() {
            "timestep" => {
                time = val
                    .parse()
                    .map_err(|_| IoError::Parse(format!("Invalid PVD timestep '{val}'")))?;
                if !time.is_finite() {
                    return Err(IoError::Parse(format!("Invalid PVD timestep '{val}'")));
                }
                if time == 0.0 {
                    time = 0.0;
                }
            }
            "group" => group = val.into_owned(),
            "part" => {
                part = Some(
                    val.parse()
                        .map_err(|_| IoError::Parse(format!("Invalid PVD part '{val}'")))?,
                );
            }
            "file" => file = Some(val.into_owned()),
            _ => {}
        }
    }
    file.map(|file| {
        let path = crate::limits::resolve_safe_path(base_dir, file)?;
        Ok(PvdPiece {
            time,
            group,
            part,
            path,
        })
    })
    .transpose()
}

pub(crate) fn group_pvd_frames(mut pieces: Vec<PvdPiece>) -> Vec<PvdFrame> {
    pieces.sort_by(|a, b| {
        a.time
            .total_cmp(&b.time)
            .then_with(|| a.group.cmp(&b.group))
            .then_with(|| a.part.cmp(&b.part))
    });
    let mut frames: Vec<PvdFrame> = Vec::new();
    for piece in pieces {
        if let Some(frame) = frames.last_mut().filter(|frame| frame.time == piece.time) {
            frame.pieces.push(piece);
        } else {
            frames.push(PvdFrame {
                time: piece.time,
                pieces: vec![piece],
            });
        }
    }
    frames
}

pub(crate) fn read_pvd_index(path: &Path) -> Result<Vec<PvdFrame>> {
    let bytes = crate::limits::read_to_end_limited(
        fs::File::open(path)?,
        crate::limits::MAX_DECOMPRESSED_BYTES,
    )?;
    let content = std::str::from_utf8(&bytes).map_err(|e| IoError::Parse(e.to_string()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut reader = Reader::from_str(content);
    reader.config_mut().trim_text(true);
    let mut pieces = Vec::new();
    loop {
        match reader.read_event()? {
            Event::Start(e) | Event::Empty(e) if e.name().as_ref() == "DataSet" => {
                pieces.extend(parse_pvd_piece(&e, base_dir)?);
            }
            Event::Eof => return Ok(group_pvd_frames(pieces)),
            _ => {}
        }
    }
}
