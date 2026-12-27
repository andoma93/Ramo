//! Batch gate and up rows for a single top-eight set. Each projection has the
//! same input. Down projections depend on distinct activations and stay separate.
use super::{EXPERTS, INNER, Result, TOP, WIDTH, finite};
use inferrax::{GpuQuantMatrix, QuantEngine, QuantFormat, QuantMatrix};
use serde_json::Value;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Component, Path};

const ROWS: usize = TOP * 2 * INNER;
pub const PLANES: usize = 2 * TOP;
pub const BYTES: usize = ROWS * (WIDTH / 2 + 4 * (WIDTH / 64));

struct Source {
    file: File,
    start: u64,
    per_id: usize,
}

fn json(file: &mut File, size: u64) -> Result<Value> {
    if size == 0 || size > 16 * 1024 * 1024 {
        return Err("Invalid metadata length".into());
    }
    let mut buffer = vec![0; size as usize];
    file.read_exact(&mut buffer)
        .map_err(|_| "Truncated checkpoint metadata")?;
    serde_json::from_slice(&buffer).map_err(|_| "Invalid checkpoint metadata".into())
}

impl Source {
    fn open(model: &Path, index: &Value, name: &str, per_id: usize) -> Result<Self> {
        let filename = index["weight_map"][name]
            .as_str()
            .ok_or("Missing packed expert plane")?;
        let path = Path::new(filename);
        if !matches!(path.components().next(), Some(Component::Normal(_)))
            || path.components().count() != 1
            || !filename.ends_with(".safetensors")
        {
            return Err("Invalid shard filename".into());
        }
        let mut file = File::open(model.join(path)).map_err(|_| "Could not open expert shard")?;
        let meta = file
            .metadata()
            .map_err(|_| "Missing expert shard metadata")?;
        if !meta.is_file() {
            return Err("Expected a regular shard".into());
        }
        let mut len = [0; 8];
        file.read_exact(&mut len)
            .map_err(|_| "Missing SafeTensors header")?;
        let size = u64::from_le_bytes(len);
        let header = json(&mut file, size)?;
        let offsets = &header[name]["data_offsets"];
        let begin = offsets[0].as_u64().ok_or("Missing tensor start")?;
        let end = offsets[1].as_u64().ok_or("Missing tensor end")?;
        // Checkpoint already validated every shape and dtype. Check the
        // exact packed size and bounds again before issuing positional reads.
        if end.checked_sub(begin) != Some((per_id * EXPERTS) as u64)
            || end > meta.len().saturating_sub(8 + size)
        {
            return Err("Invalid packed expert range".into());
        }
        Ok(Self {
            file,
            start: 8 + size + begin,
            per_id,
        })
    }

    fn read_into(&self, id: usize, out: &mut [u8]) -> Result<()> {
        if id >= EXPERTS || out.len() != self.per_id {
            return Err("Invalid expert plane selection".into());
        }
        self.file
            .read_exact_at(out, self.start + (id * self.per_id) as u64)
            .map_err(|_| "Could not read expert plane".into())
    }
}

pub struct Gates {
    engine: QuantEngine,
    sources: Vec<(usize, [Source; 2])>,
    resident: Option<([usize; TOP], GpuQuantMatrix)>,
    pub uploaded: bool,
    pub replaced: bool,
}

impl Gates {
    pub fn open(model: &Path, layer: usize) -> Result<Self> {
        let mut file = File::open(model.join("model.safetensors.index.json"))
            .map_err(|_| "Missing shard index")?;
        let size = file.metadata().map_err(|_| "Invalid shard index")?.len();
        let index = json(&mut file, size)?;
        let layout = QuantFormat::Int4Affine.layout(ROWS, WIDTH)?;
        if layout.total_bytes != BYTES {
            return Err("Unexpected G64 layout".into());
        }
        let mut sources = Vec::new();
        for (field, offset, bytes) in [
            ("weight", 0, layout.data_bytes),
            ("scales", layout.scales_offset, layout.scales_bytes),
            ("biases", layout.biases_offset, layout.biases_bytes),
        ] {
            let open = |part: &str| {
                let name = format!("model.layers.{layer}.mlp.switch_mlp.{part}_proj.{field}");
                Source::open(model, &index, &name, bytes / PLANES)
            };
            sources.push((offset, [open("gate")?, open("up")?]));
        }
        Ok(Self {
            engine: QuantEngine::new()?,
            sources,
            resident: None,
            uploaded: false,
            replaced: false,
        })
    }

    fn pack(&self, ids: &[usize; TOP]) -> Result<QuantMatrix> {
        let mut bytes = vec![0; BYTES];
        for (offset, pair) in &self.sources {
            let mut cursor = *offset;
            for &id in ids {
                for src in pair {
                    let end = cursor + src.per_id;
                    src.read_into(id, &mut bytes[cursor..end])?;
                    cursor = end;
                }
            }
        }
        QuantMatrix::from_packed_bytes(QuantFormat::Int4Affine, ROWS, WIDTH, &bytes, 1.0)
    }

    pub fn project(&mut self, ids: [usize; TOP], x: &[f32]) -> Result<Activation> {
        let mut key = ids;
        key.sort_unstable();
        self.uploaded = self.resident.as_ref().is_none_or(|(old, _)| *old != key);
        self.replaced = self.uploaded && self.resident.is_some();
        if self.uploaded {
            // Evict the old private Metal allocation before creating another.
            self.resident = None;
            let matrix = self.pack(&key)?;
            let gpu = self.engine.upload(&matrix)?;
            if gpu.gpu_bytes() != BYTES {
                return Err("Unexpected resident matrix size".into());
            }
            self.resident = Some((key, gpu));
        }
        let (_, matrix) = self.resident.as_ref().ok_or("Missing packed gates")?;
        let values = self.engine.matmul(matrix, x, 1)?;
        if !finite(&values, ROWS) {
            return Err("Invalid packed projection".into());
        }
        Ok(Activation { key, values })
    }
}

pub struct Activation {
    key: [usize; TOP],
    values: Vec<f32>,
}

impl Activation {
    pub fn for_id(&self, id: usize) -> Result<Vec<f32>> {
        let i = self
            .key
            .binary_search(&id)
            .map_err(|_| "Expert absent from packed gates")?;
        let start = i * 2 * INNER;
        let (gate, up) = self.values[start..start + 2 * INNER].split_at(INNER);
        super::swiglu(gate, up)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn correct_block_in_any_order() {
        let key = [0, 5, 9, 13, 16, 24, 55, 127];
        let mut values = vec![0.0; ROWS];
        for (i, &id) in key.iter().enumerate() {
            values[i * 2 * INNER..(2 * i + 1) * INNER].fill(1.);
            values[(2 * i + 1) * INNER..(2 * i + 2) * INNER].fill(id as f32);
        }
        let activation = Activation { key, values };
        for id in key.into_iter().rev() {
            let expected = super::super::swiglu(&[1.; INNER], &[id as f32; INNER]).unwrap();
            assert_eq!(activation.for_id(id).unwrap(), expected);
        }
        assert!(activation.for_id(17).is_err());
    }
}
