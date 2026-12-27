//! Optional, local-only Qwen3 MoE layer experiment using Inferrax's public API.
mod packed;
use inferrax::Checkpoint;
use safetensors::Dtype;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

const WIDTH: usize = 2048;
const INNER: usize = 768;
const EXPERTS: usize = 128;
const TOP: usize = 8;
const MIB: usize = 1 << 20;
const MAX_INPUT: usize = 128 * 1024;
type Result<T> = std::result::Result<T, String>;

#[derive(Debug)]
struct Options {
    model: PathBuf,
    layer: usize,
    cache_mib: usize,
    repeat: usize,
    emit: bool,
    packed: bool,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self> {
        let mut args = args.peekable();
        let mut flags = std::collections::BTreeSet::new();
        let mut opt = Options {
            model: PathBuf::new(),
            layer: 0,
            cache_mib: 64,
            repeat: 1,
            emit: false,
            packed: false,
        };
        while let Some(flag) = args.next() {
            if !flags.insert(flag.clone()) {
                return Err("Duplicate option".into());
            }
            let mut value = || {
                args.next()
                    .filter(|v| !v.starts_with("--") && !v.is_empty())
                    .ok_or("Missing option value")
            };
            match flag.as_str() {
                "--model" => opt.model = value()?.into(),
                "--layer" => opt.layer = value()?.parse().map_err(|_| "Invalid layer")?,
                "--cache-mib" => {
                    opt.cache_mib = value()?.parse().map_err(|_| "Invalid cache size")?
                }
                "--repeat" => opt.repeat = value()?.parse().map_err(|_| "Invalid repeat count")?,
                "--immutable" | "--allow-model" | "--allow-cpu" | "--allow-gpu" => (),
                "--emit-output" => opt.emit = true,
                "--pack-gates" => opt.packed = true,
                _ => return Err("Unknown option. See README.md for usage.".into()),
            }
        }
        for required in [
            "--model",
            "--immutable",
            "--allow-model",
            "--allow-cpu",
            "--allow-gpu",
        ] {
            if !flags.contains(required) {
                return Err(format!("Missing required option {required}"));
            }
        }
        if opt.layer >= 48 || !(1..=256).contains(&opt.cache_mib) || !(1..=16).contains(&opt.repeat)
        {
            return Err("Expected layer 0..47, cache 1..256 MiB and repeat count 1..16".into());
        }
        if opt.packed && opt.cache_mib < 21 {
            return Err("Packing requires at least 21 MiB for one complete top-eight set".into());
        }
        Ok(opt)
    }

    fn open(&self) -> Result<Checkpoint> {
        if !self.model.is_dir() || !self.model.join("model.safetensors.index.json").is_file() {
            return Err("Expected an immutable local MLX SafeTensors directory".into());
        }
        // SAFETY: --immutable is the owner's explicit assertion that these trusted
        // files cannot change or be truncated until the process exits.
        let mut c = unsafe { Checkpoint::open(&self.model) }
            .map_err(|_| "Could not map the local checkpoint")?;
        let cfg = c.text();
        let q = &cfg["quantization"];
        if c.is_rax()
            || cfg["model_type"] != "qwen3_moe"
            || cfg["hidden_size"] != WIDTH
            || cfg["num_hidden_layers"] != 48
            || cfg["hidden_act"] != "silu"
            || cfg["num_experts"] != EXPERTS
            || cfg["moe_intermediate_size"] != INNER
            || cfg["num_experts_per_tok"] != TOP
            || cfg["norm_topk_prob"] != true
            || q["bits"] != 4
            || q["group_size"] != 64
            || q.get("mode").is_some_and(|v| v != "affine")
        {
            return Err("Expected Qwen3-30B-A3B affine 4-bit, group size 64".into());
        }
        let base = format!("model.layers.{}.mlp", self.layer);
        for (part, rows, cols) in [
            ("gate", EXPERTS, WIDTH),
            ("switch_mlp.gate_proj", INNER, WIDTH),
            ("switch_mlp.up_proj", INNER, WIDTH),
            ("switch_mlp.down_proj", WIDTH, INNER),
        ] {
            for (field, dtype, divisor) in [
                ("weight", Dtype::U32, 8),
                ("scales", Dtype::BF16, 64),
                ("biases", Dtype::BF16, 64),
            ] {
                let name = format!("{base}.{part}.{field}");
                let mut shape = vec![rows, cols / divisor];
                if part != "gate" {
                    shape.insert(0, EXPERTS);
                }
                if !c
                    .tensors()
                    .any(|(key, ty, dims)| key == name && ty == dtype && dims == shape)
                {
                    return Err(format!("Unsupported tensor {name}"));
                }
            }
        }
        c.set_shared_cache_bytes(0);
        let packed = if self.packed { packed::BYTES } else { 0 };
        c.set_expert_cache_bytes(self.cache_mib * MIB - packed)?;
        Ok(c)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Route {
    ids: [usize; TOP],
    weights: [f32; TOP],
}

fn valid_ids(ids: &[usize; TOP]) -> bool {
    ids.iter()
        .enumerate()
        .all(|(i, &id)| id < EXPERTS && !ids[..i].contains(&id))
}

fn finite(values: &[f32], size: usize) -> bool {
    values.len() == size && values.iter().all(|x| x.is_finite())
}

impl Route {
    fn validate(&self) -> Result<()> {
        // MLX may have rounded each normalized score to BF16.
        if !valid_ids(&self.ids)
            || !self.weights.iter().all(|w| (0.0..=1.0).contains(w))
            || (self.weights.iter().sum::<f32>() - 1.0).abs() > 0.01
        {
            return Err("Invalid expert IDs or routing scores".into());
        }
        Ok(())
    }

    fn from_logits(logits: &[f32]) -> Result<Self> {
        if !finite(logits, EXPERTS) {
            return Err("Expected finite router logits".into());
        }
        let mut order: [usize; EXPERTS] = std::array::from_fn(|i| i);
        // Keep equal logits in increasing ID order, including signed zeros.
        order.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let ids = std::array::from_fn(|i| order[i]);
        let mut weights = ids.map(|id| (logits[id] - logits[ids[0]]).exp());
        let sum: f32 = weights.iter().sum();
        for w in &mut weights {
            *w /= sum;
        }
        let route = Route { ids, weights };
        route.validate()?;
        Ok(route)
    }

    fn overlap(&self, ids: &[usize; TOP]) -> usize {
        ids.iter().filter(|id| self.ids.contains(id)).count()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    ids: [usize; TOP],
    output: Vec<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    hidden: Vec<f32>,
    route: Option<Route>,
    reference: Option<Reference>,
}

impl Request {
    fn parse(line: &[u8]) -> Result<Self> {
        let req: Self = serde_json::from_slice(line).map_err(|_| "Invalid JSON input row")?;
        if !finite(&req.hidden, WIDTH) {
            return Err("Expected 2048 finite hidden values".into());
        }
        if let Some(route) = &req.route {
            route.validate()?;
        }
        if let Some(r) = &req.reference {
            if !valid_ids(&r.ids) || !finite(&r.output, WIDTH) || r.output.iter().all(|&x| x == 0.)
            {
                return Err("Invalid reference IDs or output".into());
            }
        }
        Ok(req)
    }
}

fn swiglu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>> {
    if !finite(gate, INNER) || !finite(up, INNER) {
        return Err("Invalid gate or up projection".into());
    }
    let hidden: Vec<_> = gate
        .iter()
        .zip(up)
        .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    if !finite(&hidden, INNER) {
        return Err("Invalid activation".into());
    }
    Ok(hidden)
}

fn evaluate(
    c: &Checkpoint,
    layer: usize,
    req: &Request,
    packed: Option<&mut packed::Gates>,
) -> Result<(Route, Vec<f32>)> {
    let base = format!("model.layers.{layer}.mlp");
    let router = Route::from_logits(&c.linear(&format!("{base}.gate"), &req.hidden)?)?;
    let route = req.route.as_ref().unwrap_or(&router);
    let batched = packed
        .map(|gates| gates.project(route.ids, &req.hidden))
        .transpose()?;
    let mut output = vec![0.0; WIDTH];
    for (&id, &score) in route.ids.iter().zip(&route.weights) {
        let project = |part: &str, input: &[f32]| {
            c.expert(&format!("{base}.switch_mlp.{part}_proj"), id, input)
        };
        let hidden = if let Some(y) = &batched {
            y.for_id(id)?
        } else {
            let gate = project("gate", &req.hidden)?;
            let up = project("up", &req.hidden)?;
            swiglu(&gate, &up)?
        };
        let down = project("down", &hidden)?;
        if !finite(&down, WIDTH) {
            return Err("Invalid down projection".into());
        }
        for (sum, v) in output.iter_mut().zip(down) {
            *sum += score * v;
        }
    }
    if !finite(&output, WIDTH) {
        return Err("Invalid mixture".into());
    }
    Ok((router, output))
}

fn compare(actual: &[f32], router: &Route, reference: &Reference) -> Value {
    let mut dot = 0.0;
    let mut norm = 0.0;
    let mut base = 0.0;
    let mut error = 0.0;
    let mut max_error = 0.0_f64;
    let mut exact = 0;
    for (&a, &b) in actual.iter().zip(&reference.output) {
        let (a, b) = (a as f64, b as f64);
        dot += a * b;
        norm += a * a;
        base += b * b;
        error += (a - b) * (a - b);
        max_error = max_error.max((a - b).abs());
        if a == b {
            exact += 1;
        }
    }
    json!({
        "top8_agree":router.overlap(&reference.ids),
        "relative_l2":(error/base).sqrt(),
        "cosine":(norm > 0.0).then(|| (dot/(base*norm).sqrt()).clamp(-1.0,1.0)),
        "max_abs":max_error, "equal_floats":exact
    })
}

fn next_row(reader: &mut impl BufRead) -> Result<Option<Request>> {
    let mut line = Vec::new();
    let n = reader
        .take((MAX_INPUT + 1) as u64)
        .read_until(b'\n', &mut line)
        .map_err(|_| "Could not read input")?;
    if n == 0 {
        return Ok(None);
    }
    if n > MAX_INPUT {
        return Err("Input line exceeds 128 KiB".into());
    }
    Request::parse(&line).map(Some)
}

fn run() -> Result<()> {
    let opt = Options::parse(std::env::args().skip(1))?;
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut req = next_row(&mut stdin)?.ok_or("Expected at least one input row")?;
    let c = opt.open()?;
    let mut packed = opt
        .packed
        .then(|| packed::Gates::open(&opt.model, opt.layer))
        .transpose()?;
    for row in 0_u64.. {
        let mut first = None;
        for pass in 0..opt.repeat {
            let stats = || c.expert_stats().ok_or("Expert cache disabled");
            let before = stats()?;
            let waits = c.metal_waits();
            let start = Instant::now();
            let (router, output) = evaluate(&c, opt.layer, &req, packed.as_mut())?;
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            let waits = c.metal_waits() - waits;
            let after = stats()?;
            let packed_bytes = if opt.packed { packed::BYTES } else { 0 };
            let resident = after.resident_bytes + packed_bytes;
            let uploaded = packed.as_ref().is_some_and(|p| p.uploaded);
            let replaced = packed.as_ref().is_some_and(|p| p.replaced);
            let memory = c.memory_stats();
            if resident > opt.cache_mib * MIB || waits == 0 {
                return Err("Unexpected cache size or missing Metal dispatch".into());
            }
            if let Some((previous, values)) = &first {
                if previous != &router || values != &output {
                    return Err("Warm repeat changed the router or output".into());
                }
            }
            let mut report = json!({
                "row":row,"pass":pass,"layer":opt.layer, "elapsed_ms":elapsed, "metal_waits":waits,
                "packed":opt.packed,"packed_upload":uploaded,
                "sync_points":waits + u64::from(opt.packed) + u64::from(uploaded),
                "process_peak_bytes":memory.phys_footprint_peak_bytes,
                "metal_allocated_bytes":memory.metal_allocated_bytes,
                "mode":if req.route.is_some() {"fixed"} else {"routed"},
                "router":router, "used":req.route.as_ref().unwrap_or(&router),
                "cache":{
                    "budget_mib":opt.cache_mib, "resident_bytes":resident, "packed_bytes":packed_bytes,
                    "hits":after.hits-before.hits + usize::from(opt.packed && !uploaded)*packed::PLANES,
                    "misses":after.misses-before.misses + usize::from(uploaded)*packed::PLANES,
                    "bytes_read":after.bytes_read-before.bytes_read + usize::from(uploaded)*packed::BYTES,
                    "evictions":after.evictions-before.evictions + usize::from(replaced)*packed::PLANES
                }
            });
            if let Some(reference) = &req.reference {
                report["comparison"] = compare(&output, &router, reference);
            }
            if opt.emit {
                report["output"] = json!(output);
            }
            writeln!(stdout, "{report}")
                .and_then(|_| stdout.flush())
                .map_err(|_| "Could not write result")?;
            if first.is_none() {
                first = Some((router, output));
            }
        }
        match next_row(&mut stdin)? {
            Some(next) => req = next,
            None => break,
        }
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests;
