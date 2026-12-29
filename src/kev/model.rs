//! Decoder backbones on Candle over packed passes (kernels.rs), chosen by config.json `model_type`:
//! - `qwen3_5` / `qwen3_5_text`: the Qwen3.5 hybrid (Gated DeltaNet + gated full attention), transformers 5.17
//!   `modeling_qwen3_5.py`;
//! - `qwen3`: dense Qwen3 (`modeling_qwen3.py`);
//! - `gemma3` / `gemma3_text`: Gemma 3 (sandwich norms with 1 + w, sliding and global layers, scaled embeddings);
//! - `gemma4` / `gemma4_text` / `gemma4_unified(_text)`: Gemma 4 dense text (`modeling_gemma4.py`: plain-w norms, value
//!   norm, attention scale 1, k = v on global layers with their own head size, proportional RoPE, layer scalars).
//!
//! An optional LoRA is merged on load, or kept unmerged next to a shared base (`Model::with_adapter`: several adapters
//! over one copy of the base weights, each its own `Model` value whose tensors point at the same device buffers).
//! An unmerged LoRA adds `scale * B @ A @ x` in the model dtype after the base projection. Precision follows the bf16 reference paths: weights `round(W + scale * B @ A)`
//! (delta in f32), the residual stream and projections in the model dtype, norms, attention and the DeltaNet
//! recurrence in f32 math, rounded where the reference rounds.

use super::kernels::{self, Act, AttnSpec, CacheShape, GdnSpec, NormMode, Pack, DK, DV};
use candle_core::quantized::gguf_file;
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Result, Tensor};
use serde_json::Value;
use std::path::Path;

#[derive(Clone)]
struct Gdn {
    spec: GdnSpec,
    lg: usize,
    proj: Proj,      // in_proj_qkv | in_proj_z | in_proj_b | in_proj_a
    conv_w: Tensor,  // taps [K, C] f32
    a_neg: Tensor,   // -exp(A_log) [HV] f32
    dt_bias: Tensor, // [HV] f32
    norm_w: Tensor,  // [DV] f32
    out: Proj,
}

#[derive(Clone)]
struct Attn {
    spec: AttnSpec,
    qkv: Proj, // q (with its gate) | k | v
    o: Proj,
}

#[derive(Clone)]
enum Mixer {
    Gdn(Gdn),
    Attn(Attn),
}

#[derive(Clone)]
struct Layer {
    in_norm: Tensor,
    post_mix: Option<Tensor>, // Gemma: norm of the mixer output before the residual add
    pre_mlp: Tensor,
    post_mlp: Option<Tensor>, // Gemma: norm of the MLP output before the residual add
    scalar: f64,              // Gemma 4 layer_scalar (1 elsewhere)
    mixer: Mixer,
    gate_up: Proj,
    down: Proj,
    lora: [Option<Lora>; 4], // unmerged adapter of: the mixer's input projection, its output, gate_up, down
}

impl Layer {
    /// The adapter modules each projection is made of, in `lora`'s order: mixer input, mixer output, gate_up, down.
    /// Layer `i`'s names as the base checkpoint spells them below `layers.`.
    fn lora_groups(&self, i: usize) -> [Vec<String>; 4] {
        let p = format!("layers.{i}");
        let mods = |names: &[&str], under: &str| -> Vec<String> { names.iter().map(|n| format!("{p}.{under}.{n}")).collect() };
        let (input, output) = match &self.mixer {
            Mixer::Gdn(_) => (
                mods(&["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"], "linear_attn"),
                mods(&["out_proj"], "linear_attn"),
            ),
            Mixer::Attn(_) => (mods(&["q_proj", "k_proj", "v_proj"], "self_attn"), mods(&["o_proj"], "self_attn")),
        };
        [input, output, mods(&["gate_proj", "up_proj"], "mlp"), mods(&["down_proj"], "mlp")]
    }
    /// The projections in `lora_groups` order.
    fn projs_mut(&mut self) -> [&mut Proj; 4] {
        let (input, output) = match &mut self.mixer {
            Mixer::Gdn(g) => (&mut g.proj, &mut g.out),
            Mixer::Attn(a) => (&mut a.qkv, &mut a.o),
        };
        [input, output, &mut self.gate_up, &mut self.down]
    }
}

/// An unmerged LoRA of one (possibly concatenated) projection: A [rank * modules, in], B [out, rank * modules]
/// block-diagonal with the scale folded in, both in the model dtype.
#[derive(Clone)]
struct Lora {
    a: Tensor,
    b: Tensor,
    /// KEV_W8=int8: A as W8, so the down-projection reads the same fused int8 rows as the base GEMM
    /// (u = (xq Aq^T) sx sA) and the input norms stay fused.
    aq: Option<Proj>,
}

impl Lora {
    /// y + B (A x): the [M, rank] down-projection (from the int8 rows when the base GEMM got them), then the
    /// up-projection added into y in place (kernels::add_matmul_t).
    fn add_to(&self, y: Tensor, x: &In) -> Result<Tensor> {
        let u = match (x, &self.aq) {
            (In::T(t), _) => t.matmul(&self.a.t()?)?,
            (In::Q(xq, sx), Some(Proj::W8 { q, s, out, inn, mode })) => {
                kernels::gemm_w8(xq, sx, q, s, xq.dim(0)?, *out, *inn, *mode)?
            }
            (In::Q(..), _) => candle_core::bail!("int8 rows given to a LoRA without an int8 down-projection"),
        };
        kernels::add_matmul_t(y, &u, &self.b)
    }
}

#[derive(Clone)]
pub struct Model {
    pub model_type: String,
    pub hidden: usize,
    pub dt: DType,
    pub dev: Device,
    pub embed: Proj,             // [vocab, hidden]: model dtype, or Q8_0 (GGUF)
    pub lm_head: Option<Tensor>, // untied output rows [vocab, hidden] (None: tied to embed)
    pub final_softcap: f64,      // Gemma 4: 30 (0 = none)
    embed_scale: Option<f64>,
    eps: f64,
    norm_mode: NormMode,
    act: Act,
    round_act: bool,
    layers: Vec<Layer>,
    norm: Tensor,
    pub cache: CacheShape,
    /// An unmerged adapter is attached: its projections take bf16 input (no fused int8 rows), so the LoRA sees it.
    unmerged: bool,
}

/// A projection weight [out, in]: dense in the model dtype, or GGUF Q8_0 kept quantized on the device (int8 values
/// and f32 block scales). With f32 activations a Q8_0 weight is applied as ggml-cuda applies it (activations
/// quantized to q8_1, int8 tensor-core dot products); in bf16 it is dequantized for each use.
#[derive(Clone)]
pub enum Proj {
    Dense(Tensor),
    Q8 {
        qs: Tensor,
        d: Tensor,
        out: usize,
        inn: usize,
    },
    /// KEV_W8: 8-bit weights [out, in] with one f32 scale per output channel; activations are quantized per token
    /// on each use (kernels::quant_rows, kernels::gemm_w8). mode 0 = e4m3, 1 = int8, 2 = e4m3 with one scale per tensor.
    W8 {
        q: Tensor,
        s: Tensor,
        out: usize,
        inn: usize,
        mode: i32,
    },
}

/// int8 weights q [out, in] (the bytes of two's-complement values, as `quant_rows` writes them) times their per-row
/// scales s [out], as f32.
fn dequant_int8(q: &Tensor, s: &Tensor) -> Result<Tensor> {
    let q = q.to_dtype(DType::F32)?;
    let wrapped = q.ge(127.5)?.to_dtype(DType::F32)?; // bytes 128..=255 are -128..=-1
    (q - (wrapped * 256.0)?)?.broadcast_mul(&s.unsqueeze(1)?)
}

/// A projection's input: bf16, or int8 rows with one scale each, written so by the kernel that produced them
/// (kernels::add_norm_q8, act_mul_q8, gated_norm_q8) for a KEV_W8=int8 projection.
pub enum In {
    T(Tensor),
    Q(Tensor, Tensor),
}

impl Proj {
    /// Whether this projection takes int8 rows directly (In::Q).
    fn takes_q8(&self) -> bool {
        matches!(self, Proj::W8 { mode: 1, .. })
    }
    fn forward_in(&self, x: &In) -> Result<Tensor> {
        match x {
            In::T(t) => self.forward(t),
            In::Q(xq, sx) => {
                let Proj::W8 {
                    q,
                    s,
                    out,
                    inn,
                    mode,
                } = self
                else {
                    candle_core::bail!("int8 rows given to a projection that is not KEV_W8=int8")
                };
                kernels::gemm_w8(xq, sx, q, s, xq.dim(0)?, *out, *inn, *mode)
            }
        }
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Proj::Dense(w) => x.matmul(&w.t()?),
            Proj::Q8 { qs, d, out, inn } if x.dtype() == DType::F32 => {
                let (m, k) = (x.elem_count() / inn, *inn);
                let y = kernels::gemm_q8(&x.reshape((m, k))?, qs, d, *out)?;
                let mut dims = x.dims().to_vec();
                *dims.last_mut().unwrap() = *out;
                y.reshape(dims)
            }
            Proj::Q8 { qs, d, out, inn } => {
                x.matmul(&kernels::dequant_q8(qs, d, *out, *inn, x.dtype())?.t()?)
            }
            Proj::W8 {
                q,
                s,
                out,
                inn,
                mode,
            } => {
                let m = x.elem_count() / inn;
                let mut dims = x.dims().to_vec();
                *dims.last_mut().unwrap() = *out;
                if m == 0 {
                    return Tensor::zeros(dims, x.dtype(), x.device());
                }
                let (xq, sx) = kernels::quant_rows(&x.reshape((m, *inn))?, *mode)?;
                kernels::gemm_w8(&xq, &sx, q, s, m, *out, *inn, *mode)?.reshape(dims)
            }
        }
    }
    /// Re-encode a dense bf16 projection as W8 in place. Shapes cuBLASLt's 8-bit kernels cannot take (dims not
    /// multiples of 16) stay dense. Returns whether it converted.
    fn quantize_w8(&mut self, mode: i32) -> Result<bool> {
        let Proj::Dense(w) = self else {
            return Ok(false);
        };
        let (out, inn) = w.dims2()?;
        if w.dtype() != DType::BF16 || out % 16 != 0 || inn % 16 != 0 {
            return Ok(false);
        }
        let (q, s) = kernels::quant_rows(w, mode)?;
        *self = Proj::W8 {
            q,
            s,
            out,
            inn,
            mode,
        };
        Ok(true)
    }
    /// The weight as f32 [out, in], and its per-row int8 scales when it is KEV_W8=int8 (what `gemm_w8` multiplies back).
    pub fn dequantized(&self) -> Result<(Tensor, Option<Tensor>)> {
        match self {
            Proj::Dense(w) => Ok((w.to_dtype(DType::F32)?, None)),
            Proj::W8 { q, s, mode: 1, .. } => Ok((dequant_int8(q, s)?, Some(s.clone()))),
            _ => candle_core::bail!("only dense and KEV_W8=int8 weights dequantize here"),
        }
    }
    /// This weight plus `delta` [out, in] f32, in place: a dense weight is rounded back to its dtype, a KEV_W8=int8 one
    /// is dequantized, summed in f32, rounded to bf16 as a fresh merge rounds, and quantized again (the kernel that
    /// quantizes a freshly merged weight). The old tensors are freed once no other model holds them.
    fn add_delta(&mut self, delta: &Tensor) -> Result<()> {
        match self {
            Proj::Dense(w) => *w = (w.to_dtype(DType::F32)? + delta)?.to_dtype(w.dtype())?,
            Proj::W8 { q, s, mode: 1, .. } => {
                let w = ((dequant_int8(q, s)? + delta)?).to_dtype(DType::BF16)?;
                (*q, *s) = kernels::quant_rows(&w, 1)?;
            }
            Proj::W8 { mode, .. } => candle_core::bail!("remerge supports bf16 and KEV_W8=int8 weights, not mode {mode}"),
            Proj::Q8 { .. } => candle_core::bail!("remerge does not support GGUF Q8_0 weights"),
        }
        Ok(())
    }
    /// Rows `ids` of the weight in `dt` (an embedding lookup, label rows).
    pub fn rows_at(&self, ids: &[u32], dt: DType) -> Result<Tensor> {
        match self {
            Proj::Dense(w) => w
                .index_select(&Tensor::new(ids, w.device())?, 0)?
                .to_dtype(dt),
            Proj::Q8 { qs, d, inn, .. } => kernels::gather_q8(qs, d, ids, *inn, dt),
            Proj::W8 { .. } => {
                candle_core::bail!("rows of a W8 projection: embeddings and heads stay dense")
            }
        }
    }
    pub fn rows(&self) -> usize {
        match self {
            Proj::Dense(w) => w.dim(0).unwrap_or(0),
            Proj::Q8 { out, .. } => *out,
            Proj::W8 { out, .. } => *out,
        }
    }
    fn cat(ps: Vec<Proj>) -> Result<Proj> {
        if ps.iter().all(|p| matches!(p, Proj::Dense(_))) {
            let ws: Vec<Tensor> = ps
                .into_iter()
                .map(|p| {
                    if let Proj::Dense(w) = p {
                        w
                    } else {
                        unreachable!()
                    }
                })
                .collect();
            return Ok(Proj::Dense(Tensor::cat(&ws, 0)?));
        }
        let (mut qss, mut ds) = (Vec::new(), Vec::new());
        let (mut out, mut inn) = (0, 0);
        for p in ps {
            let Proj::Q8 {
                qs,
                d,
                out: o,
                inn: i,
            } = p
            else {
                candle_core::bail!("cannot concatenate dense and Q8_0 projections")
            };
            if inn != 0 && i != inn {
                candle_core::bail!("concatenated projections disagree on the input width");
            }
            (out, inn) = (out + o, i);
            qss.push(qs);
            ds.push(d);
        }
        Ok(Proj::Q8 {
            qs: Tensor::cat(&qss, 0)?,
            d: Tensor::cat(&ds, 0)?,
            out,
            inn,
        })
    }
}

/// Where the tensors come from: safetensors shards, or one GGUF file (tensors renamed from the Hugging Face names).
enum Source {
    St(MmapedSafetensors),
    Gguf {
        content: gguf_file::Content,
        file: std::sync::Mutex<std::fs::File>,
    },
}

/// The GGUF name of a Gemma 4 text tensor (llama.cpp convert_hf_to_gguf, 911f6cdc; no norm shift for Gemma 4).
fn gguf_name(hf: &str) -> Option<String> {
    match hf {
        "embed_tokens.weight" => return Some("token_embd.weight".into()),
        "norm.weight" => return Some("output_norm.weight".into()),
        _ => {}
    }
    let rest = hf.strip_prefix("layers.")?;
    let (n, name) = rest.split_once('.')?;
    let g = match name {
        "input_layernorm.weight" => "attn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "post_attention_layernorm.weight" => "post_attention_norm.weight",
        "pre_feedforward_layernorm.weight" => "ffn_norm.weight",
        "post_feedforward_layernorm.weight" => "post_ffw_norm.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        "layer_scalar" => "layer_output_scale.weight",
        _ => return None,
    };
    Some(format!("blk.{n}.{g}"))
}

/// Tensors from a checkpoint, with an optional LoRA folded in, found under whichever name prefix the checkpoint uses.
pub struct Loader {
    base: Source,
    lora: Option<(MmapedSafetensors, f64)>,
    /// An adapter already merged into the base this unmerged one is attached to: subtracted (`Model::with_adapter`).
    minus: Option<(MmapedSafetensors, f64)>,
    prefix: String,
    pub dev: Device,
    pub dt: DType,
    merged: std::cell::Cell<usize>,
}

fn shards(dir: &Path) -> Result<Vec<std::path::PathBuf>> {
    let mut s: Vec<_> = std::fs::read_dir(dir)
        .map_err(candle_core::Error::wrap)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    s.sort();
    if s.is_empty() {
        candle_core::bail!("no *.safetensors in {}", dir.display());
    }
    Ok(s)
}

pub fn read_json(p: &Path) -> Result<Value> {
    let s = std::fs::read_to_string(p)
        .map_err(|e| candle_core::Error::Msg(format!("{}: {e}", p.display())))?;
    serde_json::from_str(&s).map_err(candle_core::Error::wrap)
}

impl Loader {
    /// `base_dir`: config.json + shards (or one *.gguf in it or under gguf/). `lora_dir`: adapter_model.safetensors +
    /// adapter_config.json.
    pub fn new(base_dir: &Path, lora_dir: Option<&Path>, dt: DType, dev: &Device) -> Result<Self> {
        let (base, prefix) = match shards(base_dir) {
            Ok(sh) => {
                let base = unsafe { MmapedSafetensors::multi(&sh)? };
                let names: Vec<String> = base.tensors().into_iter().map(|(n, _)| n).collect();
                let prefix = [
                    "model.language_model.",
                    "model.",
                    "language_model.model.",
                    "",
                ]
                .into_iter()
                .find(|p| {
                    names
                        .iter()
                        .any(|n| *n == format!("{p}embed_tokens.weight"))
                })
                .ok_or_else(|| {
                    candle_core::Error::Msg("checkpoint has no embed_tokens.weight".into())
                })?
                .to_string();
                (Source::St(base), prefix)
            }
            Err(_) => {
                let path = gguf_path(base_dir)?;
                let mut f = std::fs::File::open(&path).map_err(candle_core::Error::wrap)?;
                let content = gguf_file::Content::read(&mut f)?;
                eprintln!(
                    "kev: reading {} ({} tensors)",
                    path.display(),
                    content.tensor_infos.len()
                );
                (
                    Source::Gguf {
                        content,
                        file: std::sync::Mutex::new(f),
                    },
                    String::new(),
                )
            }
        };
        let lora = lora_dir.map(open_adapter).transpose()?;
        Ok(Self {
            base,
            lora,
            minus: None,
            prefix,
            dev: dev.clone(),
            dt,
            merged: std::cell::Cell::new(0),
        })
    }

    pub fn has(&self, name: &str) -> bool {
        match &self.base {
            Source::St(b) => b.get(&format!("{}{name}", self.prefix)).is_ok(),
            Source::Gguf { content, .. } => {
                gguf_name(name).is_some_and(|g| content.tensor_infos.contains_key(&g))
            }
        }
    }
    /// A tensor as stored (GGUF tensors dequantized to f32).
    pub fn raw(&self, name: &str) -> Result<Tensor> {
        match &self.base {
            Source::St(b) => b.load(&format!("{}{name}", self.prefix), &self.dev),
            Source::Gguf { content, file } => {
                let g = gguf_name(name)
                    .ok_or_else(|| candle_core::Error::Msg(format!("no GGUF name for {name}")))?;
                let q = content.tensor(&mut *file.lock().unwrap(), &g, &Device::Cpu)?;
                q.dequantize(&Device::Cpu)?.to_device(&self.dev)
            }
        }
    }
    pub fn is_gguf(&self) -> bool {
        matches!(self.base, Source::Gguf { .. })
    }
    /// A GGUF Q8_0 tensor split into int8 values and f32 block scales on the device, or None if it is not Q8_0.
    fn q8(&self, name: &str) -> Result<Option<Proj>> {
        let Source::Gguf { content, file } = &self.base else {
            return Ok(None);
        };
        let Some(g) = gguf_name(name) else {
            return Ok(None);
        };
        let Some(info) = content.tensor_infos.get(&g) else {
            return Ok(None);
        };
        if info.ggml_dtype != candle_core::quantized::GgmlDType::Q8_0 {
            return Ok(None);
        }
        let (rows, cols) = info.shape.dims2()?;
        let bytes = rows * cols / 32 * 34;
        let mut buf = vec![0u8; bytes];
        {
            use std::io::{Read, Seek};
            let mut f = file.lock().unwrap();
            f.seek(std::io::SeekFrom::Start(
                content.tensor_data_offset + info.offset,
            ))
            .map_err(candle_core::Error::wrap)?;
            f.read_exact(&mut buf).map_err(candle_core::Error::wrap)?;
        }
        let (qs, d) = kernels::split_q8(&buf, rows, cols)?;
        drop(buf);
        Ok(Some(Proj::Q8 {
            qs: Tensor::from_vec(qs, rows * cols, &self.dev)?,
            d: Tensor::from_vec(d, rows * cols / 32, &self.dev)?,
            out: rows,
            inn: cols,
        }))
    }
    /// A small parameter as the reference holds it (cast to the model dtype), widened to f32 for the math.
    pub fn param(&self, name: &str) -> Result<Tensor> {
        self.raw(name)?.to_dtype(self.dt)?.to_dtype(DType::F32)
    }
    fn lora_pair(&self, module: &str) -> Option<(String, String)> {
        pair_in(&self.lora.as_ref()?.0, module)
    }
    /// The unmerged LoRA of a projection made of `modules` concatenated in this order (as `linear` concatenates them),
    /// minus the merged adapter's (`minus`), or None when neither touches them.
    fn adapter(&self, modules: &[String]) -> Result<Option<Lora>> {
        Ok(match self.factors(modules)? {
            Some((a, b)) => Some(Lora {
                a: a.to_dtype(self.dt)?,
                b: b.to_dtype(self.dt)?,
                aq: None,
            }),
            None => None,
        })
    }
    /// `adapter`'s factors in f32: A [rank * modules, in] and the scaled, block-diagonal B [out, rank * modules], so
    /// B @ A is this adapter's delta of the concatenated projection minus the `minus` adapter's. A module the base
    /// lacks (a Gemma 4 global layer's v_proj) is skipped, as `linear` never built it.
    fn factors(&self, modules: &[String]) -> Result<Option<(Tensor, Tensor)>> {
        let Source::St(base) = &self.base else {
            candle_core::bail!("an unmerged adapter needs a safetensors base");
        };
        let mut parts = Vec::new(); // (out rows, [(A, scale * B)] of this module: its own, then minus the merged one's)
        for m in modules {
            let Ok(w) = base.get(&format!("{}{m}.weight", self.prefix)) else {
                continue;
            };
            let mut pairs = Vec::new();
            for (src, sign) in [(&self.lora, 1.0), (&self.minus, -1.0)] {
                let Some((l, scale)) = src else { continue };
                if let Some((a, b)) = pair_in(l, m) {
                    self.merged.set(self.merged.get() + 1);
                    let a = l.load(&a, &self.dev)?.to_dtype(DType::F32)?;
                    let b = (l.load(&b, &self.dev)?.to_dtype(DType::F32)? * (sign * *scale))?;
                    pairs.push((a, b));
                }
            }
            parts.push((w.shape()[0], pairs));
        }
        let rank: usize = parts.iter().flat_map(|(_, p)| p).map(|(a, _)| a.dim(0).unwrap_or(0)).sum();
        if rank == 0 {
            return Ok(None);
        }
        let a = Tensor::cat(&parts.iter().flat_map(|(_, p)| p).map(|(a, _)| a.clone()).collect::<Vec<_>>(), 0)?;
        // B block-diagonal: module i's rows hold its B pieces in their own rank columns, zeros elsewhere
        let (mut rows, mut col) = (Vec::new(), 0);
        for (out, pairs) in &parts {
            let z = |n: usize| Tensor::zeros((*out, n), DType::F32, &self.dev);
            let mut row = vec![z(col)?];
            for (_, b) in pairs {
                row.push(b.clone());
                col += b.dim(1)?;
            }
            row.push(z(rank - col)?);
            rows.push(Tensor::cat(&row, 1)?);
        }
        Ok(Some((a, Tensor::cat(&rows, 0)?)))
    }
}

/// An adapter dir's LoRA tensors and scale (alpha / r).
fn open_adapter(d: &Path) -> Result<(MmapedSafetensors, f64)> {
    let acfg = read_json(&d.join("adapter_config.json"))?;
    let scale = acfg["lora_alpha"].as_f64().unwrap_or(0.0) / acfg["r"].as_f64().unwrap_or(1.0);
    Ok((unsafe { MmapedSafetensors::new(d.join("adapter_model.safetensors"))? }, scale))
}

/// The (A, B) tensor names of `module` in an adapter, under whichever PEFT prefix it uses.
fn pair_in(l: &MmapedSafetensors, module: &str) -> Option<(String, String)> {
    [
        "base_model.model.",
        "base_model.model.model.",
        "base_model.model.model.language_model.",
        "base_model.model.language_model.",
    ]
    .iter()
    .map(|p| format!("{p}{module}.lora_A.weight"))
    .find(|a| l.get(a).is_ok())
    .map(|a| {
        let b = a.replace(".lora_A.", ".lora_B.");
        (a, b)
    })
}

impl Loader {
    /// A projection weight with the LoRA folded in: W + scale * B @ A in f32, one rounding to the model dtype. A
    /// GGUF Q8_0 weight without a LoRA stays quantized.
    pub fn weight(&self, module: &str) -> Result<Proj> {
        let name = format!("{module}.weight");
        if self.lora_pair(module).is_none() {
            if let Some(p) = self.q8(&name)? {
                return Ok(p);
            }
        }
        let w = self.raw(&name)?;
        let w = match (self.lora_pair(module), &self.lora) {
            (Some((a, b)), Some((l, scale))) => {
                let a = l.load(&a, &self.dev)?.to_dtype(DType::F32)?;
                let b = l.load(&b, &self.dev)?.to_dtype(DType::F32)?;
                self.merged.set(self.merged.get() + 1);
                (w.to_dtype(DType::F32)? + (b.matmul(&a)? * *scale)?)?
            }
            _ => w,
        };
        Ok(Proj::Dense(w.to_dtype(self.dt)?))
    }
    pub fn linear(&self, modules: &[String]) -> Result<Proj> {
        Proj::cat(
            modules
                .iter()
                .map(|m| self.weight(m))
                .collect::<Result<Vec<_>>>()?,
        )
    }
    /// Fails when an adapter tensor went unused (a naming mismatch would otherwise serve the base silently).
    pub fn finish(&self) -> Result<usize> {
        if self.lora.is_some() || self.minus.is_some() {
            let n: usize = [&self.lora, &self.minus].iter().filter_map(|x| x.as_ref()).map(|(l, _)| l.tensors().len()).sum();
            if self.merged.get() * 2 != n {
                candle_core::bail!(
                    "merged {} LoRA pairs but the adapter holds {n} tensors",
                    self.merged.get()
                );
            }
        }
        Ok(self.merged.get())
    }
    /// The untied output projection, if the checkpoint has one.
    fn lm_head(&self) -> Result<Option<Tensor>> {
        let Source::St(b) = &self.base else {
            return Ok(None);
        };
        for n in [
            "lm_head.weight",
            "model.lm_head.weight",
            "language_model.lm_head.weight",
        ] {
            if b.get(n).is_ok() {
                return Ok(Some(b.load(n, &self.dev)?.to_dtype(self.dt)?));
            }
        }
        Ok(None)
    }
}

/// The GGUF file of a checkpoint dir: a *.gguf in it or under gguf/ (the Q8_0 one when there are several).
fn gguf_path(dir: &Path) -> Result<std::path::PathBuf> {
    let mut all = Vec::new();
    for d in [dir.to_path_buf(), dir.join("gguf")] {
        if let Ok(rd) = std::fs::read_dir(&d) {
            all.extend(rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| {
                let n = p.file_name().unwrap_or_default().to_string_lossy();
                n.ends_with(".gguf") && !n.starts_with("mmproj")
            }));
        }
    }
    all.sort();
    all.iter()
        .find(|p| p.to_string_lossy().contains("Q8_0"))
        .or(all.first())
        .cloned()
        .ok_or_else(|| {
            candle_core::Error::Msg(format!("no *.safetensors or *.gguf in {}", dir.display()))
        })
}

fn u(v: &Value, k: &str) -> Result<usize> {
    v[k].as_u64()
        .map(|x| x as usize)
        .ok_or_else(|| candle_core::Error::Msg(format!("config lacks {k}")))
}

/// torch: 1.0 / (base ** (arange(0, dim, 2).float() / dim)) for the first `n` pairs, then zeros up to `half` pairs,
/// divided by a linear-scaling factor.
fn inv_freq(
    theta: f64,
    dim: usize,
    n: usize,
    half: usize,
    factor: f64,
    dev: &Device,
) -> Result<Tensor> {
    let v: Vec<f32> = (0..half)
        .map(|i| {
            if i < n {
                1.0f32 / (theta as f32).powf((2 * i) as f32 / dim as f32) / factor as f32
            } else {
                0.0
            }
        })
        .collect();
    Tensor::new(v, dev)
}

/// ggml-cuda rope.cu: theta_scale = powf(base, -2 / n_dims) on the host, then powf(theta_scale, i) per pair; pairs
/// past `n` get frequency 0 (llama.cpp divides them by a freq factor of 1e30).
fn ggml_freq(theta: f64, dim: usize, n: usize, half: usize, dev: &Device) -> Result<Tensor> {
    let ts = (theta as f32).powf(-2.0f32 / dim as f32);
    let v: Vec<f32> = (0..half)
        .map(|i| if i < n { ts.powf(i as f32) } else { 0.0 })
        .collect();
    Tensor::new(v, dev)
}

/// RoPE of one layer type from `rope_parameters[type]` (transformers 5) or the older flat keys:
/// -> (inv_freq, as AttnSpec takes it).
fn rope(cfg: &Value, layer_type: &str, hd: usize, dev: &Device) -> Result<Tensor> {
    rope_as(cfg, layer_type, hd, dev, false)
}

/// `ggml`: frequencies as ggml-cuda computes them, powf(powf(base, -2 / n_dims), i) in f32.
fn rope_as(cfg: &Value, layer_type: &str, hd: usize, dev: &Device, ggml: bool) -> Result<Tensor> {
    let per = &cfg["rope_parameters"];
    let p = if per[layer_type].is_object() {
        &per[layer_type]
    } else {
        per
    };
    let local = layer_type == "sliding_attention";
    let theta = p["rope_theta"]
        .as_f64()
        .or(if local {
            cfg["rope_local_base_freq"].as_f64()
        } else {
            None
        })
        .or(cfg["rope_theta"].as_f64())
        .unwrap_or(10000.0);
    let partial = p["partial_rotary_factor"]
        .as_f64()
        .or(cfg["partial_rotary_factor"].as_f64())
        .unwrap_or(1.0);
    let scaling = if p.is_object() && p.get("rope_type").is_some() {
        p
    } else {
        &cfg["rope_scaling"]
    };
    let kind = scaling["rope_type"]
        .as_str()
        .or(scaling["type"].as_str())
        .unwrap_or("default");
    let factor = if kind == "linear" && !local {
        scaling["factor"].as_f64().unwrap_or(1.0)
    } else {
        1.0
    };
    match kind {
        // Gemma 4 global layers: rotate-half over the full head, the first partial/2 pairs rotating with an exponent
        // over the full head dim, the rest identity
        "proportional" => {
            let n = (partial * hd as f64 / 2.0) as usize;
            if ggml {
                ggml_freq(theta, hd, n, hd / 2, dev)
            } else {
                inv_freq(theta, hd, n, hd / 2, 1.0, dev)
            }
        }
        "default" | "linear" if ggml && factor == 1.0 => {
            let rot = (hd as f64 * partial) as usize;
            ggml_freq(theta, rot, rot / 2, rot / 2, dev)
        }
        "default" | "linear" => {
            let rot = (hd as f64 * partial) as usize;
            inv_freq(theta, rot, rot / 2, rot / 2, factor, dev)
        }
        other => candle_core::bail!("rope_type {other:?} not supported"),
    }
}

impl Model {
    /// Load a backbone from its checkpoint dir (config.json + shards), with an optional LoRA merged in.
    pub fn load(base_dir: &Path, lora_dir: Option<&Path>, dt: DType, dev: &Device) -> Result<Self> {
        Self::load_w8(base_dir, lora_dir, dt, dev, true)
    }

    /// `load`, with `w8: false` keeping the weights in `dt` whatever KEV_W8 says (an embedding model served beside Kev
    /// stays bit-comparable with its bf16 reference).
    pub fn load_w8(
        base_dir: &Path,
        lora_dir: Option<&Path>,
        dt: DType,
        dev: &Device,
        w8: bool,
    ) -> Result<Self> {
        let full = read_json(&base_dir.join("config.json"))?;
        let cfg = full.get("text_config").cloned().unwrap_or(full.clone());
        let mt = cfg["model_type"]
            .as_str()
            .or(full["model_type"].as_str())
            .unwrap_or("")
            .to_string();
        let ld = Loader::new(base_dir, lora_dir, dt, dev)?;
        let mut m = match mt.as_str() {
            "qwen3_5_text" | "qwen3_5" => Self::qwen35(&ld, &cfg, &full)?,
            "qwen3" => Self::dense(&ld, &cfg, &full, Family::Qwen3)?,
            "gemma3_text" | "gemma3" => Self::dense(&ld, &cfg, &full, Family::Gemma3)?,
            "gemma4_text" | "gemma4" | "gemma4_unified_text" | "gemma4_unified" => {
                Self::dense(&ld, &cfg, &full, Family::Gemma4)?
            }
            other => candle_core::bail!("unsupported model_type {other:?}"),
        };
        let merged = ld.finish()?;
        if let Some(mode) = kernels::w8_mode().filter(|_| w8) {
            if dt != DType::BF16 {
                candle_core::bail!("KEV_W8 needs --dtype bf16");
            }
            let (done, kept) = m.quantize_w8(mode)?;
            eprintln!(
                "kev: KEV_W8={} on {done} projections ({kept} kept bf16)",
                ["fp8", "int8", "fp8t"][mode as usize]
            );
        }
        eprintln!(
            "kev: {} backbone, {} layers, hidden {}, dtype {dt:?}, merged {merged} LoRA pairs",
            m.model_type,
            m.layers.len(),
            m.hidden
        );
        Ok(m)
    }

    /// This model with `adapter_dir`'s LoRA attached unmerged. The copy shares every base tensor with `self` (candle
    /// tensors are reference counted), so N adapters cost one base plus N small (A, B) sets. Load the base with no LoRA.
    /// `merged`: the adapter already merged into `self`, whose LoRA the attached branch subtracts, so the result is
    /// exactly base + this adapter: `(W + dM) + (dA - dM)`, one branch of both ranks.
    pub fn with_adapter(&self, base_dir: &Path, adapter_dir: &Path, merged: Option<&Path>) -> Result<Self> {
        let mut ld = Loader::new(base_dir, Some(adapter_dir), self.dt, &self.dev)?;
        ld.minus = merged.map(open_adapter).transpose()?;
        let mut m = self.clone();
        for (i, l) in m.layers.iter_mut().enumerate() {
            let [input, output, gate_up, down] = l.lora_groups(i);
            l.lora = [ld.adapter(&input)?, ld.adapter(&output)?, ld.adapter(&gate_up)?, ld.adapter(&down)?];
        }
        let n = ld.finish()?;
        // KEV_W8=int8: give every LoRA an int8 down-projection, so the projections keep their fused int8 rows
        let mut all_q8 = kernels::w8_mode() == Some(1);
        for l in m.layers.iter_mut().flat_map(|l| l.lora.iter_mut().flatten()) {
            let mut p = Proj::Dense(l.a.clone());
            if all_q8 && p.quantize_w8(1)? {
                l.aq = Some(p);
            } else {
                all_q8 = false;
            }
        }
        m.unmerged = !all_q8;
        eprintln!(
            "kev: {} attached unmerged ({n} LoRA pairs{})",
            adapter_dir.display(),
            if merged.is_some() { ", minus the merged adapter" } else { "" }
        );
        Ok(m)
    }

    /// Re-encode every layer projection as W8 (`Proj::quantize_w8`); -> (converted, kept dense).
    fn quantize_w8(&mut self, mode: i32) -> Result<(usize, usize)> {
        let (mut done, mut kept) = (0, 0);
        for p in self.layers.iter_mut().flat_map(|l| l.projs_mut()) {
            if p.quantize_w8(mode)? {
                done += 1
            } else {
                kept += 1
            }
        }
        Ok((done, kept))
    }

    /// Every layer projection with a name, in layer order: `layers.N.<mixer_in|mixer_out|gate_up|down>`.
    pub fn projections(&self) -> Vec<(String, &Proj)> {
        let kinds = ["mixer_in", "mixer_out", "gate_up", "down"];
        let mut out = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            let (a, b) = match &l.mixer {
                Mixer::Gdn(g) => (&g.proj, &g.out),
                Mixer::Attn(a) => (&a.qkv, &a.o),
            };
            for (k, p) in kinds.iter().zip([a, b, &l.gate_up, &l.down]) {
                out.push((format!("layers.{i}.{k}"), p));
            }
        }
        out
    }

    fn bail_unless_merged(&self) -> Result<()> {
        if self.unmerged || self.layers.iter().any(|l| l.lora.iter().any(Option::is_some)) {
            candle_core::bail!("remerge needs a merged backbone, one with no unmerged adapter attached");
        }
        Ok(())
    }

    /// This backbone with adapter `to` merged in instead of whatever it holds, on its own device: every projection
    /// is rebuilt from the base checkpoint (`base_dir`) exactly as `Model::load(base_dir, to)` builds it (W + delta
    /// in f32, one rounding to the model dtype, then `quantize_w8` when `self`'s projection is W8), so the result
    /// equals a fresh load. Everything else (embeddings, head, norms, conv) is shared with `self`; the result holds
    /// no unmerged LoRA branch. Reads the base weights from the checkpoint (page cache once warm) and costs the
    /// memory of the replaced projections.
    pub fn remerge(&self, base_dir: &Path, to: &Path) -> Result<Self> {
        self.bail_unless_merged()?;
        let ld = Loader::new(base_dir, Some(to), self.dt, &self.dev)?;
        let mut m = self.clone();
        for (i, l) in m.layers.iter_mut().enumerate() {
            let groups = l.lora_groups(i);
            for (p, modules) in l.projs_mut().into_iter().zip(&groups) {
                // as `linear` was asked at load: a module the base lacks was never built
                let modules: Vec<String> = modules.iter().filter(|m| ld.has(&format!("{m}.weight"))).cloned().collect();
                let mut fresh = ld.linear(&modules)?;
                if let Proj::W8 { mode, .. } = p {
                    fresh.quantize_w8(*mode)?;
                }
                *p = fresh;
            }
        }
        ld.finish()?;
        Ok(m)
    }

    /// `remerge` without reading the base: this merged backbone (adapter `from` folded in) becomes the one with `to`
    /// folded in, each projection a LoRA touches turning into W - delta_from + delta_to (delta = scale * B @ A in
    /// f32, the fused qkv / gate_up deltas stacked row-wise exactly as `linear` stacks the weights), re-quantized when
    /// W8. Costs the memory of the replaced projections plus one f32 projection of transient.
    ///
    /// Not equal to a fresh merge: `self`'s weights were rounded to the model dtype (and to int8) already, and that
    /// error carries over on top of the new rounding, so the result is a second, independent sample of the
    /// quantization noise a fresh load makes (`fast_parity` measures how much that moves answers).
    pub fn remerge_delta(&self, base_dir: &Path, from: &Path, to: &Path) -> Result<Self> {
        self.bail_unless_merged()?;
        let mut ld = Loader::new(base_dir, Some(to), self.dt, &self.dev)?;
        ld.minus = Some(open_adapter(from)?);
        let mut m = self.clone();
        for (i, l) in m.layers.iter_mut().enumerate() {
            let groups = l.lora_groups(i);
            for (p, modules) in l.projs_mut().into_iter().zip(&groups) {
                if let Some((a, b)) = ld.factors(modules)? {
                    p.add_delta(&b.matmul(&a)?)?;
                }
            }
        }
        ld.finish()?;
        Ok(m)
    }

    /// Whether `p` gets fused int8 rows: KEV_W8=int8, unless an unmerged LoRA has no int8 down-projection (then it
    /// needs the bf16 input, and each W8 projection quantizes its own rows).
    fn q8_in(&self, p: &Proj) -> bool {
        !self.unmerged && p.takes_q8()
    }

    fn qwen35(ld: &Loader, cfg: &Value, full: &Value) -> Result<Self> {
        let (dt, dev) = (ld.dt, &ld.dev);
        let hidden = u(cfg, "hidden_size")?;
        let (nh, nkv, hd) = (
            u(cfg, "num_attention_heads")?,
            u(cfg, "num_key_value_heads")?,
            u(cfg, "head_dim")?,
        );
        let (hk, hv) = (
            u(cfg, "linear_num_key_heads")?,
            u(cfg, "linear_num_value_heads")?,
        );
        if u(cfg, "linear_key_head_dim")? != DK
            || u(cfg, "linear_value_head_dim")? != DV
            || hv % hk != 0
        {
            candle_core::bail!("DeltaNet kernel supports {DK}x{DV} heads only");
        }
        let eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6);
        let inv = rope(cfg, "full_attention", hd, dev)?;
        let kk = u(cfg, "linear_conv_kernel_dim")?;
        let types: Vec<String> =
            serde_json::from_value(cfg["layer_types"].clone()).map_err(candle_core::Error::wrap)?;
        let norm1 = |name: &str| -> Result<Tensor> { ld.param(name)? + 1.0 };
        let gspec = GdnSpec {
            hk,
            hv,
            k: kk,
            ld: 2 * hk * DK + hv * DV + hv * DV + 2 * hv,
            eps,
        };
        let (mut lg, mut la) = (0, 0);
        let mut layers = Vec::new();
        for (i, ty) in types.iter().enumerate() {
            let p = format!("layers.{i}");
            let mixer = if ty == "linear_attention" {
                let m = format!("{p}.linear_attn");
                let conv = ld.param(&format!("{m}.conv1d.weight"))?; // [C, 1, K]
                lg += 1;
                Mixer::Gdn(Gdn {
                    spec: gspec.clone(),
                    lg: lg - 1,
                    proj: ld.linear(
                        &["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"]
                            .map(|s| format!("{m}.{s}")),
                    )?,
                    conv_w: conv.squeeze(1)?.t()?.contiguous()?,
                    a_neg: ld.param(&format!("{m}.A_log"))?.exp()?.neg()?,
                    dt_bias: ld.param(&format!("{m}.dt_bias"))?,
                    norm_w: ld.param(&format!("{m}.norm.weight"))?,
                    out: ld.weight(&format!("{m}.out_proj"))?,
                })
            } else {
                let m = format!("{p}.self_attn");
                la += 1;
                Mixer::Attn(Attn {
                    spec: AttnSpec {
                        nh,
                        nkv,
                        hd,
                        q_stride: 2 * hd,
                        k_off: 2 * nh * hd,
                        v_off: 2 * nh * hd + nkv * hd,
                        gate: true,
                        kv_eq: false,
                        v_norm: false,
                        qn: Some(norm1(&format!("{m}.q_norm.weight"))?),
                        kn: Some(norm1(&format!("{m}.k_norm.weight"))?),
                        mode: NormMode::F32,
                        eps,
                        inv_freq: inv.clone(),
                        scale: (hd as f64).powf(-0.5),
                        softcap: 0.0,
                        window: 0,
                        kv_off: (la - 1) * nkv * hd,
                        ld: 2 * nh * hd + 2 * nkv * hd,
                        f16: false,
                    },
                    qkv: ld.linear(&["q_proj", "k_proj", "v_proj"].map(|s| format!("{m}.{s}")))?,
                    o: ld.weight(&format!("{m}.o_proj"))?,
                })
            };
            layers.push(Layer {
                in_norm: norm1(&format!("{p}.input_layernorm.weight"))?,
                post_mix: None,
                pre_mlp: norm1(&format!("{p}.post_attention_layernorm.weight"))?,
                post_mlp: None,
                scalar: 1.0,
                mixer,
                gate_up: ld.linear(&["gate_proj", "up_proj"].map(|s| format!("{p}.mlp.{s}")))?,
                down: ld.weight(&format!("{p}.mlp.down_proj"))?,
                lora: Default::default(),
            });
        }
        let tied = full["tie_word_embeddings"]
            .as_bool()
            .or(cfg["tie_word_embeddings"].as_bool())
            .unwrap_or(true);
        Ok(Self {
            model_type: "qwen3_5_text".into(),
            hidden,
            dt,
            dev: dev.clone(),
            embed: Proj::Dense(ld.raw("embed_tokens.weight")?.to_dtype(dt)?),
            lm_head: if tied { None } else { ld.lm_head()? },
            final_softcap: 0.0,
            embed_scale: None,
            eps,
            norm_mode: NormMode::F32,
            act: Act::Silu,
            round_act: false,
            layers,
            norm: norm1("norm.weight")?,
            cache: CacheShape {
                gdn_layers: lg,
                conv: (kk - 1) * gspec.c(),
                rec: hv * DK * DV,
                kv: la * nkv * hd,
            },
            unmerged: false,
        })
    }

    /// Dense decoders: Qwen3, Gemma 3, Gemma 4 (text).
    fn dense(ld: &Loader, cfg: &Value, full: &Value, fam: Family) -> Result<Self> {
        let (dt, dev) = (ld.dt, &ld.dev);
        let hidden = u(cfg, "hidden_size")?;
        let nl = u(cfg, "num_hidden_layers")?;
        let nh = u(cfg, "num_attention_heads")?;
        let hd = cfg["head_dim"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or(hidden / nh);
        let eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6);
        let gemma = fam != Family::Qwen3;
        // a Gemma 4 GGUF in f32 runs as llama.cpp runs it: q8_1 x Q8_0 products, f16 attention, ggml's RoPE frequencies
        let ggml = fam == Family::Gemma4 && ld.is_gguf() && dt == DType::F32;
        // Gemma 3 norms are zero-centred (1 + w); Qwen3 and Gemma 4 use w
        let nw = |name: &str| -> Result<Tensor> {
            let w = ld.param(name)?;
            if fam == Family::Gemma3 {
                w + 1.0
            } else {
                Ok(w)
            }
        };
        let types: Vec<String> = match cfg["layer_types"].as_array() {
            Some(a) => a
                .iter()
                .map(|x| x.as_str().unwrap_or("full_attention").to_string())
                .collect(),
            None if fam == Family::Gemma3 => {
                let pat = cfg["sliding_window_pattern"].as_u64().unwrap_or(6) as usize;
                (0..nl)
                    .map(|i| {
                        if (i + 1) % pat == 0 {
                            "full_attention"
                        } else {
                            "sliding_attention"
                        }
                        .to_string()
                    })
                    .collect()
            }
            None => vec!["full_attention".into(); nl],
        };
        let window = cfg["sliding_window"].as_u64().unwrap_or(0) as usize;
        let use_window = fam != Family::Qwen3 || cfg["use_sliding_window"].as_bool() == Some(true);
        let mut layers = Vec::with_capacity(nl);
        let mut kv_off = 0;
        for (i, ty) in types.iter().enumerate().take(nl) {
            let p = format!("layers.{i}");
            let m = format!("{p}.self_attn");
            let global = ty != "sliding_attention";
            if fam == Family::Gemma4
                && (cfg["num_kv_shared_layers"].as_u64().unwrap_or(0) > 0
                    || cfg["hidden_size_per_layer_input"].as_u64().unwrap_or(0) > 0)
            {
                candle_core::bail!(
                    "Gemma 4 with per-layer inputs or shared KV layers (E2B/E4B) is not supported"
                );
            }
            // head size and KV heads from the tensors: Gemma 4 global layers have their own (global_head_dim, or
            // per_layer_config), and keys double as values where there is no v_proj
            let qn = nw(&format!("{m}.q_norm.weight"))?;
            let lhd = qn.dims1()?;
            let kv_eq = fam == Family::Gemma4 && global && !ld.has(&format!("{m}.v_proj.weight"));
            let mut projs = vec![
                ld.weight(&format!("{m}.q_proj"))?,
                ld.weight(&format!("{m}.k_proj"))?,
            ];
            let lkv = projs[1].rows() / lhd;
            if !kv_eq {
                projs.push(ld.weight(&format!("{m}.v_proj"))?);
            }
            let scale = match fam {
                Family::Gemma4 => 1.0,
                Family::Gemma3 => cfg["query_pre_attn_scalar"]
                    .as_f64()
                    .unwrap_or(hd as f64)
                    .powf(-0.5),
                Family::Qwen3 => (lhd as f64).powf(-0.5),
            };
            let spec = AttnSpec {
                nh,
                nkv: lkv,
                hd: lhd,
                q_stride: lhd,
                k_off: nh * lhd,
                v_off: nh * lhd + lkv * lhd,
                gate: false,
                kv_eq,
                v_norm: fam == Family::Gemma4,
                qn: Some(qn),
                kn: Some(nw(&format!("{m}.k_norm.weight"))?),
                mode: if fam == Family::Qwen3 {
                    NormMode::Rounded
                } else {
                    NormMode::F32
                },
                eps,
                inv_freq: rope_as(
                    cfg,
                    if global {
                        "full_attention"
                    } else {
                        "sliding_attention"
                    },
                    lhd,
                    dev,
                    ggml,
                )?,
                scale,
                softcap: cfg["attn_logit_softcapping"].as_f64().unwrap_or(0.0),
                window: if !global && use_window { window } else { 0 },
                kv_off,
                ld: nh * lhd + if kv_eq { lkv * lhd } else { 2 * lkv * lhd },
                f16: ggml,
            };
            kv_off += lkv * lhd;
            let scalar = if fam == Family::Gemma4 && ld.has(&format!("{p}.layer_scalar")) {
                ld.raw(&format!("{p}.layer_scalar"))?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?[0] as f64
            } else {
                1.0
            };
            layers.push(Layer {
                in_norm: nw(&format!("{p}.input_layernorm.weight"))?,
                post_mix: if gemma {
                    Some(nw(&format!("{p}.post_attention_layernorm.weight"))?)
                } else {
                    None
                },
                pre_mlp: nw(&format!(
                    "{p}.{}",
                    if gemma {
                        "pre_feedforward_layernorm.weight"
                    } else {
                        "post_attention_layernorm.weight"
                    }
                ))?,
                post_mlp: if gemma {
                    Some(nw(&format!("{p}.post_feedforward_layernorm.weight"))?)
                } else {
                    None
                },
                scalar,
                mixer: Mixer::Attn(Attn {
                    spec,
                    qkv: Proj::cat(projs)?,
                    o: ld.weight(&format!("{m}.o_proj"))?,
                }),
                gate_up: ld.linear(&["gate_proj", "up_proj"].map(|s| format!("{p}.mlp.{s}")))?,
                down: ld.weight(&format!("{p}.mlp.down_proj"))?,
                lora: Default::default(),
            });
        }
        let tied = full["tie_word_embeddings"]
            .as_bool()
            .or(cfg["tie_word_embeddings"].as_bool())
            .unwrap_or(true);
        // Gemma scales the embeddings by sqrt(hidden), a tensor in the model dtype
        let embed_scale = gemma.then(|| {
            let s = (hidden as f64).sqrt();
            if dt == DType::BF16 {
                half::bf16::from_f64(s).to_f64()
            } else {
                s as f32 as f64
            }
        });
        Ok(Self {
            model_type: cfg["model_type"].as_str().unwrap_or("").into(),
            hidden,
            dt,
            dev: dev.clone(),
            embed: match ld.q8("embed_tokens.weight")? {
                Some(p) => p,
                None => Proj::Dense(ld.raw("embed_tokens.weight")?.to_dtype(dt)?),
            },
            lm_head: if tied { None } else { ld.lm_head()? },
            final_softcap: cfg["final_logit_softcapping"].as_f64().unwrap_or(0.0),
            embed_scale,
            eps,
            norm_mode: if fam == Family::Qwen3 {
                NormMode::Rounded
            } else {
                NormMode::F32
            },
            act: if gemma { Act::GeluTanh } else { Act::Silu },
            round_act: true,
            layers,
            norm: nw("norm.weight")?,
            cache: CacheShape {
                gdn_layers: 0,
                conv: 0,
                rec: 0,
                kv: kv_off,
            },
            unmerged: false,
        })
    }

    /// Output rows `ids` of the vocabulary (the untied lm_head, else the tied embedding), in the model dtype.
    pub fn out_rows_at(&self, ids: &[u32]) -> Result<Tensor> {
        match &self.lm_head {
            Some(w) => w.index_select(&Tensor::new(ids, &self.dev)?, 0),
            None => self.embed.rows_at(ids, self.dt),
        }
    }

    pub fn vocab(&self) -> usize {
        self.lm_head
            .as_ref()
            .map_or_else(|| self.embed.rows(), |w| w.dim(0).unwrap_or(0))
    }

    /// One pass over the packed tokens `ids` (laid out as `pack`): fills the caches of the state-building sequences
    /// and returns the final-norm hidden states at the packed positions `picks` (rounded to the model dtype, as the
    /// reference's last_hidden_state), f32 [picks, hidden]. With no picks the last layer stops once its caches are
    /// written.
    pub fn forward(&self, pack: &Pack, ids: &[u32], picks: &[u32]) -> Result<Tensor> {
        let (mode, eps) = (self.norm_mode, self.eps);
        let (x, h) = prof::time(0, &self.dev, || {
            let mut x = self.embed.rows_at(ids, self.dt)?;
            if let Some(s) = self.embed_scale {
                x = (x * s)?;
            }
            let h = if self.q8_in(mixer_in(&self.layers[0].mixer)) {
                let (_, q, s) =
                    kernels::add_norm_q8(&x, None, Some(&self.layers[0].in_norm), eps, mode, 1.0)?;
                In::Q(q, s)
            } else {
                In::T(kernels::add_norm(&x, None, Some(&self.layers[0].in_norm), eps, mode, 1.0)?.1)
            };
            Ok((x, h))
        })?;
        let (mut x, mut h) = (x, h);
        let picks_t = Tensor::new(picks, &self.dev)?;
        let nl = self.layers.len();
        for (i, l) in self.layers.iter().enumerate() {
            let last = i + 1 == nl;
            let Some(core) = self.mixer(l, &h, pack, last && picks.is_empty(), !last)?
            else {
                break;
            };
            let (core, xr) = if last {
                let In::T(core) = core else {
                    unreachable!("the last layer's mixer output stays bf16")
                };
                (
                    In::T(core.index_select(&picks_t, 0)?),
                    x.index_select(&picks_t, 0)?,
                )
            } else {
                (core, x)
            };
            let mut mixed = match &l.mixer {
                Mixer::Gdn(g) => proj_timed(&g.out, &l.lora[1], &core, Some((7, &self.dev)))?,
                Mixer::Attn(a) => proj_timed(&a.o, &l.lora[1], &core, Some((7, &self.dev)))?,
            };
            if let Some(w) = &l.post_mix {
                mixed = kernels::add_norm(&mixed, None, Some(w), eps, mode, 1.0)?.1;
            }
            let (xn, hn) = prof::time(8, &self.dev, || {
                Ok(if self.q8_in(&l.gate_up) {
                    let (xn, q, s) =
                        kernels::add_norm_q8(&xr, Some(&mixed), Some(&l.pre_mlp), eps, mode, 1.0)?;
                    (xn, In::Q(q, s))
                } else {
                    let (xn, hn) =
                        kernels::add_norm(&xr, Some(&mixed), Some(&l.pre_mlp), eps, mode, 1.0)?;
                    (xn, In::T(hn))
                })
            })?;
            let gu = proj_timed(&l.gate_up, &l.lora[2], &hn, Some((9, &self.dev)))?;
            let act = prof::time(10, &self.dev, || {
                Ok(if self.q8_in(&l.down) {
                    let (q, s) = kernels::act_mul_q8(&gu, self.act, self.round_act)?;
                    In::Q(q, s)
                } else {
                    In::T(kernels::act_mul(&gu, self.act, self.round_act)?)
                })
            })?;
            drop(gu);
            let mut m = proj_timed(&l.down, &l.lora[3], &act, Some((11, &self.dev)))?;
            if let Some(w) = &l.post_mlp {
                m = kernels::add_norm(&m, None, Some(w), eps, mode, 1.0)?.1;
            }
            let next = if last {
                &self.norm
            } else {
                &self.layers[i + 1].in_norm
            };
            if last {
                let out = prof::time(13, &self.dev, || {
                    let (_, hn2) = kernels::add_norm(&xn, Some(&m), Some(next), eps, mode, l.scalar)?;
                    hn2.to_dtype(DType::F32)
                });
                prof::pass_done();
                return out;
            }
            let (xn2, hn2) = prof::time(8, &self.dev, || {
                Ok(if self.q8_in(mixer_in(&self.layers[i + 1].mixer)) {
                    let (xn2, q, s) =
                        kernels::add_norm_q8(&xn, Some(&m), Some(next), eps, mode, l.scalar)?;
                    (xn2, In::Q(q, s))
                } else {
                    let (xn2, hn2) = kernels::add_norm(&xn, Some(&m), Some(next), eps, mode, l.scalar)?;
                    (xn2, In::T(hn2))
                })
            })?;
            x = xn2;
            h = hn2;
        }
        Tensor::zeros((0, self.hidden), DType::F32, &self.dev)
    }

    /// The mixer's output for its output projection: int8 rows when `q8_out` and that projection takes them.
    fn mixer(
        &self,
        l: &Layer,
        h: &In,
        pack: &Pack,
        cache_only: bool,
        q8_out: bool,
    ) -> Result<Option<In>> {
        Ok(match &l.mixer {
            Mixer::Gdn(g) => {
                let p = proj_timed(&g.proj, &l.lora[0], h, Some((1, &self.dev)))?;
                let o = prof::time(2, &self.dev, || {
                    kernels::conv_gdn(&p, &g.conv_w, &g.a_neg, &g.dt_bias, pack, &g.spec, g.lg)
                })?;
                if cache_only {
                    return Ok(None);
                }
                prof::time(3, &self.dev, || {
                    Ok(if q8_out && self.q8_in(&g.out) {
                        let (q, s) = kernels::gated_norm_q8(&o, &p, &g.norm_w, &g.spec)?;
                        Some(In::Q(q, s))
                    } else {
                        Some(In::T(kernels::gated_norm(&o, &p, &g.norm_w, &g.spec)?))
                    })
                })?
            }
            Mixer::Attn(a) => {
                let p = proj_timed(&a.qkv, &l.lora[0], h, Some((4, &self.dev)))?;
                let (q, k, v) = prof::time(5, &self.dev, || kernels::qkv_prep(&p, pack, &a.spec))?;
                if cache_only {
                    return Ok(None);
                }
                Some(In::T(prof::time(6, &self.dev, || kernels::attention(&q, &k, &v, &p, pack, &a.spec))?))
            }
        })
    }
}

/// KEV_PROF=1: wall time of each block of the forward pass between device syncs (so blocks do not overlap and each
/// one's GPU time is exact; total throughput drops while it is on). Totals print to stderr every 50 passes.
pub mod prof {
    use candle_core::{Device, Result};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    use std::time::Instant;

    pub const NAMES: [&str; 14] = ["embed+norm", "gdn in-proj", "gdn conv+delta", "gdn gated-norm", "attn qkv-proj",
        "attn qkv-prep", "attn core", "out-proj", "add+norm", "mlp gate_up", "mlp act", "mlp down", "lora delta",
        "final"];
    static NS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
    static CALLS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
    static PASSES: AtomicU64 = AtomicU64::new(0);
    static ON: OnceLock<bool> = OnceLock::new();
    static PRINTING: AtomicBool = AtomicBool::new(false);

    pub fn on() -> bool {
        *ON.get_or_init(|| std::env::var("KEV_PROF").is_ok_and(|v| v == "1"))
    }

    /// Run `f` as block `i`, timed between syncs when profiling.
    pub fn time<T>(i: usize, dev: &Device, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if !on() {
            return f();
        }
        dev.synchronize()?;
        let t = Instant::now();
        let r = f()?;
        dev.synchronize()?;
        NS[i].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        CALLS[i].fetch_add(1, Relaxed);
        Ok(r)
    }

    pub fn pass_done() {
        if !on() || !(PASSES.fetch_add(1, Relaxed) + 1).is_multiple_of(50) || PRINTING.swap(true, Relaxed) {
            return;
        }
        let tot: u64 = NS.iter().map(|n| n.load(Relaxed)).sum::<u64>().max(1);
        let mut rows: Vec<(usize, u64)> = (0..NAMES.len()).map(|i| (i, NS[i].load(Relaxed))).collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1));
        eprintln!("kev prof after {} passes ({:.2} s in blocks):", PASSES.load(Relaxed), tot as f64 / 1e9);
        for (i, ns) in rows {
            let c = CALLS[i].load(Relaxed).max(1);
            eprintln!("  {:>5.1}%  {:<16} {:>9.1} us/call  x{}", 100.0 * ns as f64 / tot as f64, NAMES[i], ns as f64 / c as f64 / 1e3, c);
        }
        PRINTING.store(false, Relaxed);
    }
}

/// A projection plus its unmerged LoRA, with the base counted as profiler block `base` and the LoRA delta as its own.
fn proj_timed(p: &Proj, lora: &Option<Lora>, x: &In, base: Option<(usize, &Device)>) -> Result<Tensor> {
    let y = match base {
        Some((i, dev)) => prof::time(i, dev, || p.forward_in(x))?,
        None => p.forward_in(x)?,
    };
    match (lora, base) {
        (None, _) => Ok(y),
        (Some(l), Some((_, dev))) => prof::time(12, dev, || l.add_to(y, x)),
        (Some(l), None) => l.add_to(y, x),
    }
}

/// The projection a mixer's input goes through first.
fn mixer_in(m: &Mixer) -> &Proj {
    match m {
        Mixer::Gdn(g) => &g.proj,
        Mixer::Attn(a) => &a.qkv,
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Family {
    Qwen3,
    Gemma3,
    Gemma4,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    // The structure of the real Kev adapters over Qwen3.5-4B-Base (kev-4b, combo-r8/step-400: PEFT 0.21, r = 16,
    // lora_alpha = 32, no rslora / rank_pattern / alpha_pattern / modules_to_save, all 12 projection modules on every
    // layer), scaled down: 4 layers (3 DeltaNet, 1 full attention), DeltaNet in_proj = qkv | z | b | a stacked,
    // attention q (with its gate) | k | v stacked, gate | up stacked, with the real row ratios (hv = 2 hk, q = 2 nh hd).
    const HIDDEN: usize = 64;
    const INTER: usize = 96;
    const HK: usize = 8;
    const HV: usize = 16;
    const NH: usize = 4;
    const HD: usize = 32;
    const LAYERS: usize = 4; // the last one is full attention

    /// Every adapter-targetable projection of the tiny checkpoint: (module, out, in).
    fn modules() -> Vec<(String, usize, usize)> {
        let mut v = Vec::new();
        for l in 0..LAYERS {
            let (under, list): (&str, Vec<(&str, usize, usize)>) = if l < LAYERS - 1 {
                (
                    "linear_attn",
                    vec![
                        ("in_proj_qkv", 2 * HK * DK + HV * DV, HIDDEN),
                        ("in_proj_z", HV * DV, HIDDEN),
                        ("in_proj_b", HV, HIDDEN),
                        ("in_proj_a", HV, HIDDEN),
                        ("out_proj", HIDDEN, HV * DV),
                    ],
                )
            } else {
                (
                    "self_attn",
                    vec![("q_proj", 2 * NH * HD, HIDDEN), ("k_proj", HD, HIDDEN), ("v_proj", HD, HIDDEN), ("o_proj", HIDDEN, NH * HD)],
                )
            };
            v.extend(list.into_iter().map(|(n, o, i)| (format!("layers.{l}.{under}.{n}"), o, i)));
            v.extend([("gate_proj", INTER, HIDDEN), ("up_proj", INTER, HIDDEN), ("down_proj", HIDDEN, INTER)].map(|(n, o, i)| (format!("layers.{l}.mlp.{n}"), o, i)));
        }
        v
    }

    struct Rng(u64);
    impl Rng {
        /// Uniform in [-0.5, 0.5).
        fn tensor(&mut self, shape: &[usize]) -> Tensor {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|_| {
                    self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .collect();
            Tensor::from_vec(v, shape.to_vec(), &Device::Cpu).unwrap()
        }
    }

    fn save(map: HashMap<String, Tensor>, path: PathBuf) {
        candle_core::safetensors::save(&map, path).unwrap();
    }

    /// The tiny checkpoint and two adapters over it (r = 16, alpha = 32, B scaled down as trained LoRAs are), the
    /// first lacking the modules whose names end in one of `skip_x`, the second `skip_y`. -> (base, x, y).
    fn fixture(name: &str, skip_x: &[&str], skip_y: &[&str]) -> (PathBuf, PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!("zev_remerge_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut rng = Rng(7);
        let base = root.join("base");
        std::fs::create_dir_all(&base).unwrap();
        let types: Vec<&str> = (0..LAYERS).map(|l| if l < LAYERS - 1 { "linear_attention" } else { "full_attention" }).collect();
        std::fs::write(
            base.join("config.json"),
            serde_json::json!({"model_type": "qwen3_5_text", "hidden_size": HIDDEN, "num_attention_heads": NH, "num_key_value_heads": 1, "head_dim": HD,
                "linear_num_key_heads": HK, "linear_num_value_heads": HV, "linear_key_head_dim": DK, "linear_value_head_dim": DV,
                "linear_conv_kernel_dim": 4, "layer_types": types, "rms_norm_eps": 1e-6})
            .to_string(),
        )
        .unwrap();
        let mut t: HashMap<String, Tensor> = HashMap::new();
        for (m, out, inn) in modules() {
            t.insert(format!("model.{m}.weight"), rng.tensor(&[out, inn]));
        }
        for (n, shape) in [("embed_tokens.weight", vec![40, HIDDEN]), ("norm.weight", vec![HIDDEN])] {
            t.insert(format!("model.{n}"), rng.tensor(&shape));
        }
        for l in 0..LAYERS {
            for n in ["input_layernorm", "post_attention_layernorm"] {
                t.insert(format!("model.layers.{l}.{n}.weight"), rng.tensor(&[HIDDEN]));
            }
            let extra: Vec<(&str, Vec<usize>)> = if l < LAYERS - 1 {
                vec![
                    ("linear_attn.conv1d.weight", vec![2 * HK * DK + HV * DV, 1, 4]),
                    ("linear_attn.A_log", vec![HV]),
                    ("linear_attn.dt_bias", vec![HV]),
                    ("linear_attn.norm.weight", vec![DV]),
                ]
            } else {
                vec![("self_attn.q_norm.weight", vec![HD]), ("self_attn.k_norm.weight", vec![HD])]
            };
            for (n, shape) in extra {
                t.insert(format!("model.layers.{l}.{n}"), rng.tensor(&shape));
            }
        }
        save(t, base.join("model.safetensors"));
        let adapter = |dir: &str, seed: u64, skip: &[&str]| {
            let d = root.join(dir);
            std::fs::create_dir_all(&d).unwrap();
            let targets = ["in_proj_b", "in_proj_qkv", "gate_proj", "v_proj", "o_proj", "k_proj", "up_proj", "in_proj_z", "in_proj_a", "out_proj", "down_proj", "q_proj"];
            std::fs::write(
                d.join("adapter_config.json"),
                serde_json::json!({"peft_type": "LORA", "r": 16, "lora_alpha": 32, "use_rslora": false, "use_dora": false, "rank_pattern": {}, "alpha_pattern": {},
                    "target_modules": targets, "modules_to_save": null})
                .to_string(),
            )
            .unwrap();
            let mut rng = Rng(seed);
            let mut t = HashMap::new();
            for (m, out, inn) in modules().iter().filter(|(m, _, _)| !skip.iter().any(|s| m.ends_with(s))) {
                t.insert(format!("base_model.model.model.{m}.lora_A.weight"), rng.tensor(&[16, *inn]));
                t.insert(format!("base_model.model.model.{m}.lora_B.weight"), (rng.tensor(&[*out, 16]) * 0.2).unwrap());
            }
            save(t, d.join("adapter_model.safetensors"));
            d
        };
        let (x, y) = (adapter("x", 11, skip_x), adapter("y", 13, skip_y));
        (base, x, y)
    }

    /// Each layer projection as f32 (W8 dequantized) with its row scales.
    fn weights(m: &Model) -> Vec<(Tensor, Option<Tensor>)> {
        m.projections().iter().map(|(_, p)| p.dequantized().unwrap()).collect()
    }

    fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
        (a - b).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap()
    }

    /// Largest |a - b| over all projections.
    fn drift(a: &Model, b: &Model) -> f32 {
        weights(a).iter().zip(weights(b)).map(|((x, _), (y, _))| max_abs(x, &y)).fold(0.0, f32::max)
    }

    /// Every projection of `a` is `b`'s to the last bit: values and, for W8, scales.
    fn assert_identical(a: &Model, b: &Model) {
        for (((name, _), (wa, sa)), (wb, sb)) in a.projections().iter().zip(weights(a)).zip(weights(b)) {
            assert_eq!(max_abs(&wa, &wb), 0.0, "{name} differs");
            if let (Some(sa), Some(sb)) = (sa, sb) {
                assert_eq!(max_abs(&sa, &sb), 0.0, "{name} scales differ");
            }
        }
    }

    /// Every element of every projection of `a` is within (the row scales of a, b, c) / 2 + `slack` of `b`'s.
    fn assert_within_quantization(a: &Model, b: &Model, c: &Model, slack: f32) {
        let (wa, wb, wc) = (weights(a), weights(b), weights(c));
        for ((a, b), c) in wa.iter().zip(&wb).zip(&wc) {
            let (Some(sa), Some(sb), Some(sc)) = (&a.1, &b.1, &c.1) else { panic!("a projection stayed dense") };
            let tol = ((((sa + sb).unwrap() + sc).unwrap() * 0.5).unwrap() + slack as f64).unwrap().unsqueeze(1).unwrap();
            let over = (&a.0 - &b.0).unwrap().abs().unwrap().broadcast_sub(&tol).unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
            assert!(over <= 0.0, "a weight is {over} past its quantization tolerance");
        }
    }

    /// Every element of every dense projection of `a` is within 2^-7 of its matrix's largest weight from `b`'s (two bf16 roundings).
    fn assert_within_bf16(a: &Model, b: &Model) {
        for ((wa, _), (wb, _)) in weights(a).iter().zip(weights(b)) {
            // the first merge rounded a value that cancelled down to the final one, so the step is the weight matrix's, not the element's
            let step = wb.abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap() as f64 * 2f64.powi(-7) + 1e-6;
            let tol = wb.zeros_like().unwrap().affine(1.0, step).unwrap();
            let over = (wa - &wb).unwrap().abs().unwrap().sub(&tol).unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
            assert!(over <= 0.0, "a weight is {over} past bf16 rounding of a fresh merge");
        }
    }

    fn load(base: &Path, adapter: &Path, dt: DType) -> Model {
        Model::load(base, Some(adapter), dt, &Device::Cpu).unwrap()
    }

    fn load_w8(base: &Path, adapter: &Path) -> Model {
        let mut m = load(base, adapter, DType::BF16);
        let (done, kept) = m.quantize_w8(1).unwrap();
        assert_eq!((done, kept), (m.layers.len() * 4, 0));
        m
    }

    fn cleanup(base: &Path) {
        let _ = std::fs::remove_dir_all(base.parent().unwrap());
    }

    #[test]
    fn remerge_dense_f32_equals_a_fresh_merge() {
        let (base, x, y) = fixture("dense", &[], &[]);
        let (mx, my) = (load(&base, &x, DType::F32), load(&base, &y, DType::F32));
        assert!(drift(&mx, &my) > 0.1, "the adapters must differ for this test to mean anything");
        // from the base: the fresh load's own arithmetic
        let r = mx.remerge(&base, &y).unwrap();
        assert!(r.layers.iter().all(|l| l.lora.iter().all(Option::is_none)));
        assert_identical(&r, &my);
        // from the previous merge, by delta
        let d = mx.remerge_delta(&base, &x, &y).unwrap();
        let e = drift(&d, &my);
        assert!(e < 1e-6, "delta remerge X->Y is {e} from a fresh merge of Y");
        let e = drift(&d.remerge_delta(&base, &y, &x).unwrap(), &mx);
        assert!(e < 1e-6, "delta remerge X->Y->X is {e} from X");
        // what neither adapter touches is the same tensor, not a copy
        assert_eq!(r.norm.to_vec1::<f32>().unwrap(), mx.norm.to_vec1::<f32>().unwrap());
        cleanup(&base);
    }

    #[test]
    fn remerge_dense_bf16_stays_within_bf16_rounding() {
        let (base, x, y) = fixture("bf16", &[], &[]);
        let (mx, my) = (load(&base, &x, DType::BF16), load(&base, &y, DType::BF16));
        assert!(drift(&mx, &my) > 0.1, "the adapters must differ for this test to mean anything");
        assert_identical(&mx.remerge(&base, &y).unwrap(), &my);
        assert_within_bf16(&mx.remerge_delta(&base, &x, &y).unwrap(), &my);
        cleanup(&base);
    }

    #[test]
    fn remerge_w8_from_the_base_is_a_fresh_load() {
        let (base, x, y) = fixture("w8", &[], &[]);
        let (mx, my) = (load_w8(&base, &x), load_w8(&base, &y));
        assert!(drift(&mx, &my) > 0.1, "the adapters must differ for this test to mean anything");
        let r = mx.remerge(&base, &y).unwrap();
        assert_identical(&r, &my);
        assert_identical(&r.remerge(&base, &x).unwrap(), &mx);
        cleanup(&base);
    }

    #[test]
    fn remerge_delta_w8_stays_within_quantization_error() {
        let (base, x, y) = fixture("w8delta", &[], &[]);
        let (mx, my) = (load_w8(&base, &x), load_w8(&base, &y));
        let r = mx.remerge_delta(&base, &x, &y).unwrap();
        // X's error, Y's, and the new one: three roundings, each at most half a quantization step (+ bf16's)
        assert_within_quantization(&r, &my, &mx, 0.02);
        let back = r.remerge_delta(&base, &y, &x).unwrap();
        assert_within_quantization(&back, &mx, &my, 0.03);
        cleanup(&base);
    }

    #[test]
    fn remerge_handles_adapters_that_target_different_modules() {
        // fused groups where one adapter has a module the other lacks
        let (base, x, y) = fixture("asym", &["in_proj_b", "in_proj_a", "v_proj", "up_proj"], &["k_proj", "in_proj_z", "layers.2.mlp.gate_proj"]);
        let (mx, my) = (load(&base, &x, DType::F32), load(&base, &y, DType::F32));
        assert_identical(&mx.remerge(&base, &y).unwrap(), &my);
        let e = drift(&mx.remerge_delta(&base, &x, &y).unwrap(), &my);
        assert!(e < 1e-6, "delta remerge is {e} from a fresh merge");
        cleanup(&base);
    }

    #[test]
    fn remerge_refuses_an_unmerged_model() {
        let (base, x, y) = fixture("refuse", &[], &[]);
        let m = Model::load(&base, None, DType::F32, &Device::Cpu).unwrap().with_adapter(&base, &x, None).unwrap();
        assert!(m.remerge(&base, &y).is_err());
        assert!(m.remerge_delta(&base, &x, &y).is_err());
        cleanup(&base);
    }
}
