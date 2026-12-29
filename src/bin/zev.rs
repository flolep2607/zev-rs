use clap::{Parser, Subcommand};
use zev::kev::load;

#[derive(Parser)]
#[command(name = "zev")]
#[command(about = "Zev: Kev decision models and embeddings served on Candle")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the Zev HTTP API server
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        #[arg(short, long, default_value_t = 8080)]
        port: u16,

        #[arg(short, long)]
        temperature: Option<f64>,

        /// Serve a model on the Candle backend: a checkpoint dir or a Hub id[@revision] (repeat to serve several; the
        /// request's `model` picks one, the first is the default). The family (Kev, decider, JevK5) is detected. Kev
        /// adapters on the same base share one copy of it (LoRAs unmerged); the request's `model` is the spec as given.
        /// `NAME=SPEC` also serves it as NAME, its first name: the label in /metrics and /health, stable across versions.
        #[arg(long = "model")]
        models: Vec<String>,

        /// Serve a Kev checkpoint on the Candle backend: the adapter snapshot (adapter_model.safetensors,
        /// adapter_config.json, head.safetensors + head_meta.json converted from head.pt)
        #[arg(long)]
        kev: Option<std::path::PathBuf>,

        /// The base model snapshot (config.json, tokenizer.json, *.safetensors)
        #[arg(long)]
        base: Option<std::path::PathBuf>,

        /// Directory holding head.safetensors + head_meta.json (default: --kev)
        #[arg(long)]
        head: Option<std::path::PathBuf>,

        /// bf16 (kev.serve's default) or f32
        #[arg(long, default_value = "bf16")]
        dtype: String,

        /// States kept in the prefix cache (per model worker)
        #[arg(long, default_value_t = 8)]
        prefix_cache: usize,

        /// Token budget of one batched pass (a larger single request runs alone)
        #[arg(long, default_value_t = 8192)]
        pass_tokens: usize,

        /// CUDA devices to run a model worker on, e.g. 0,1 (one per GPU) or 0,0 (two instances on GPU 0)
        #[arg(long, default_value = "0")]
        devices: String,
    },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Commands::Serve {
        host,
        port,
        temperature,
        models,
        kev,
        base,
        head,
        dtype,
        prefix_cache,
        pass_tokens,
        devices,
    } = Cli::parse().command;
    let o = load::LoadOpts {
        dtype: match dtype.as_str() {
            "f32" | "fp32" => candle_core::DType::F32,
            _ => candle_core::DType::BF16,
        },
        devices: devices
            .split(',')
            .filter(|d| !d.is_empty())
            .map(|d| d.trim().parse())
            .collect::<Result<_, _>>()?,
        serve: zev::kev::serve::Opts {
            prefix_cache,
            pass_tokens,
        },
        temperature,
    };
    let mut served = Vec::new();
    if let (Some(kev), Some(base)) = (&kev, &base) {
        served.push(load::load_kev(kev, base, head.as_ref().unwrap_or(kev), &o)?);
    }
    served.extend(load::load_all(&models, &o)?);
    if served.is_empty() {
        return Err("no model to serve: give --model, or --kev with --base".into());
    }
    let router = zev::kev::serve::router(served);
    let addr = format!("{}:{}", host, port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("Zev API server running on http://{}", addr);
    axum::serve(listener, router).await?;
    Ok(())
}
