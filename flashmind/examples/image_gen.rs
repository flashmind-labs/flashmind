//! Generate images via a dedicated image API (e.g. GPT Image).
//!
//! ```sh
//! cargo run -p flashmind --example image_gen -- \
//!   --api-key YOUR_KEY \
//!   --prompt "A cat wearing a top hat"
//!
//! # With OpenAI directly:
//! cargo run -p flashmind --example image_gen -- \
//!   --api-key YOUR_KEY \
//!   --prompt "A cat wearing a top hat" \
//!   --model openai:gpt-image-2.6-flare \
//!   --quality high
//! ```

use std::sync::Arc;

use clap::Parser;
use futures::StreamExt;

use flashmind::llm::OpenRouterProvider;
use flashmind::types::{ImageGenRequest, LlmProvider, Model, StreamEvent};

#[derive(Parser)]
#[command(about = "Generate an image using a dedicated image generation API")]
struct Args {
    #[arg(long, env = "OPENROUTER_API_KEY")]
    api_key: String,

    #[arg(
        long,
        default_value = "openrouter:google/gemini-nano-banana-3",
        help = "Image model [e.g. openrouter:google/gemini-nano-banana-3, openai:gpt-image-2.6-flare]"
    )]
    model: Model,

    #[arg(long)]
    prompt: String,

    #[arg(
        long,
        help = "Image dimensions [GPT Image: 1024x1024, 1536x1024, 1024x1536, auto]"
    )]
    size: Option<String>,

    #[arg(long, help = "Image quality [GPT Image: low, medium, high]")]
    quality: Option<String>,

    #[arg(long, help = "Image style, for models that have one")]
    style: Option<String>,

    #[arg(long, help = "Number of images to generate [GPT Image: 1-10]")]
    n: Option<u32>,

    #[arg(long, default_value = "output.png")]
    output: String,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let args = Args::parse();

    let provider = Arc::new(OpenRouterProvider::new(args.api_key));

    let request = ImageGenRequest {
        output_format: None,
        model: args.model.name().to_string(),
        prompt: args.prompt,
        size: args.size,
        aspect_ratio: None,
        quality: args.quality,
        style: args.style,
        n: args.n,
        input_references: Vec::new(),
    };

    eprintln!("Generating image via dedicated API...");
    let mut stream = provider.generate_image(request);
    let mut count = 0u32;

    while let Some(event) = stream.next().await {
        match event {
            Ok(StreamEvent::FileAttachment {
                data, media_type, ..
            }) => {
                count += 1;
                let filename = if count == 1 {
                    args.output.clone()
                } else {
                    let stem = args
                        .output
                        .rsplit_once('.')
                        .map(|(s, _)| s)
                        .unwrap_or(&args.output);
                    let ext = args
                        .output
                        .rsplit_once('.')
                        .map(|(_, e)| e)
                        .unwrap_or("png");
                    format!("{stem}_{count}.{ext}")
                };
                std::fs::write(&filename, &data)?;
                eprintln!("Saved {filename} ({} KB, {media_type})", data.len() / 1024);
            }
            Ok(StreamEvent::Finished(reason)) => {
                eprintln!("Finished: {reason}");
                break;
            }
            Err(e) => return Err(e),
            _ => {}
        }
    }

    if count == 0 {
        eprintln!("No images were generated.");
    }

    Ok(())
}
