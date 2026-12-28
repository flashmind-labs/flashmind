//! List available models from OpenRouter with optional filtering.
//!
//! ```sh
//! cargo run -p flashmind --example list_models -- --api-key YOUR_KEY
//!
//! # Filter by category:
//! cargo run -p flashmind --example list_models -- --api-key YOUR_KEY --category vision
//!
//! # Search by name:
//! cargo run -p flashmind --example list_models -- --api-key YOUR_KEY --query gemini
//!
//! # List dedicated image generation models:
//! cargo run -p flashmind --example list_models -- --api-key YOUR_KEY --image
//!
//! # List dedicated video generation models:
//! cargo run -p flashmind --example list_models -- --api-key YOUR_KEY --video
//! ```

use std::str::FromStr;
use std::sync::Arc;

use clap::Parser;

use flashmind::llm::OpenRouterProvider;
use flashmind::types::{LlmProvider, ModelCategory};

#[derive(Parser)]
#[command(about = "List available OpenRouter models")]
struct Args {
    #[arg(long, env = "OPENROUTER_API_KEY")]
    api_key: String,

    #[arg(
        long,
        help = "Filter by category [chat, reasoning, vision, image_generation, tts, stt, video_generation, video_input]"
    )]
    category: Option<String>,

    #[arg(long, help = "Search models by name or ID (case-insensitive)")]
    query: Option<String>,

    #[arg(long, help = "List dedicated image generation models")]
    image: bool,

    #[arg(long, help = "List dedicated video generation models")]
    video: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let provider = Arc::new(OpenRouterProvider::new(args.api_key));

    let query_lower = args.query.as_deref().map(|q| q.to_lowercase());

    if args.image || args.video {
        if args.image {
            let models = provider.list_image_models().await?;
            let models = models.iter().map(|m| (m.id.as_str(), m.name.as_deref()));
            print_simple_models("image", models, &query_lower);
        }
        if args.video {
            let models = provider.list_video_models().await?;
            let models = models.iter().map(|m| (m.id.as_str(), m.name.as_deref()));
            print_simple_models("video", models, &query_lower);
        }
        return Ok(());
    }

    let category_filter = args
        .category
        .as_deref()
        .map(ModelCategory::from_str)
        .transpose()
        .map_err(|_| {
            anyhow::anyhow!(
                "Unknown category. Valid: chat, reasoning, vision, image_generation, tts, stt, video_generation, video_input"
            )
        })?;

    let models = provider
        .list_models()
        .await
        .ok_or_else(|| anyhow::anyhow!("Failed to fetch models"))?;

    let mut count = 0;
    for model in &models {
        if let Some(cat) = category_filter
            && !model.categories.contains(&cat)
        {
            continue;
        }
        let name = model.name.as_deref().unwrap_or("");
        if !matches_query(&model.id, name, &query_lower) {
            continue;
        }

        let cats: Vec<_> = model.categories.iter().map(|c| c.to_string()).collect();

        let mut meta = Vec::new();
        if let Some(ctx) = model.context_length {
            meta.push(format!("{}k ctx", ctx / 1000));
        }
        if let (Some(inp), Some(out)) = (model.pricing.prompt, model.pricing.completion)
            && (!inp.is_zero() || !out.is_zero())
        {
            meta.push(format!(
                "${:.2}/M in, ${:.2}/M out",
                inp.saturating_mul(1_000_000.into()),
                out.saturating_mul(1_000_000.into()),
            ));
        }

        let meta_str = if meta.is_empty() {
            String::new()
        } else {
            format!("  ({})", meta.join(" | "))
        };

        println!(
            "openrouter:{}  {}  [{}]{}",
            model.id,
            name,
            cats.join(", "),
            meta_str
        );
        count += 1;
    }

    eprintln!("\n{count} models");
    Ok(())
}

fn print_simple_models<'a>(
    label: &str,
    models: impl Iterator<Item = (&'a str, Option<&'a str>)>,
    query: &Option<String>,
) {
    let mut count = 0;
    for (id, name) in models {
        let name = name.unwrap_or("");
        if !matches_query(id, name, query) {
            continue;
        }
        println!("openrouter:{id}  {name}");
        count += 1;
    }
    eprintln!("\n{count} {label} models");
}

fn matches_query(id: &str, name: &str, query: &Option<String>) -> bool {
    query
        .as_ref()
        .is_none_or(|q| id.to_lowercase().contains(q) || name.to_lowercase().contains(q))
}
