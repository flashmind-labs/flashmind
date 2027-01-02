//! Generate GLB assets from text or reference images, then rig and animate them.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, bail};
use async_trait::async_trait;
use flashmind_llm::three_d::{
    AnimationTarget, Motion, MotionMode, MotionRequest, RigBody, RigInput, RigOptions, RigSource,
    ThreeDClient, ThreeDImage, ThreeDInput, ThreeDProvider, ThreeDRequest,
};
use flashmind_types::{
    ApiKey, CompletionRequest, CompletionStream, LlmProvider, Model, ModelCategory, ModelInfo,
    Provider,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::file_ops::resolve_shareable;
use crate::protected::ProtectedPaths;
use crate::{Tool, ToolContext, ToolResult};
use delivery::Delivery;
use paid::{Started, paid_secs, settle};

pub(crate) mod delivery;
pub(crate) mod paid;
#[cfg(test)]
pub(crate) mod test_server;

// Tripo documents version IDs, not a native `latest` alias:
// https://developers.tripo3d.ai/en/docs/models-and-versions
pub(crate) const TRIPO_LATEST: &str = "v3.1-20260211";

/// Listing adapter for 3D services that do not expose a model catalog endpoint.
pub(crate) struct ThreeDModelCatalog(pub ThreeDProvider);

#[async_trait]
impl LlmProvider for ThreeDModelCatalog {
    fn name(&self) -> &str {
        match self.0 {
            ThreeDProvider::Meshy => "meshy",
            ThreeDProvider::Tripo => "tripo",
        }
    }

    fn provider(&self) -> Provider {
        Provider::Custom(self.name().into())
    }

    fn complete(&self, _: CompletionRequest) -> CompletionStream {
        Box::pin(futures_util::stream::once(async {
            Err(anyhow::anyhow!("Use generate_3d for 3D generation"))
        }))
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        let ids: &[&str] = match self.0 {
            // Standard geometry models accepted by the text and image endpoints:
            // https://docs.meshy.ai/en/api/models
            ThreeDProvider::Meshy => &["latest", "meshy-7.5", "meshy-7.1", "meshy-6-lite"],
            ThreeDProvider::Tripo => &["latest", TRIPO_LATEST, "v3.0-20250812", "v2.5-20250123"],
        };
        Some(
            ids.iter()
                .map(|id| ModelInfo {
                    video: Default::default(),
                    id: (*id).into(),
                    name: Some(
                        if matches!(self.0, ThreeDProvider::Tripo) && *id == "latest" {
                            format!("Latest H series ({TRIPO_LATEST})")
                        } else {
                            (*id).into()
                        },
                    ),
                    categories: vec![ModelCategory::ThreeD],
                    created_at: None,
                    context_length: None,
                    max_completion_tokens: None,
                    capabilities: Default::default(),
                    pricing: Default::default(),
                    image: Default::default(),
                })
                .collect(),
        )
    }
}

/// A client for the configured Meshy key; `None` without one.
pub(crate) fn meshy_client(
    keys: impl Fn(ApiKey) -> Option<String>,
) -> anyhow::Result<Option<ThreeDClient>> {
    keys(ApiKey::Meshy)
        .filter(|key| !key.trim().is_empty())
        .map(|key| ThreeDClient::new(ThreeDProvider::Meshy, key))
        .transpose()
}

#[derive(Deserialize)]
struct GenerateThreeDArgs {
    prompt: Option<String>,
    #[serde(default)]
    images: Vec<String>,
    model: Option<Model>,
    #[serde(default)]
    texture: bool,
    polycount: Option<u64>,
    #[serde(flatten)]
    extra_args: Map<String, Value>,
}

/// Text or image to GLB generation with explicitly configured clients.
pub struct GenerateThreeDTool {
    clients: Vec<(Model, ThreeDClient)>,
    delivery: Delivery,
    /// Files it must not upload.
    protected: Arc<ProtectedPaths>,
}

impl GenerateThreeDTool {
    pub(crate) fn meshy(
        client: ThreeDClient,
        delivery: Delivery,
        protected: Arc<ProtectedPaths>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            clients: vec![("meshy:latest".parse()?, client)],
            delivery,
            protected,
        })
    }

    /// Configure Meshy and Tripo from supplied keys, preferring Meshy by default.
    pub fn from_keys(
        keys: impl Fn(ApiKey) -> Option<String>,
        output_dir: PathBuf,
        protected: Arc<ProtectedPaths>,
    ) -> anyhow::Result<Option<Self>> {
        let mut clients = Vec::new();
        for (kind, provider, default) in [
            (ApiKey::Meshy, ThreeDProvider::Meshy, "meshy:latest"),
            (ApiKey::Tripo, ThreeDProvider::Tripo, "tripo:v3.1-20260211"),
        ] {
            if let Some(key) = keys(kind).filter(|key| !key.trim().is_empty()) {
                clients.push((default.parse()?, ThreeDClient::new(provider, key)?));
            }
        }
        Ok((!clients.is_empty()).then_some(Self {
            clients,
            delivery: Delivery::linked(output_dir),
            protected,
        }))
    }

    fn request(&self, ctx: &ToolContext<'_>) -> anyhow::Result<(&ThreeDClient, ThreeDRequest)> {
        let args: GenerateThreeDArgs = ctx.parse_args(self.name())?;
        let model = args
            .model
            .as_ref()
            .or_else(|| self.clients.first().map(|(model, _)| model))
            .context("No 3D provider configured")?;
        let client = self
            .clients
            .iter()
            .find(|(default, _)| default.provider == model.provider)
            .map(|(_, client)| client)
            .context("3D provider is unsupported or has no configured API key")?;
        let input = match (args.prompt, args.images.is_empty()) {
            (Some(prompt), true) if !prompt.trim().is_empty() => ThreeDInput::Text(prompt),
            (None, false) if args.images.len() <= 4 => ThreeDInput::Images(
                args.images
                    .iter()
                    .map(|image| {
                        locate(
                            image,
                            &self.protected,
                            ctx.working_dir,
                            ThreeDImage::Url,
                            ThreeDImage::File,
                        )
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?,
            ),
            _ => bail!("provide either a nonempty prompt or between one and four images"),
        };
        let mut model = model.clone();
        if model.provider == Provider::Custom("tripo".into()) && model.name() == "latest" {
            model.model.name = TRIPO_LATEST.into();
            model.model.real_name = None;
        }
        let mut request = ThreeDRequest {
            model,
            input,
            texture: args.texture,
            extra_args: args.extra_args,
        };
        if let Some(polycount) = args.polycount {
            request = request.with_polycount(polycount)?;
        }
        Ok((client, request))
    }
}

#[async_trait]
impl Tool for GenerateThreeDTool {
    fn name(&self) -> &str {
        "generate_3d"
    }

    fn description(&self) -> &str {
        if !self.delivery.links {
            return "Generate a GLB 3D model of one object or character from text, or from one to four pictures of it, with Meshy. It invents the shape, so never use it for real data or an exact part. Set polycount for fewer faces and a smaller file. For a character to rig, ask for one figure and pass pose_mode a-pose or t-pose. Other arguments pass through to Meshy, such as topology, geometry_resolution or add_low_poly.";
        }
        "Generate a GLB 3D model of one object or character from text or one to four reference images of it, with Meshy or Tripo. It invents the shape, so never use it for real data or an exact part. Tripo images use front, left, back, right order. Set polycount to request fewer faces for smaller files and faster loading (Meshy uses an approximate target). For a character to rig, ask for one figure and pass pose_mode a-pose or t-pose. Other arguments pass through to the provider, such as topology or geometry_resolution; command fields cannot be overridden."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "minLength": 1, "description": "Text description, mutually exclusive with images"},
                "images": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "string"}, "description": "HTTP(S) URLs or local paths relative to the working directory"},
                "model": {"type": "string", "description": "meshy:model or tripo:model. Defaults to meshy:latest, then tripo:v3.1-20260211, according to configured keys. Use list_models with category 3d to discover models. tripo:latest maps to the latest known H series version"},
                "texture": {"type": "boolean", "default": false, "description": "Generate textures. With Meshy, 30 credits with and 20 without"},
                "polycount": {"type": "integer", "minimum": 1, "description": "Maximum faces (triangles, or quads with quad topology). A lower count gives a smaller file that loads faster; it does not lower the credits charged. Ranges: Meshy 100 to 300000, an approximate target (meshy-t2 up to 15000, meshy-t2.5 up to 30000); Tripo v3.1 up to 1500000, v3.0 up to 1000000, v2.5 up to 500000, 500 to 20000 with smart_low_poly, P1 50 to 20000, P2 48 to 50000. Out-of-range values and conflicting options are rejected with the valid range"}
            },
            "additionalProperties": true,
            "oneOf": [
                {"required": ["prompt"], "not": {"required": ["images"]}},
                {"required": ["images"], "not": {"required": ["prompt"]}}
            ]
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(paid_secs(1))
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let (client, request) = self.request(&ctx)?;
        let low_poly = request.extra_args.get("add_low_poly") == Some(&json!(true));
        let started = Started::new();
        let work = client.generate_with_usage(request, |id| started.add(&ctx, id));
        let made = settle(&ctx, client, &started, work).await?;
        if low_poly && let Some(id) = started.last() {
            let task = client.meshy_finish(&id, |_| {}).await?;
            return self
                .delivery
                .report(&ctx, client, &started, "model", &[], &task)
                .await;
        }
        self.delivery.save(&ctx, client, &started, &made).await
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RigThreeDArgs {
    glb: Option<String>,
    input_task_id: Option<String>,
    #[serde(default)]
    remesh: bool,
    height_meters: Option<f64>,
    #[serde(default)]
    body: RigBody,
}

/// The character's height when the call names none: a person's, and an animal's own.
fn usual_height(body: RigBody) -> Option<f64> {
    match body {
        RigBody::Biped => Some(1.7),
        RigBody::Quadruped => None,
    }
}

fn character(
    glb: Option<&str>,
    task: Option<String>,
    protected: &ProtectedPaths,
    ctx: &ToolContext<'_>,
) -> anyhow::Result<RigSource> {
    match (glb, task) {
        (Some(glb), None) => Ok(RigSource::Model(locate(
            glb,
            protected,
            ctx.working_dir,
            RigInput::Url,
            RigInput::File,
        )?)),
        (None, Some(id)) => Ok(RigSource::Task(id)),
        _ => bail!("provide exactly one of glb or input_task_id"),
    }
}

/// Rigging of a textured humanoid GLB with Meshy.
pub struct RigThreeDTool {
    client: ThreeDClient,
    delivery: Delivery,
    /// Files it must not upload.
    protected: Arc<ProtectedPaths>,
}

impl RigThreeDTool {
    pub(crate) fn new(
        client: ThreeDClient,
        delivery: Delivery,
        protected: Arc<ProtectedPaths>,
    ) -> Self {
        Self {
            client,
            delivery,
            protected,
        }
    }

    /// Configure Meshy from the supplied keys; `None` without a Meshy key.
    pub fn from_keys(
        keys: impl Fn(ApiKey) -> Option<String>,
        output_dir: PathBuf,
        protected: Arc<ProtectedPaths>,
    ) -> anyhow::Result<Option<Self>> {
        Ok(meshy_client(keys)?
            .map(|client| Self::new(client, Delivery::linked(output_dir), protected)))
    }
}

#[async_trait]
impl Tool for RigThreeDTool {
    fn name(&self) -> &str {
        "rig_3d"
    }

    fn description(&self) -> &str {
        "Give a 3D character a skeleton with Meshy (5 credits) so animate_3d can move it: one whole textured figure that faces forward with its limbs apart, on two legs or four. Give it as input_task_id (the Meshy task that made it) or glb. Meshy rigs up to 380,000 triangles; remesh first when it has more (5 credits). The result's task ID is the rig_task_id for animate_3d, for 3 days."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "glb": {"type": "string", "minLength": 1, "description": "The GLB to rig: an HTTP(S) URL, or a local path relative to the working directory (up to 100 MB). Use this or input_task_id"},
                "input_task_id": {"type": "string", "minLength": 1, "description": "ID of the succeeded Meshy task that made the model. Use this or glb"},
                "body": {"type": "string", "enum": ["biped", "quadruped"], "default": "biped", "description": "A humanoid, or an animal on four legs"},
                "remesh": {"type": "boolean", "default": false, "description": "Remesh to about 300,000 triangles before rigging"},
                "height_meters": {"type": "number", "exclusiveMinimum": 0, "description": "The character's height in meters. Default: 1.7 for a biped, its own size for a quadruped"}
            },
            "additionalProperties": false
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(paid_secs(2))
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: RigThreeDArgs = ctx.parse_args(self.name())?;
        let input = character(
            args.glb.as_deref(),
            args.input_task_id,
            &self.protected,
            &ctx,
        )?;
        let options = RigOptions {
            remesh: args.remesh,
            height_meters: args.height_meters.or(usual_height(args.body)),
            body: args.body,
        };

        // Remeshing starts first, so the rigging task is the newest one.
        let started = Started::new();
        let work = self
            .client
            .rig_model(input, options, |id| started.add(&ctx, id));
        let rigged = settle(&ctx, &self.client, &started, work).await?;
        self.delivery
            .save(&ctx, &self.client, &started, &rigged)
            .await
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AnimateThreeDArgs {
    glb: Option<String>,
    rig_task_id: Option<String>,
    prompt: Option<String>,
    action_ids: Option<Vec<u32>>,
    #[serde(default = "default_duration")]
    duration_seconds: f64,
    #[serde(default)]
    quality: MotionMode,
    #[serde(default)]
    remesh: bool,
    height_meters: Option<f64>,
}

fn default_duration() -> f64 {
    4.0
}

/// Text-to-motion animation of a textured humanoid GLB with Meshy.
pub struct AnimateThreeDTool {
    client: ThreeDClient,
    delivery: Delivery,
    /// Files it must not upload.
    protected: Arc<ProtectedPaths>,
}

impl AnimateThreeDTool {
    pub(crate) fn new(
        client: ThreeDClient,
        delivery: Delivery,
        protected: Arc<ProtectedPaths>,
    ) -> Self {
        Self {
            client,
            delivery,
            protected,
        }
    }

    /// Configure Meshy from the supplied keys; `None` without a Meshy key.
    pub fn from_keys(
        keys: impl Fn(ApiKey) -> Option<String>,
        output_dir: PathBuf,
        protected: Arc<ProtectedPaths>,
    ) -> anyhow::Result<Option<Self>> {
        Ok(meshy_client(keys)?
            .map(|client| Self::new(client, Delivery::linked(output_dir), protected)))
    }
}

#[async_trait]
impl Tool for AnimateThreeDTool {
    fn name(&self) -> &str {
        "animate_3d"
    }

    fn description(&self) -> &str {
        "Animate a humanoid with Meshy and return the animated GLB. Give the character as glb (an unrigged textured humanoid, which is rigged first) or rig_task_id (a finished rig, such as the one rig_3d reports; saves the rigging credits). An animal needs rig_3d first and action_ids. Give the motion as prompt (text to motion, 10 credits prime or 3 swift, and 3 to apply it) or action_ids (1 to 10 preset actions from animation_library_3d, 3 credits each, merged as separate clips)."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "glb": {"type": "string", "minLength": 1, "description": "An unrigged textured humanoid GLB: an HTTP(S) URL, or a local path relative to the working directory (up to 100 MB). Use this or rig_task_id."},
                "rig_task_id": {"type": "string", "minLength": 1, "description": "ID of a succeeded Meshy rigging task. Use this or glb."},
                "prompt": {"type": "string", "minLength": 1, "maxLength": 400, "description": "The motion to generate, such as 'a casual walk with a slight wave'. Use this or action_ids. The rig must be a biped."},
                "action_ids": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1, "maxItems": 10, "uniqueItems": true, "description": "Preset animation action IDs from animation_library_3d. Use this or prompt."},
                "duration_seconds": {"type": "number", "minimum": 2, "maximum": 10, "multipleOf": 0.5, "default": 4, "description": "Clip length in seconds (prompt only)"},
                "quality": {"type": "string", "enum": ["prime", "swift"], "default": "prime", "description": "prime is higher quality; swift is faster and cheaper (prompt only)"},
                "remesh": {"type": "boolean", "default": false, "description": "Remesh to about 300,000 triangles before rigging (glb only)"},
                "height_meters": {"type": "number", "exclusiveMinimum": 0, "default": 1.7, "description": "The character's height in meters (glb only)"}
            },
            "additionalProperties": false
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(paid_secs(4))
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: AnimateThreeDArgs = ctx.parse_args(self.name())?;
        let target = match (args.glb, args.rig_task_id) {
            (Some(glb), None) => AnimationTarget::Model {
                input: locate(
                    &glb,
                    &self.protected,
                    ctx.working_dir,
                    RigInput::Url,
                    RigInput::File,
                )?,
                remesh: args.remesh,
                height_meters: args.height_meters.unwrap_or(1.7),
            },
            (None, Some(rig_task_id)) => AnimationTarget::Rigged { rig_task_id },
            _ => bail!("provide exactly one of glb or rig_task_id"),
        };
        let motion = match (&args.prompt, args.action_ids) {
            (Some(prompt), None) => Motion::Text(MotionRequest {
                prompt,
                duration_seconds: args.duration_seconds,
                mode: args.quality,
            }),
            (None, Some(ids)) => Motion::Presets(ids),
            _ => bail!("provide exactly one of prompt or action_ids"),
        };

        let started = Started::new();
        let work = self
            .client
            .animate(target, motion, |id| started.add(&ctx, id));
        let animated = settle(&ctx, &self.client, &started, work).await?;
        self.delivery
            .save(&ctx, &self.client, &started, &animated)
            .await
    }
}

/// An HTTP(S) URL, or a path relative to the working directory.
fn locate<T>(
    value: &str,
    protected: &ProtectedPaths,
    working_dir: Option<&PathBuf>,
    url: impl FnOnce(Url) -> T,
    file: impl FnOnce(PathBuf) -> T,
) -> anyhow::Result<T> {
    match Url::parse(value) {
        Ok(parsed) if matches!(parsed.scheme(), "http" | "https") => Ok(url(parsed)),
        Ok(_) => bail!("URL must use HTTP or HTTPS"),
        Err(url::ParseError::RelativeUrlWithoutBase) => {
            Ok(file(resolve_shareable(protected, value, working_dir)?))
        }
        Err(error) => Err(error).context("invalid URL"),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::test_server::{answer, listen, serve};
    use super::*;
    use flashmind_types::Provider;
    use tokio_util::sync::CancellationToken;

    fn guard() -> Arc<ProtectedPaths> {
        Arc::new(ProtectedPaths::new(Path::new("/")))
    }

    #[tokio::test]
    async fn local_inputs_may_be_ignored_but_not_secret() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(".gitignore"), "*.glb\nsecrets/\n").unwrap();
        std::fs::create_dir(dir.path().join("secrets")).unwrap();
        std::fs::write(dir.path().join("hero.glb"), "glTF").unwrap();
        std::fs::write(dir.path().join("secrets/hero.glb"), "glTF").unwrap();
        let working_dir = dir.path().to_path_buf();
        let find = |path: &str| {
            locate(
                path,
                &guard(),
                Some(&working_dir),
                RigInput::Url,
                RigInput::File,
            )
        };
        assert!(
            matches!(find("hero.glb"), Ok(RigInput::File(path)) if path == working_dir.join("hero.glb"))
        );
        let error = find("secrets/hero.glb").err().unwrap().to_string();
        assert!(error.contains("protected"), "{error}");
    }

    #[test]
    fn polycount_and_unknown_arguments_reach_the_request() {
        let tool =
            GenerateThreeDTool::from_keys(|_| Some("example-key".into()), PathBuf::new(), guard())
                .unwrap()
                .unwrap();
        let cancel = CancellationToken::new();
        for (model, field) in [
            ("meshy:latest", "target_polycount"),
            ("tripo:latest", "face_limit"),
        ] {
            let ctx = ToolContext::new(
                "call",
                json!({
                    "prompt": "chair", "model": model, "texture": false,
                    "polycount": 5000, "symmetry_mode": "auto",
                    "future_option": {"enabled": true}
                }),
                None,
                &cancel,
            );
            let (_, request) = tool.request(&ctx).unwrap();
            assert_eq!(request.extra_args[field], 5000);
            assert_eq!(request.extra_args["symmetry_mode"], "auto");
            assert_eq!(
                request.extra_args["future_option"],
                json!({"enabled": true})
            );
            for key in ["prompt", "images", "model", "texture", "polycount"] {
                assert!(!request.extra_args.contains_key(key));
            }
        }
        let ctx = ToolContext::new(
            "call",
            json!({"prompt": "chair", "should_remesh": true, "target_polycount": 5000, "topology": "quad"}),
            None,
            &cancel,
        );
        let (_, request) = tool.request(&ctx).unwrap();
        assert_eq!(
            request.extra_args,
            serde_json::from_value::<Map<String, Value>>(
                json!({"should_remesh": true, "target_polycount": 5000, "topology": "quad"})
            )
            .unwrap()
        );
        for polycount in [
            json!(-1),
            json!(0),
            json!(1.5),
            json!("5000"),
            json!(300001),
        ] {
            let ctx = ToolContext::new(
                "call",
                json!({"prompt": "chair", "polycount": polycount}),
                None,
                &cancel,
            );
            assert!(tool.request(&ctx).is_err());
        }
    }

    #[test]
    fn every_schema_property_reaches_text_or_image_requests() {
        let tool =
            GenerateThreeDTool::from_keys(|_| Some("example-key".into()), PathBuf::new(), guard())
                .unwrap()
                .unwrap();
        let cancel = CancellationToken::new();
        let mut exercised = std::collections::BTreeSet::new();
        for input in [
            json!({"prompt": "chair"}),
            json!({"images": ["https://example.com/reference.png"]}),
        ] {
            let mut args = input;
            args["model"] = json!("meshy:meshy-6");
            args["texture"] = json!(true);
            args["polycount"] = json!(5000);
            exercised.extend(args.as_object().unwrap().keys().cloned());
            args["symmetry_mode"] = json!("auto");
            let (_, request) = tool
                .request(&ToolContext::new("call", args, None, &cancel))
                .unwrap();
            assert_eq!(request.model.name(), "meshy-6");
            assert!(request.texture);
            assert_eq!(request.extra_args["target_polycount"], 5000);
            assert_eq!(request.extra_args["symmetry_mode"], "auto");
            match request.input {
                ThreeDInput::Text(prompt) => assert_eq!(prompt, "chair"),
                ThreeDInput::Images(images) => {
                    assert_eq!(images.len(), 1);
                    assert!(
                        matches!(&images[0], ThreeDImage::Url(url) if url.as_str() == "https://example.com/reference.png")
                    );
                }
            }
        }
        let schema = tool.parameters();
        assert_eq!(schema["additionalProperties"], true);
        assert_eq!(
            exercised,
            schema["properties"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect()
        );
    }

    #[tokio::test]
    async fn validates_inputs_and_cancellation_without_context_provider() {
        let dir = tempfile::tempdir().unwrap();
        let working_dir = dir.path().to_path_buf();
        let tool = GenerateThreeDTool::from_keys(
            |key| (key == ApiKey::Meshy).then(|| "fake-key".into()),
            working_dir.clone(),
            guard(),
        )
        .unwrap()
        .unwrap();
        let cancel = CancellationToken::new();
        for args in [
            json!({}),
            json!({"prompt": " "}),
            json!({"images": []}),
            json!({"prompt": "chair", "images": ["a.png"]}),
            json!({"images": ["file:///image.png"]}),
            json!({"prompt": "chair", "model": "tripo:example"}),
        ] {
            assert!(
                tool.execute(ToolContext::new("call", args, Some(&working_dir), &cancel))
                    .await
                    .is_err()
            );
        }
        let ctx = ToolContext::new(
            "call",
            json!({"images": ["reference.png"]}),
            Some(&working_dir),
            &cancel,
        );
        let (_, request) = tool.request(&ctx).unwrap();
        assert!(
            matches!(request.input, ThreeDInput::Images(images) if matches!(&images[0], ThreeDImage::File(path) if path == &working_dir.join("reference.png")))
        );
        cancel.cancel();
        let error = tool
            .execute(ToolContext::new(
                "call",
                json!({"prompt": "chair"}),
                Some(&working_dir),
                &cancel,
            ))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "Stopped before anything was sent");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[tokio::test]
    async fn provider_dispatch_and_failed_download_leave_no_partial_file() {
        for (provider, model, responses) in [
            (
                ThreeDProvider::Meshy,
                "meshy:latest",
                [
                    json!({"id": "task"}),
                    json!({"status": "SUCCEEDED", "output": {"model_urls": {"glb": "http://example.com/model.glb"}}}),
                ],
            ),
            (
                ThreeDProvider::Tripo,
                "tripo:v3.1-20260211",
                [
                    json!({"code": 0, "data": {"task_id": "task"}}),
                    json!({"code": 0, "data": {"status": "success", "output": {"model_url": "http://example.com/model.glb"}}}),
                ],
            ),
        ] {
            let (client, listener) = listen(provider).await;
            let dir = tempfile::tempdir().unwrap();
            let working_dir = dir.path().to_path_buf();
            let tool = GenerateThreeDTool {
                clients: vec![(model.parse().unwrap(), client)],
                delivery: Delivery::linked("output".into()),
                protected: guard(),
            };
            let server = serve(
                &listener,
                responses.into_iter().map(|reply| ("", reply)).collect(),
            );
            let cancel = CancellationToken::new();
            let (result, requests) = tokio::join!(
                tool.execute(ToolContext::new(
                    "call",
                    json!({"prompt": "chair", "polycount": 5000, "symmetry_mode": "auto"}),
                    Some(&working_dir),
                    &cancel
                )),
                server,
            );
            for request in &requests {
                let head = request.head.to_lowercase();
                assert!(head.contains("authorization: bearer fake-key"));
            }
            let body = &requests[0].body;
            assert_eq!(body["prompt"], "chair");
            assert_eq!(body["symmetry_mode"], "auto");
            assert!(body.get("polycount").is_none());
            let model_field = match provider {
                ThreeDProvider::Meshy => {
                    assert_eq!(body["target_polycount"], 5000);
                    assert_eq!(body["should_remesh"], true);
                    assert_eq!(body["topology"], "triangle");
                    "ai_model"
                }
                ThreeDProvider::Tripo => {
                    assert_eq!(body["face_limit"], 5000);
                    "model"
                }
            };
            assert_eq!(body[model_field], model.split_once(':').unwrap().1);
            let error = format!("{:#}", result.unwrap_err());
            assert!(error.contains("3D asset URL must use HTTPS"), "{error}");
            let meshy = matches!(provider, ThreeDProvider::Meshy);
            assert_eq!(error.contains("fetch_3d with task_id task"), meshy);
            assert_eq!(
                std::fs::read_dir(dir.path().join("output"))
                    .unwrap()
                    .count(),
                0
            );
        }
    }

    #[tokio::test]
    async fn unknown_model_reaches_provider_and_preserves_its_error() {
        for (provider, id, model_field) in [
            (ThreeDProvider::Meshy, "meshy:future-model", "ai_model"),
            (ThreeDProvider::Tripo, "tripo:future-model", "model"),
            (ThreeDProvider::Tripo, "tripo:latest", "model"),
        ] {
            let (client, listener) = listen(provider).await;
            let tool = GenerateThreeDTool {
                clients: vec![(id.parse().unwrap(), client)],
                delivery: Delivery::linked(PathBuf::new()),
                protected: guard(),
            };
            let server = answer(&listener, "400 Bad Request", "unknown model from provider");
            let cancel = CancellationToken::new();
            let (result, request) = tokio::join!(
                tool.execute(ToolContext::new(
                    "call",
                    json!({"prompt": "chair", "model": id}),
                    None,
                    &cancel,
                )),
                server
            );
            let expected = if id == "tripo:latest" {
                TRIPO_LATEST
            } else {
                "future-model"
            };
            assert_eq!(request.body[model_field], expected);
            let error = result.unwrap_err().to_string();
            assert!(error.contains("unknown model from provider"), "{error}");
        }
    }

    #[test]
    fn model_ids_are_free_strings_and_only_tripo_latest_is_mapped() {
        let tool =
            GenerateThreeDTool::from_keys(|_| Some("fake-key".into()), PathBuf::new(), guard())
                .unwrap()
                .unwrap();
        let cancel = CancellationToken::new();
        assert!(
            tool.parameters()["properties"]["model"]
                .get("enum")
                .is_none()
        );
        for (id, expected) in [
            ("meshy:future-version", "future-version"),
            ("tripo:future-version", "future-version"),
            ("meshy:latest", "latest"),
            ("tripo:latest", TRIPO_LATEST),
        ] {
            let ctx = ToolContext::new(
                "call",
                json!({"prompt": "chair", "model": id}),
                None,
                &cancel,
            );
            let (_, request) = tool.request(&ctx).unwrap();
            assert_eq!(request.model.name(), expected);
        }
    }

    #[tokio::test]
    async fn rig_sends_the_local_glb_to_meshy_and_leaves_no_partial_file() {
        use base64::{Engine, engine::general_purpose::STANDARD};

        let (client, listener) = listen(ThreeDProvider::Meshy).await;
        let dir = tempfile::tempdir().unwrap();
        let working_dir = dir.path().to_path_buf();
        std::fs::write(working_dir.join("hero.glb"), b"glTF").unwrap();
        let tool = RigThreeDTool {
            client,
            delivery: Delivery::linked("output".into()),
            protected: guard(),
        };
        let server = serve(
            &listener,
            vec![
                ("POST /openapi/v2/rigging ", json!({"id": "task"})),
                (
                    "GET /openapi/v2/tasks/task ",
                    json!({"status": "SUCCEEDED", "output": {"rigged_character_glb_url": "http://example.com/rigged.glb"}}),
                ),
            ],
        );
        let cancel = CancellationToken::new();
        let (result, requests) = tokio::join!(
            tool.execute(ToolContext::new(
                "call",
                json!({"glb": "hero.glb", "height_meters": 1.2}),
                Some(&working_dir),
                &cancel,
            )),
            server,
        );

        assert_eq!(
            requests[0].body,
            json!({
                "model_url": format!("data:model/gltf-binary;base64,{}", STANDARD.encode(b"glTF")),
                "animation_type": "biped",
                "height_meters": 1.2
            })
        );
        let error = format!("{:#}", result.unwrap_err());
        assert!(error.contains("3D asset URL must use HTTPS"), "{error}");
        assert_eq!(
            std::fs::read_dir(working_dir.join("output"))
                .unwrap()
                .count(),
            0
        );
    }

    #[tokio::test]
    async fn rig_needs_meshy_and_rejects_bad_arguments() {
        assert!(
            RigThreeDTool::from_keys(
                |key| (key == ApiKey::Tripo).then(|| "fake-key".into()),
                PathBuf::new(),
                guard(),
            )
            .unwrap()
            .is_none()
        );
        let tool = RigThreeDTool::from_keys(|_| Some("fake-key".into()), PathBuf::new(), guard())
            .unwrap()
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let working_dir = dir.path().to_path_buf();
        let cancel = CancellationToken::new();
        for args in [
            json!({}),
            json!({"glb": "file:///hero.glb"}),
            json!({"glb": "hero.glb", "texture": true}),
            json!({"glb": "missing.glb"}),
            json!({"glb": "https://example.com/hero.glb", "height_meters": 0}),
        ] {
            assert!(
                tool.execute(ToolContext::new("call", args, Some(&working_dir), &cancel))
                    .await
                    .is_err()
            );
        }
        assert_eq!(tool.parameters()["additionalProperties"], false);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn schema_exposes_text_or_images_and_both_defaults() {
        let tool =
            GenerateThreeDTool::from_keys(|_| Some("fake-key".into()), PathBuf::new(), guard())
                .unwrap()
                .unwrap();
        assert_eq!(tool.name(), "generate_3d");
        assert_eq!(tool.parameters()["properties"]["images"]["maxItems"], 4);
        assert_eq!(tool.parameters()["oneOf"].as_array().unwrap().len(), 2);
        assert_eq!(tool.clients[0].0.provider, Provider::Custom("meshy".into()));
    }

    #[tokio::test]
    async fn animate_needs_one_character_and_one_motion() {
        let tool =
            AnimateThreeDTool::from_keys(|_| Some("fake-key".into()), PathBuf::new(), guard())
                .unwrap()
                .unwrap();
        let cancel = CancellationToken::new();
        for args in [
            json!({"prompt": "wave"}),
            json!({"glb": "a.glb", "rig_task_id": "r", "prompt": "wave"}),
            json!({"rig_task_id": "r"}),
            json!({"rig_task_id": "r", "prompt": "wave", "action_ids": [1]}),
            json!({"rig_task_id": "r", "action_ids": [1, 1]}),
        ] {
            let ctx = ToolContext::new("call", args.clone(), None, &cancel);
            assert!(tool.execute(ctx).await.is_err(), "{args}");
        }
    }
}
