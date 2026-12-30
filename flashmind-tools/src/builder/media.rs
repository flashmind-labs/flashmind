//! Explicit-key media registration. Provider defaults follow the tool examples.

use std::collections::HashMap;
use std::path::Path;

use flashmind_llm::elevenlabs::ElevenLabsProvider;
use flashmind_llm::image_edit::{ImageEditBackend, ImageEditProvider};
use flashmind_llm::{BflProvider, OpenAiProvider};
use flashmind_types::model::AliasedModel;
use flashmind_types::{ApiKey, LlmProvider, Provider};

use super::*;
use crate::three_d::{AnimateThreeDTool, GenerateThreeDTool, RigThreeDTool, ThreeDModelCatalog};

fn model(provider: Provider, name: &str) -> Model {
    Model {
        provider,
        model: AliasedModel {
            name: name.into(),
            real_name: None,
        },
    }
}

pub(super) fn register(
    mut builder: ToolBuilder,
    keys: impl Fn(ApiKey) -> Option<String>,
    output_dir: PathBuf,
) -> ToolBuilder {
    if builder.offline {
        return builder;
    }
    // Snapshot once so every tool sees the same keys, including decision and 3D.
    let keys: HashMap<_, _> = [
        ApiKey::OpenRouter,
        ApiKey::OpenAi,
        ApiKey::Mistral,
        ApiKey::Nvidia,
        ApiKey::Zai,
        ApiKey::MiniMax,
        ApiKey::MiniMaxTokenPlan,
        ApiKey::Alibaba,
        ApiKey::Venice,
        ApiKey::Gemini,
        ApiKey::Fal,
        ApiKey::Runway,
        ApiKey::Kling,
        ApiKey::Bfl,
        ApiKey::ElevenLabs,
        ApiKey::Meshy,
        ApiKey::Tripo,
        ApiKey::Subq,
        ApiKey::Xai,
    ]
    .into_iter()
    .filter_map(|kind| {
        keys(kind)
            .filter(|key| !key.trim().is_empty())
            .map(|key| (kind, key))
    })
    .collect();
    let mut providers = HashMap::new();
    for (kind, provider) in [
        (ApiKey::OpenRouter, Provider::OpenRouter),
        (ApiKey::OpenAi, Provider::OpenAi),
        (ApiKey::Mistral, Provider::Mistral),
        (ApiKey::Nvidia, Provider::Custom("nvidia".into())),
        (ApiKey::Zai, Provider::Custom("zai".into())),
        (ApiKey::MiniMax, Provider::Custom("minimax".into())),
        (
            ApiKey::MiniMaxTokenPlan,
            Provider::Custom("minimax-token-plan".into()),
        ),
        (ApiKey::Alibaba, Provider::Custom("alibaba".into())),
        (ApiKey::Venice, Provider::Custom("venice".into())),
        (ApiKey::Gemini, Provider::Custom("google".into())),
        (ApiKey::Fal, Provider::Custom("fal".into())),
        (ApiKey::Runway, Provider::Custom("runway".into())),
        (ApiKey::Kling, Provider::Custom("kling".into())),
        (ApiKey::Bfl, Provider::Custom("bfl".into())),
        (ApiKey::ElevenLabs, Provider::Custom("elevenlabs".into())),
        (ApiKey::Xai, Provider::Custom("xai".into())),
    ] {
        let Some(key) = keys.get(&kind) else { continue };
        let created: anyhow::Result<Arc<dyn LlmProvider>> = match kind {
            ApiKey::Gemini | ApiKey::Fal => ImageEditProvider::new(
                if kind == ApiKey::Gemini {
                    ImageEditBackend::Google
                } else {
                    ImageEditBackend::Fal
                },
                key.clone(),
                None,
                Default::default(),
            )
            .map(|p| Arc::new(p) as Arc<dyn LlmProvider>),
            ApiKey::Nvidia => OpenAiProvider::builder("https://integrate.api.nvidia.com/v1")
                .provider(provider.clone())
                .profile(flashmind_llm::OpenAiCompatProfile::Nvidia)
                .api_key(key.clone())
                .build()
                .map(|p| Arc::new(p) as Arc<dyn LlmProvider>),
            ApiKey::Zai => OpenAiProvider::builder("https://api.z.ai/api/paas/v4")
                .provider(provider.clone())
                .api_key(key.clone())
                .build()
                .map(|p| Arc::new(p) as Arc<dyn LlmProvider>),
            ApiKey::MiniMax | ApiKey::MiniMaxTokenPlan => {
                OpenAiProvider::builder("https://api.minimax.io/v1")
                    .profile(flashmind_llm::OpenAiCompatProfile::MiniMax)
                    .provider(provider.clone())
                    .api_key(key.clone())
                    .build()
                    .map(|p| Arc::new(p) as Arc<dyn LlmProvider>)
            }
            ApiKey::Alibaba => {
                OpenAiProvider::builder(flashmind_llm::alibaba::DEFAULT_DASHSCOPE_URL)
                    .name("alibaba")
                    .provider(provider.clone())
                    .profile(flashmind_llm::OpenAiCompatProfile::Alibaba)
                    .api_key(key.clone())
                    .build()
                    .map(|p| Arc::new(p) as Arc<dyn LlmProvider>)
            }
            ApiKey::Venice => OpenAiProvider::builder("https://api.venice.ai/api/v1")
                .provider(provider.clone())
                .api_key(key.clone())
                .build()
                .map(|p| Arc::new(p) as Arc<dyn LlmProvider>),
            ApiKey::Kling => {
                flashmind_llm::KlingProvider::new(key.clone(), None, Default::default())
                    .map(|p| Arc::new(p) as Arc<dyn LlmProvider>)
            }
            ApiKey::Bfl => {
                BflProvider::new(key.clone()).map(|p| Arc::new(p) as Arc<dyn LlmProvider>)
            }
            ApiKey::ElevenLabs => {
                ElevenLabsProvider::new(key.clone()).map(|p| Arc::new(p) as Arc<dyn LlmProvider>)
            }
            // Explicit endpoint avoids application routing or environment configuration.
            ApiKey::OpenAi => OpenAiProvider::builder("https://api.openai.com/v1")
                .api_key(key.clone())
                .build()
                .map(|p| Arc::new(p) as Arc<dyn LlmProvider>),
            _ => flashmind_llm::create_provider(provider.clone(), Some(key)),
        };
        match created {
            Ok(client) => {
                providers.insert(provider, client);
            }
            Err(error) => tracing::warn!(%error, %kind, "Could not initialize media provider"),
        }
    }
    for (kind, provider) in [
        (ApiKey::Meshy, flashmind_llm::three_d::ThreeDProvider::Meshy),
        (ApiKey::Tripo, flashmind_llm::three_d::ThreeDProvider::Tripo),
    ] {
        if keys.contains_key(&kind) {
            let catalog = ThreeDModelCatalog(provider);
            providers.insert(catalog.provider(), Arc::new(catalog));
        }
    }
    builder.providers = Arc::new(providers);
    let providers = Arc::clone(&builder.providers);
    register_provider_tools(&mut builder, providers, &output_dir);
    if !builder.providers.is_empty() {
        builder = builder.models();
    }
    register_extra(builder, |kind| keys.get(&kind).cloned(), output_dir)
}

pub(super) fn register_extra(
    mut builder: ToolBuilder,
    keys: impl Fn(ApiKey) -> Option<String>,
    output_dir: PathBuf,
) -> ToolBuilder {
    if builder.offline {
        return builder;
    }
    match GenerateThreeDTool::from_keys(&keys, output_dir.clone(), builder.protected.clone()) {
        Ok(Some(tool)) => builder.registry.register(Arc::new(tool)),
        Ok(None) => {}
        Err(error) => tracing::warn!(%error, "Could not initialize 3D tool"),
    }
    match RigThreeDTool::from_keys(&keys, output_dir.clone(), builder.protected.clone()) {
        Ok(Some(tool)) => builder.registry.register(Arc::new(tool)),
        Ok(None) => {}
        Err(error) => tracing::warn!(%error, "Could not initialize 3D rigging tool"),
    }
    match AnimateThreeDTool::from_keys(&keys, output_dir.clone(), builder.protected.clone()) {
        Ok(Some(tool)) => builder.registry.register(Arc::new(tool)),
        Ok(None) => {}
        Err(error) => tracing::warn!(%error, "Could not initialize 3D animation tool"),
    }
    match crate::meshy::tools_from_keys(&keys, output_dir, &builder.protected) {
        Ok(tools) => {
            for tool in tools {
                builder.registry.register(tool);
            }
        }
        Err(error) => tracing::warn!(%error, "Could not initialize Meshy tools"),
    }
    builder.decision_with_keys(keys)
}

fn register_provider_tools(
    builder: &mut ToolBuilder,
    providers: ProviderRegistry,
    output_dir: &Path,
) {
    let choose = |candidates: &[(Provider, &str)]| {
        candidates
            .iter()
            .find(|(p, _)| providers.contains_key(p))
            .map(|(p, name)| model(p.clone(), name))
    };
    let google = || Provider::Custom("google".into());
    let fal = || Provider::Custom("fal".into());
    let runway = || Provider::Custom("runway".into());
    let bfl = || Provider::Custom("bfl".into());
    let kling = || Provider::Custom("kling".into());
    let venice = || Provider::Custom("venice".into());
    let xai = || Provider::Custom("xai".into());
    let minimax = || Provider::Custom("minimax".into());
    let minimax_plan = || Provider::Custom("minimax-token-plan".into());
    let alibaba = || Provider::Custom("alibaba".into());
    if let Some(default) = choose(&[
        (Provider::OpenAi, "gpt-image-2.6-flare"),
        (Provider::OpenRouter, "google/gemini-nano-banana-3"),
        (xai(), "grok-imagine-image-2.0"),
        (Provider::Custom("zai".into()), "glm-image"),
        (alibaba(), "qwen-image-2.0-pro"),
        (google(), "gemini-nano-banana-3"),
        (bfl(), "flux-3.1-image"),
        (fal(), "fal-ai/flux-2"),
        (runway(), "gen4_image"),
        (Provider::Custom("nvidia".into()), "nvidia/cosmos3-nano"),
        (venice(), "flux-3-1-image-fast"),
        (minimax(), "MiniMax-H3-Image"),
        (minimax_plan(), "MiniMax-H3-Image"),
        (kling(), "kling-4.0"),
    ]) {
        builder.registry.register(Arc::new(
            GenerateImageTool::new(Some(default), output_dir.to_path_buf(), providers.clone())
                .with_protected(builder.protected.clone()),
        ));
    }
    if let Some(default) = choose(&[
        (Provider::OpenRouter, "google/gemini-nano-banana-3"),
        (Provider::OpenAi, "gpt-image-2.6-flare"),
        (xai(), "grok-imagine-image-2.0"),
        (alibaba(), "qwen-image-2.0-pro"),
        (google(), "gemini-nano-banana-3"),
        (bfl(), "flux-3.1-image"),
        (fal(), "fal-ai/flux-2/edit"),
        (runway(), "gen4_image_turbo"),
        (venice(), "flux-3-1-image-fast-edit"),
        (minimax(), "MiniMax-H3-Image"),
        (minimax_plan(), "MiniMax-H3-Image"),
        (kling(), "kling-4.0"),
    ]) {
        builder.registry.register(Arc::new(
            ImageEditTool::new(Some(default), output_dir.to_path_buf(), providers.clone())
                .with_protected(builder.protected.clone()),
        ));
    }
    // The cheaper models of each service, because a video costs far more than an image.
    if let Some(default) = choose(&[
        (Provider::OpenRouter, "google/veo-3.1-lite"),
        (xai(), "grok-imagine-video-1.5-lite"),
        (google(), "gemini-omni-1.2-flash"),
        (fal(), "fal-ai/veo3.1/lite"),
        (runway(), "gen4.5"),
        (bfl(), "flux-3.1-video"),
        (alibaba(), "wan2.6-t2v"),
        (kling(), "kling-4.0-flash"),
        (venice(), "wan-3-0-text-to-video"),
        (minimax(), "MiniMax-Hailuo-2.3-Fast"),
        (minimax_plan(), "MiniMax-Hailuo-2.3-Fast"),
    ]) {
        builder.registry.register(Arc::new(GenerateVideoTool::new(
            Some(default),
            output_dir.to_path_buf(),
            providers.clone(),
        )));
    }
    if let Some(default) = choose(&[
        (Provider::OpenAi, "tts-1"),
        (Provider::OpenRouter, "openai/tts-1"),
        (Provider::Mistral, "voxtral-mini-tts-3-0"),
        (
            Provider::Custom("elevenlabs".into()),
            "eleven_multilingual_v2",
        ),
        (minimax(), "speech-2.8-hd"),
        (minimax_plan(), "speech-2.8-hd"),
        (xai(), "grok-tts"),
        (alibaba(), "qwen3-tts-flash"),
        (kling(), "kling-tts"),
        (runway(), "eleven_v4"),
        (
            Provider::Custom("nvidia".into()),
            "nvidia/magpie-tts-multilingual",
        ),
    ]) {
        let voice = matches!(default.provider, Provider::OpenAi | Provider::OpenRouter)
            .then(|| "alloy".into());
        let config = AudioConfig {
            model: Some(default),
            voice,
        };
        builder.registry.register(Arc::new(TtsTool::new(
            config.clone(),
            output_dir.to_path_buf(),
            providers.clone(),
        )));
        builder
            .registry
            .register(Arc::new(ListVoicesTool::new(config, providers.clone())));
    }
    if let Some(default) = choose(&[
        (Provider::OpenAi, "whisper-1"),
        (Provider::OpenRouter, "openai/whisper-1"),
        (Provider::Mistral, "voxtral-mini-latest"),
    ]) {
        builder.registry.register(Arc::new(TranscribeTool::new(
            Some(default),
            providers.clone(),
            builder.protected.clone(),
        )));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolContext;
    use serde_json::json;
    use tokio_util::sync::CancellationToken;

    #[test]
    fn registers_only_tools_supported_by_supplied_keys() {
        let image = [
            "decision",
            "generate_image",
            "image_edit",
            "list_voices",
            "transcribe",
            "tts",
        ];
        for (key, expected) in [
            (
                ApiKey::OpenRouter,
                [image.as_slice(), &["generate_video"]].concat(),
            ),
            (ApiKey::OpenAi, image.to_vec()),
            (ApiKey::Mistral, vec!["list_voices", "transcribe", "tts"]),
            (
                ApiKey::Gemini,
                vec!["decision", "generate_image", "generate_video", "image_edit"],
            ),
            (
                ApiKey::Fal,
                vec!["generate_image", "generate_video", "image_edit"],
            ),
            (ApiKey::Nvidia, vec!["generate_image", "list_voices", "tts"]),
            (
                ApiKey::Runway,
                vec![
                    "generate_image",
                    "generate_video",
                    "image_edit",
                    "list_voices",
                    "tts",
                ],
            ),
            (
                ApiKey::Bfl,
                vec!["generate_image", "generate_video", "image_edit"],
            ),
            (
                ApiKey::Kling,
                vec![
                    "generate_image",
                    "generate_video",
                    "image_edit",
                    "list_voices",
                    "tts",
                ],
            ),
            (
                ApiKey::Venice,
                vec!["generate_image", "generate_video", "image_edit"],
            ),
            (ApiKey::ElevenLabs, vec!["list_voices", "tts"]),
            (
                ApiKey::Meshy,
                vec![
                    "animate_3d",
                    "generate_3d",
                    "rig_3d",
                    "retexture_3d",
                    "remesh_3d",
                    "convert_3d",
                    "resize_3d",
                    "uv_unwrap_3d",
                    "meshy_text_to_image",
                    "meshy_image_to_image",
                    "print_multicolor_3d",
                    "analyze_printability_3d",
                    "repair_printability_3d",
                    "split_3d",
                    "relief_3d",
                    "creative_lab_3d",
                    "animation_library_3d",
                    "meshy_account",
                    "fetch_3d",
                ],
            ),
            (ApiKey::Tripo, vec!["generate_3d"]),
            (ApiKey::Anthropic, vec![]),
            (ApiKey::Moonshot, vec![]),
            (ApiKey::Zai, vec!["generate_image"]),
            (
                ApiKey::MiniMax,
                vec![
                    "generate_image",
                    "generate_video",
                    "image_edit",
                    "list_voices",
                    "tts",
                ],
            ),
            (
                ApiKey::MiniMaxTokenPlan,
                vec![
                    "generate_image",
                    "generate_video",
                    "image_edit",
                    "list_voices",
                    "tts",
                ],
            ),
            (ApiKey::KimiCode, vec![]),
            (
                ApiKey::Alibaba,
                vec![
                    "generate_image",
                    "generate_video",
                    "image_edit",
                    "list_voices",
                    "tts",
                ],
            ),
            (ApiKey::AlibabaCoding, vec![]),
            (ApiKey::Subq, vec!["decision"]),
            (
                ApiKey::Xai,
                vec![
                    "generate_image",
                    "generate_video",
                    "image_edit",
                    "list_voices",
                    "tts",
                ],
            ),
            (ApiKey::Firecrawl, vec![]),
        ] {
            let registry = ToolBuilder::new()
                .media(
                    |candidate| (candidate == key).then(|| "fake-key".into()),
                    PathBuf::new(),
                )
                .build();
            let mut names = registry.list();
            names.sort();
            let mut expected = expected;
            if !expected.is_empty() && key != ApiKey::Subq {
                expected.push("list_models");
            }
            expected.sort();
            assert_eq!(names, expected, "{key}");
        }
        for key in [None, Some(""), Some("  ")] {
            assert!(
                ToolBuilder::new()
                    .media(|_| key.map(str::to_owned), PathBuf::new())
                    .build()
                    .list()
                    .is_empty()
            );
        }
        assert!(
            ToolBuilder::new()
                .with_offline(true)
                .media(|_| panic!("offline must not read keys"), PathBuf::new())
                .build()
                .list()
                .is_empty()
        );
        let registry = ToolBuilder::new()
            .media(|_| Some("fake-key".into()), PathBuf::new())
            .build();
        assert_eq!(registry.list().len(), 27);
    }

    #[tokio::test]
    async fn media_retains_catalogs_for_helper_and_models_registration() {
        for (key, provider) in [(ApiKey::Meshy, "meshy"), (ApiKey::Tripo, "tripo")] {
            let builder = ToolBuilder::new().media(
                |candidate| (candidate == key).then(|| "fake-key".into()),
                PathBuf::new(),
            );
            let providers = builder.providers().clone();
            let registry = builder.models().build();
            let models = crate::list_models::list_models(
                &providers,
                Some(flashmind_types::ModelCategory::ThreeD),
                None,
                None,
            )
            .await
            .unwrap();
            assert_eq!(models.len(), 4);
            assert!(
                models
                    .iter()
                    .all(|model| model.id.starts_with(&format!("{provider}:")))
            );
            assert!(
                models
                    .iter()
                    .any(|model| model.id == format!("{provider}:latest"))
            );
            let cancel = CancellationToken::new();
            let result = registry
                .get("list_models")
                .unwrap()
                .execute(ToolContext::new(
                    "call",
                    json!({"category": "3d"}),
                    None,
                    &cancel,
                ))
                .await
                .unwrap();
            assert!(result.is_success());
            for model in models {
                assert!(result.output().contains(&model.id));
            }
            assert!(!result.output().contains(&format!("{provider}:{provider}:")));
        }
    }

    struct FakeProvider;

    fn stream(event: flashmind_types::StreamEvent) -> flashmind_types::CompletionStream {
        Box::pin(futures_util::stream::iter([Ok(event)]))
    }

    fn image() -> flashmind_types::CompletionStream {
        stream(flashmind_types::StreamEvent::FileAttachment {
            filename: "test.png".into(),
            media_type: "image/png".into(),
            data: vec![1, 2, 3],
        })
    }

    #[async_trait::async_trait]
    impl LlmProvider for FakeProvider {
        fn name(&self) -> &str {
            "fake"
        }
        fn provider(&self) -> Provider {
            Provider::OpenRouter
        }
        fn complete(
            &self,
            request: flashmind_types::CompletionRequest,
        ) -> flashmind_types::CompletionStream {
            assert!(request.model.name().contains("gemini"));
            image()
        }
        fn edit_image(
            &self,
            request: flashmind_types::ImageEditRequest,
        ) -> flashmind_types::CompletionStream {
            assert_eq!(request.images, ["https://example.com/reference.png"]);
            image()
        }
        fn generate_image(
            &self,
            request: flashmind_types::ImageGenRequest,
        ) -> flashmind_types::CompletionStream {
            assert!(!request.model.is_empty());
            image()
        }
        fn generate_video(
            &self,
            request: flashmind_types::VideoGenRequest,
        ) -> flashmind_types::CompletionStream {
            assert!(
                [
                    "veo",
                    "omni",
                    "wan",
                    "kling",
                    "flux-3.1-video",
                    "gen4.5",
                    "grok-imagine-video"
                ]
                .iter()
                .any(|name| request.model.contains(name))
            );
            stream(flashmind_types::StreamEvent::FileAttachment {
                filename: "test.mp4".into(),
                media_type: "video/mp4".into(),
                data: vec![4, 5, 6],
            })
        }
        fn text_to_speech(
            &self,
            request: flashmind_types::TtsRequest,
        ) -> flashmind_types::CompletionStream {
            assert_eq!(request.voice, "alloy");
            stream(flashmind_types::StreamEvent::AudioDelta {
                data: vec![7, 8, 9],
                format: "mp3".into(),
            })
        }
        fn transcribe(
            &self,
            request: flashmind_types::SttRequest,
        ) -> flashmind_types::CompletionStream {
            assert_eq!(request.audio, [10, 11, 12]);
            stream(flashmind_types::StreamEvent::ContentDelta(
                "transcribed".into(),
            ))
        }
        async fn list_voices(&self, _: &str) -> Option<Vec<flashmind_types::Voice>> {
            Some(vec![flashmind_types::Voice {
                id: "alloy".into(),
                name: "alloy".into(),
            }])
        }
    }

    #[tokio::test]
    async fn media_tools_execute_without_context_llm_or_provider() {
        let dir = tempfile::tempdir().unwrap();
        let working_dir = dir.path().to_path_buf();
        std::fs::write(dir.path().join("input.mp3"), [10, 11, 12]).unwrap();
        let cancel = CancellationToken::new();
        for provider in [
            Provider::OpenRouter,
            Provider::OpenAi,
            Provider::Custom("google".into()),
            Provider::Custom("fal".into()),
            Provider::Custom("xai".into()),
            Provider::Custom("kling".into()),
            Provider::Custom("bfl".into()),
            Provider::Custom("runway".into()),
            Provider::Custom("alibaba".into()),
        ] {
            let mut builder = ToolBuilder::new();
            let providers: ProviderRegistry =
                Arc::new([(provider, Arc::new(FakeProvider) as Arc<dyn LlmProvider>)].into());
            register_provider_tools(&mut builder, providers, dir.path());
            let registry = builder.build();
            for (name, args) in [
                ("generate_image", json!({"prompt": "chair"})),
                (
                    "image_edit",
                    json!({"prompt": "chair", "reference_images": ["https://example.com/reference.png"]}),
                ),
                ("generate_video", json!({"description": "chair"})),
                ("tts", json!({"text": "hello", "voice": "alloy"})),
                ("transcribe", json!({"file_path": "input.mp3"})),
                ("list_voices", json!({})),
            ] {
                let Some(tool) = registry.get(name) else {
                    continue;
                };
                let result = tool
                    .execute(ToolContext::new("call", args, Some(&working_dir), &cancel))
                    .await
                    .unwrap();
                assert!(result.is_success(), "{name}: {}", result.output());
                assert_eq!(result.tool_call_id(), "call");
                if name == "transcribe" {
                    assert_eq!(result.output(), "transcribed");
                }
            }
        }
    }

    #[tokio::test]
    async fn transcribe_refuses_protected_files() {
        let dir = tempfile::tempdir().unwrap();
        for name in [".env", "private.mp3"] {
            std::fs::write(dir.path().join(name), [10, 11, 12]).unwrap();
        }
        let guard = crate::protected::ProtectedPaths::new(dir.path())
            .with_private([dir.path().join("private.mp3")]);
        let providers: ProviderRegistry = Arc::new(
            [(
                Provider::OpenAi,
                Arc::new(FakeProvider) as Arc<dyn LlmProvider>,
            )]
            .into(),
        );
        let builder = || ToolBuilder::new().with_providers(providers.clone());
        let mut media = builder().core(None, &Arc::new(guard));
        register_provider_tools(&mut media, providers.clone(), dir.path());

        let audio = builder().audio(None, None, dir.path().to_path_buf());
        for (registry, name) in [
            (media.build(), "private.mp3"),
            // No guard from the host.
            (audio.build(), ".env"),
        ] {
            let args = json!({"file_path": dir.path().join(name), "model": "openai:whisper-1"});
            let transcribe = registry.get("transcribe").unwrap().clone();
            let result = crate::tests::execute_tool(&*transcribe, "call", args)
                .await
                .unwrap();
            assert!(!result.is_success(), "{name}: {}", result.output());
            assert!(result.output().contains("protected"), "{}", result.output());
        }
    }
}
