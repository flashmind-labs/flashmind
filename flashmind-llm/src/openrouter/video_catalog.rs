//! Video model catalog and price estimates from its published rates.

use std::collections::BTreeMap;

use flashmind_types::{VideoGenRequest, VideoModelCapabilities};
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use super::OpenRouterProvider;

/// One entry of [`VideoModelInfo::input_modalities`].
#[derive(Debug, Clone, Deserialize)]
pub struct VideoInputModality {
    /// `text`, `image`, `video` or `audio`.
    #[serde(rename = "type")]
    pub kind: String,
}

/// Metadata about a video generation model available through OpenRouter.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct VideoModelInfo {
    pub id: String,
    #[serde(default)]
    pub created: Option<i64>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub supported_frame_images: Option<Vec<String>>,
    /// Kinds of input the model reads.
    #[serde(default)]
    pub input_modalities: Option<Vec<VideoInputModality>>,
    /// Output lengths in seconds. `-1` means the model can choose the length.
    #[serde(default)]
    pub supported_durations: Option<Vec<i64>>,
    /// Resolution tiers, such as `720p` or `4K`.
    #[serde(default)]
    pub supported_resolutions: Option<Vec<String>>,
    /// Resolution used and billed when a request names none.
    #[serde(default)]
    pub default_resolution: Option<String>,
    #[serde(default)]
    pub supported_aspect_ratios: Option<Vec<String>>,
    /// Pixel sizes, such as `1280x720`.
    #[serde(default)]
    pub supported_sizes: Option<Vec<String>>,
    /// Whether the model makes sound when a request does not say.
    #[serde(default)]
    pub generate_audio: Option<bool>,
    /// Published rates by SKU, as sent by OpenRouter. Keys that contain `cents`
    /// are in US cents, the others in US dollars.
    #[serde(default, deserialize_with = "null_as_default")]
    pub pricing_skus: BTreeMap<String, Value>,
}

fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::deserialize(deserializer)?.unwrap_or_default())
}

/// The options of a video request that change its price.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VideoPriceQuery<'a> {
    pub seconds: Option<u32>,
    pub resolution: Option<&'a str>,
    /// Whether the video has sound. `None` uses the model's default.
    pub audio: Option<bool>,
    /// Number of first and last frame images.
    pub frame_images: usize,
    /// Number of style or subject reference images.
    pub reference_images: usize,
    /// Number of reference videos.
    pub reference_videos: usize,
}

impl<'a> From<&'a VideoGenRequest> for VideoPriceQuery<'a> {
    fn from(request: &'a VideoGenRequest) -> Self {
        Self {
            seconds: request.duration,
            resolution: request.resolution.as_deref(),
            audio: request.generate_audio,
            frame_images: request.frame_images.len(),
            reference_images: request.input_references.len(),
            reference_videos: request.video_references.len(),
        }
    }
}

impl VideoModelInfo {
    pub(super) fn supports_image_to_video(&self) -> bool {
        self.supported_frame_images
            .iter()
            .flatten()
            .any(|frame| frame == "first_frame")
    }

    /// The catalog does not say which image models take reference images, so
    /// only a published reference rate answers yes.
    pub(super) fn input_capabilities(&self) -> VideoModelCapabilities {
        let takes = |kind: &str| {
            self.input_modalities
                .as_ref()
                .map(|inputs| inputs.iter().any(|input| input.kind == kind))
        };
        let image = takes("image");
        let priced_references = self.parse_skus().is_some_and(|skus| {
            skus.iter()
                .any(|sku| matches!(sku, Sku::ReferenceImage(_) | Sku::ReferenceRate))
        });
        VideoModelCapabilities {
            first_frame: match &self.supported_frame_images {
                Some(_) => Some(self.supports_image_to_video()),
                None => image.filter(|takes_image| !takes_image),
            },
            reference_images: if priced_references {
                Some(true)
            } else {
                image.filter(|takes_image| !takes_image)
            },
            max_reference_images: None,
            audio_references: takes("audio"),
        }
    }

    fn parse_skus(&self) -> Option<Vec<Sku>> {
        self.pricing_skus
            .iter()
            .map(|(key, value)| Sku::parse(key, value))
            .collect()
    }

    /// Output video rate in USD per second for `query`, or `None` when the
    /// catalog does not determine a single per-second rate.
    pub fn rate_per_second(&self, query: &VideoPriceQuery<'_>) -> Option<Decimal> {
        let skus = self.parse_skus()?;
        if query.reference_videos > 0
            || (query.reference_images > 0 && skus.contains(&Sku::ReferenceRate))
        {
            return None;
        }
        self.output_rate_per_second(&skus, query)
            .map(|rate| rate.normalize())
    }

    /// Estimate the price in USD from the published rates.
    ///
    /// Returns `None` when the price is not certain from the catalog: a model
    /// billed by token or quality tier, a rate this version does not know, an
    /// option the model does not list, a missing length, or a reference video.
    /// The final charge can still differ. It arrives as `billed_usd` in a
    /// [`StreamEvent::Usage`](flashmind_types::StreamEvent::Usage) of the job.
    /// Extra provider arguments are not part of the estimate.
    pub fn estimate_usd(&self, query: &VideoPriceQuery<'_>) -> Option<Decimal> {
        let seconds = query.seconds?;
        if query.reference_videos > 0
            || !self
                .supported_durations
                .as_ref()?
                .contains(&i64::from(seconds))
        {
            return None;
        }
        let skus = self.parse_skus()?;
        if query.reference_images > 0 && skus.contains(&Sku::ReferenceRate) {
            return None;
        }

        let rate = self.output_rate_per_second(&skus, query)?;
        let mut total = rate.checked_mul(seconds.into())?;
        let mut minimum = Decimal::ZERO;
        for sku in &skus {
            let (price, count) = match sku {
                Sku::InputImage(price) => (
                    *price,
                    query.frame_images.checked_add(query.reference_images)?,
                ),
                Sku::ReferenceImage(price) => (*price, query.reference_images),
                Sku::Minimum(price) => {
                    minimum = *price;
                    continue;
                }
                Sku::Output(_) | Sku::LongOutput(_) | Sku::ReferenceRate | Sku::OtherInput => {
                    continue;
                }
            };
            total = total.checked_add(price.checked_mul(count.into())?)?;
        }
        Some(total.max(minimum).normalize())
    }

    /// The one output rate that fits the query. An option left open is settled by
    /// the model's default, or by every supported value having the same rate.
    fn output_rate_per_second(&self, skus: &[Sku], query: &VideoPriceQuery<'_>) -> Option<Decimal> {
        let supported = self.supported_resolutions.as_deref().unwrap_or_default();
        let resolutions = match query.resolution.or(self.default_resolution.as_deref()) {
            Some(wanted) => {
                if !supported
                    .iter()
                    .any(|resolution| resolution.eq_ignore_ascii_case(wanted))
                {
                    return None;
                }
                vec![wanted]
            }
            None if supported.is_empty() => {
                let mut tiers = vec![""];
                for rate in output_rates(skus) {
                    if let Some(tier) = rate.resolution.as_deref()
                        && !tiers.contains(&tier)
                    {
                        tiers.push(tier);
                    }
                }
                tiers
            }
            None => supported.iter().map(String::as_str).collect(),
        };
        let audio = match query.audio.or(self.generate_audio) {
            Some(audio) => vec![audio],
            None => vec![true, false],
        };
        let mut found = None;
        for resolution in resolutions {
            let resolution = resolution.to_ascii_lowercase();
            for &audio in &audio {
                let rate = lookup(output_rates(skus), audio, &resolution)?;
                // The length at which the long rate starts is not published.
                let differs = |other: Decimal| other != rate;
                if skus.iter().any(|sku| matches!(sku, Sku::LongOutput(_)))
                    && lookup(long_rates(skus), audio, &resolution).is_none_or(differs)
                    || found.is_some_and(differs)
                {
                    return None;
                }
                found = Some(rate);
            }
        }
        found
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OutputRate {
    audio: Option<bool>,
    resolution: Option<String>,
    usd: Decimal,
}

/// What a `pricing_skus` entry charges for.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Sku {
    /// Each second of output.
    Output(OutputRate),
    /// Each second of a long output. OpenRouter does not say what counts as long.
    LongOutput(OutputRate),
    /// Each input image of any kind.
    InputImage(Decimal),
    /// Each reference image.
    ReferenceImage(Decimal),
    /// The least a job costs.
    Minimum(Decimal),
    /// Replaces the output rate when the request has references.
    ReferenceRate,
    /// Applies only to requests that never reach the estimate.
    OtherInput,
}

impl Sku {
    /// `None` for a SKU whose meaning is not certain.
    fn parse(key: &str, value: &Value) -> Option<Self> {
        let price = match value {
            Value::String(price) => price.parse::<Decimal>().ok()?,
            Value::Number(price) => price.to_string().parse().ok()?,
            _ => return None,
        };
        if price.is_sign_negative() {
            return None;
        }
        let usd = if key.contains("cents") {
            price.checked_div(Decimal::ONE_HUNDRED)?
        } else {
            price
        };
        match key {
            "minimum_cents_per_generation" => return Some(Self::Minimum(usd)),
            "cents_per_image_input" => return Some(Self::InputImage(usd)),
            "reference_images" | "reference_input_images" => {
                return Some(Self::ReferenceImage(usd));
            }
            _ => {}
        }
        // HDR is chosen with a provider option, which the estimate leaves out.
        if key.ends_with("_hdr")
            || key.ends_with("_with_video_input")
            || key.starts_with("input_video_seconds")
            || key.starts_with("video_input_seconds")
            || key.starts_with("cents_per_second_video_continuation")
        {
            return Some(Self::OtherInput);
        }
        if ["cents_per_second_reference", "reference_duration_seconds"]
            .iter()
            .any(|prefix| key.trim_start_matches("long_").starts_with(prefix))
        {
            return Some(Self::ReferenceRate);
        }
        match key.strip_prefix("long_") {
            Some(key) => OutputRate::parse(key, usd).map(Self::LongOutput),
            None => OutputRate::parse(key, usd).map(Self::Output),
        }
    }
}

impl OutputRate {
    fn parse(key: &str, usd: Decimal) -> Option<Self> {
        let options = [
            "duration_seconds",
            "video_output_seconds",
            "cents_per_second_output",
            "cents_per_video_output_second",
        ]
        .iter()
        .find_map(|unit| key.strip_prefix(unit))?;
        let (audio, resolution) = if let Some(rest) = options.strip_prefix("_with_audio") {
            (Some(true), rest)
        } else if let Some(rest) = options.strip_prefix("_without_audio") {
            (Some(false), rest)
        } else {
            (None, options)
        };
        let resolution = match resolution {
            "" => None,
            suffix => {
                let tier = suffix.strip_prefix('_')?;
                let lines = tier.strip_suffix(['p', 'k'])?;
                if lines.is_empty() || !lines.bytes().all(|byte| byte.is_ascii_digit()) {
                    return None;
                }
                Some(tier.to_owned())
            }
        };
        Some(Self {
            audio,
            resolution,
            usd,
        })
    }
}

fn output_rates(skus: &[Sku]) -> impl Iterator<Item = &OutputRate> + Clone {
    skus.iter().filter_map(|sku| match sku {
        Sku::Output(rate) => Some(rate),
        _ => None,
    })
}

fn long_rates(skus: &[Sku]) -> impl Iterator<Item = &OutputRate> + Clone {
    skus.iter().filter_map(|sku| match sku {
        Sku::LongOutput(rate) => Some(rate),
        _ => None,
    })
}

/// A resolution without its own rate uses the rate that names no resolution.
fn lookup<'a>(
    rates: impl Iterator<Item = &'a OutputRate> + Clone,
    audio: bool,
    resolution: &str,
) -> Option<Decimal> {
    let audio = rates
        .clone()
        .any(|rate| rate.audio.is_some())
        .then_some(audio);
    let find = |resolution: Option<&str>| {
        rates
            .clone()
            .find(|rate| rate.audio == audio && rate.resolution.as_deref() == resolution)
            .map(|rate| rate.usd)
    };
    find(Some(resolution)).or_else(|| find(None))
}

/// Keeps the readable entries, so one odd model does not hide the others.
fn parse_catalog(entries: Vec<Value>) -> Vec<VideoModelInfo> {
    entries
        .into_iter()
        .filter_map(|entry| {
            serde_json::from_value(entry)
                .inspect_err(|error| tracing::warn!(%error, "Skipped a video catalog entry"))
                .ok()
        })
        .collect()
}

impl OpenRouterProvider {
    /// Fetch the list of video generation models from OpenRouter.
    pub async fn list_video_models(&self) -> anyhow::Result<Vec<VideoModelInfo>> {
        let url = format!("{}/models", self.videos_url());
        self.catalog(url, "Video models API error")
            .await
            .map(parse_catalog)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn model(fields: Value) -> VideoModelInfo {
        let mut entry = json!({
            "id": "example/model",
            "supported_durations": [4, 6, 8],
            "supported_resolutions": ["720p", "1080p", "4K"],
            "generate_audio": true,
        });
        entry
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        serde_json::from_value(entry).unwrap()
    }

    fn query(seconds: u32, resolution: &str, audio: bool) -> VideoPriceQuery<'_> {
        VideoPriceQuery {
            seconds: Some(seconds),
            resolution: Some(resolution),
            audio: Some(audio),
            ..Default::default()
        }
    }

    fn usd(value: &str) -> Option<Decimal> {
        Some(value.parse().unwrap())
    }

    #[test]
    fn input_capabilities_keep_unknown_apart_from_no() {
        let text_image_audio = json!([{"type": "text"}, {"type": "image"}, {"type": "audio"}]);
        let takes_all = model(json!({
            "input_modalities": text_image_audio,
            "supported_frame_images": ["first_frame"],
        }))
        .input_capabilities();
        assert_eq!(takes_all.first_frame, Some(true));
        assert_eq!(takes_all.reference_images, None);
        assert_eq!(takes_all.audio_references, Some(true));

        let text_only = model(json!({"input_modalities": [{"type": "text"}]})).input_capabilities();
        assert_eq!(text_only.first_frame, Some(false));
        assert_eq!(text_only.reference_images, Some(false));
        assert_eq!(text_only.audio_references, Some(false));

        let silent = model(json!({})).input_capabilities();
        assert_eq!(silent, VideoModelCapabilities::default());

        let priced = model(json!({"pricing_skus": {"reference_images": "0.01"}}));
        assert_eq!(priced.input_capabilities().reference_images, Some(true));
    }

    #[test]
    fn detects_first_frame_support() {
        for (frames, expected) in [
            (json!(["first_frame", "last_frame"]), true),
            (json!(["last_frame"]), false),
            (Value::Null, false),
        ] {
            let model = model(json!({"supported_frame_images": frames}));
            assert_eq!(model.supports_image_to_video(), expected);
        }
    }

    #[test]
    fn an_unreadable_entry_does_not_hide_the_other_models() {
        let models = parse_catalog(vec![
            json!({"id": "example/odd", "supported_durations": "any"}),
            json!({"id": "example/nulls", "supported_durations": null, "pricing_skus": null}),
            json!({"id": "example/auto", "supported_durations": [-1, 4]}),
        ]);
        let ids: Vec<_> = models.iter().map(|model| model.id.as_str()).collect();
        assert_eq!(ids, ["example/nulls", "example/auto"]);
    }

    #[test]
    fn per_second_rates_follow_sound_and_resolution() {
        let model = model(json!({"pricing_skus": {
            "duration_seconds_with_audio": "0.40",
            "duration_seconds_with_audio_4k": "0.60",
            "duration_seconds_without_audio": "0.20",
            "duration_seconds_without_audio_4k": "0.40",
        }}));
        // The worked example of the OpenRouter guide.
        assert_eq!(model.estimate_usd(&query(8, "720p", true)), usd("3.20"));
        assert_eq!(model.estimate_usd(&query(8, "4K", true)), usd("4.80"));
        assert_eq!(model.estimate_usd(&query(4, "1080p", false)), usd("0.80"));
        let default_audio = VideoPriceQuery {
            audio: None,
            ..query(8, "720p", false)
        };
        assert_eq!(model.estimate_usd(&default_audio), usd("3.20"));
    }

    #[test]
    fn cents_images_and_the_minimum_are_added_in_dollars() {
        let model = model(json!({"pricing_skus": {
            "cents_per_image_input": "1",
            "cents_per_video_output_second_720p": "14",
            "minimum_cents_per_generation": "60",
        }}));
        assert_eq!(model.estimate_usd(&query(4, "720p", true)), usd("0.60"));
        let with_images = VideoPriceQuery {
            frame_images: 1,
            reference_images: 2,
            ..query(8, "720p", true)
        };
        assert_eq!(model.estimate_usd(&with_images), usd("1.15"));
        assert_eq!(model.estimate_usd(&query(4, "1080p", true)), None);
    }

    #[test]
    fn an_open_resolution_needs_a_default_or_one_rate() {
        let open = VideoPriceQuery {
            seconds: Some(4),
            ..Default::default()
        };
        let skus = json!({"duration_seconds": "0.1", "duration_seconds_4k": "0.3"});
        let varied = model(json!({"pricing_skus": skus}));
        assert_eq!(varied.estimate_usd(&open), None);
        let defaulted = model(json!({"pricing_skus": skus, "default_resolution": "4K"}));
        assert_eq!(defaulted.estimate_usd(&open), usd("1.2"));
        let flat = model(json!({"pricing_skus": {"duration_seconds": "0.1"}}));
        assert_eq!(flat.estimate_usd(&open), usd("0.4"));
    }

    #[test]
    fn rate_per_second_resolves_defaults_and_resolutionless_models() {
        let default_query = VideoPriceQuery::default();

        let defaulted = model(json!({
            "default_resolution": "720p",
            "generate_audio": true,
            "pricing_skus": {
                "duration_seconds_with_audio": "0.40",
                "duration_seconds_with_audio_4k": "0.60",
                "duration_seconds_without_audio": "0.20",
                "duration_seconds_without_audio_4k": "0.40",
            }
        }));
        assert_eq!(defaulted.rate_per_second(&default_query), usd("0.4"));

        let resolutionless = model(json!({
            "supported_resolutions": null,
            "default_resolution": null,
            "generate_audio": false,
            "pricing_skus": {
                "cents_per_second_output": "28",
                "minimum_cents_per_generation": "56",
            }
        }));
        assert_eq!(resolutionless.rate_per_second(&default_query), usd("0.28"));

        let ambiguous_without_resolutions = model(json!({
            "supported_resolutions": null,
            "default_resolution": null,
            "pricing_skus": {
                "duration_seconds": "0.10",
                "duration_seconds_4k": "0.30",
            }
        }));
        assert_eq!(
            ambiguous_without_resolutions.rate_per_second(&default_query),
            None
        );
    }

    #[test]
    fn an_uncertain_price_is_unknown() {
        let wanted = query(4, "720p", true);
        for skus in [
            json!({}),
            json!({"video_tokens": "0.000007"}),
            json!({"cents_per_second_output_low_720p": "10", "cents_per_second_output_high_720p": "12"}),
            json!({"duration_seconds": "0.1", "a_new_charge": "0.5"}),
            json!({"duration_seconds": "0.1", "long_duration_seconds": "0.2"}),
            json!({"duration_seconds_without_audio": "0.1"}),
            json!({"duration_seconds": "about 1"}),
        ] {
            assert_eq!(
                model(json!({"pricing_skus": skus})).estimate_usd(&wanted),
                None,
                "{skus}"
            );
        }
        let model = model(json!({"pricing_skus": {
            "duration_seconds": "0.1",
            "reference_duration_seconds": "0.2",
        }}));
        assert_eq!(model.estimate_usd(&wanted), usd("0.4"));
        for unknown in [
            query(5, "720p", true),
            query(4, "480p", true),
            VideoPriceQuery {
                seconds: None,
                ..wanted
            },
            VideoPriceQuery {
                reference_images: 1,
                ..wanted
            },
            VideoPriceQuery {
                reference_videos: 1,
                ..wanted
            },
        ] {
            assert_eq!(model.estimate_usd(&unknown), None, "{unknown:?}");
        }
    }
}
