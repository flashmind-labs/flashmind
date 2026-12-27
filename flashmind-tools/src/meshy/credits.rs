//! What a call costs in Meshy credits, from <https://docs.meshy.ai/api/pricing>.

use serde_json::Value;

/// The credits a call to `tool` with `args` takes, or `None` when Meshy sets the price later.
/// Zero for what is free.
pub fn credits(tool: &str, args: &Value) -> Option<u64> {
    let text = |key: &str| args[key].as_str();
    let on = |key: &str| args[key] == true;
    let extra = |yes: bool, credits: u64| if yes { credits } else { 0 };

    Some(match tool {
        "generate_3d" => {
            let model = match text("model") {
                None => "latest",
                Some(model) => model.strip_prefix("meshy:")?,
            };
            let mesh = match model {
                "latest"
                | "meshy-standard-latest"
                | "meshy-7.5"
                | "meshy-7.1"
                | "meshy-7"
                | "meshy-6" => 20,
                "meshy-6-lite" | "meshy-t2" | "meshy-t2.5" => 5,
                "meshy-t3-preview" | "meshy-smart-topology-latest" => 10,
                _ => return None,
            };
            mesh + extra(on("texture"), 10)
                + extra(on("texture") && text("texture_resolution") == Some("8k"), 5)
                + extra(matches!(text("geometry_resolution"), Some("2k" | "4k")), 5)
                + extra(on("add_low_poly"), 10)
        }
        "rig_3d" => 5 + extra(on("remesh"), 5),
        "animate_3d" => {
            let rig = if args["glb"].is_null() {
                0
            } else {
                5 + extra(on("remesh"), 5)
            };
            let motion = match args["action_ids"].as_array() {
                Some(actions) => 3 * u64::try_from(actions.len()).ok()?,
                None if text("quality") == Some("swift") => 3 + 3,
                None => 10 + 3,
            };
            rig + motion
        }
        "retexture_3d" => 10 + extra(text("texture_resolution") == Some("8k"), 5),
        "remesh_3d" | "uv_unwrap_3d" => 5,
        "convert_3d" | "resize_3d" => 1,
        "print_multicolor_3d" | "repair_printability_3d" | "split_3d" => 10,
        "relief_3d" => 20,
        "meshy_text_to_image" | "meshy_image_to_image" => match text("ai_model")? {
            "nano-banana" | "nano-banana-2-lite" => 3,
            "nano-banana-2-1" | "nano-banana-3" => 4,
            "nano-banana-2" => 6,
            "nano-banana-pro" => 9,
            model if model.starts_with("gpt-image") => 9 + extra(tool == "meshy_image_to_image", 3),
            _ => return None,
        },
        "creative_lab_3d" => match (text("product")?, text("stage")) {
            ("fidget-collapsible", _) | ("lamp", Some("build")) => 6,
            ("lamp", Some("prototype")) => 30,
            ("keycap", Some("prototype")) => 12,
            ("keycap", Some("build")) => 50,
            (_, Some("prototype")) => 6,
            (_, Some("build")) => 30,
            _ => return None,
        },
        "analyze_printability_3d" | "animation_library_3d" | "meshy_account" | "fetch_3d" => 0,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_call_costs_what_meshy_lists() {
        for (tool, args, price) in [
            ("generate_3d", json!({"prompt": "a"}), Some(20)),
            ("generate_3d", json!({"texture": true}), Some(30)),
            (
                "generate_3d",
                json!({"texture": true, "model": "meshy:meshy-t2", "texture_resolution": "8k"}),
                Some(20),
            ),
            ("generate_3d", json!({"model": "tripo:latest"}), None),
            ("rig_3d", json!({"remesh": true}), Some(10)),
            (
                "animate_3d",
                json!({"rig_task_id": "r", "action_ids": [4, 9]}),
                Some(6),
            ),
            (
                "animate_3d",
                json!({"glb": "a.glb", "prompt": "wave"}),
                Some(18),
            ),
            ("retexture_3d", json!({}), Some(10)),
            (
                "meshy_image_to_image",
                json!({"ai_model": "gpt-image-2"}),
                Some(12),
            ),
            ("creative_lab_3d", json!({"product": "lamp"}), None),
            (
                "creative_lab_3d",
                json!({"product": "keycap", "stage": "build"}),
                Some(50),
            ),
            ("fetch_3d", json!({}), Some(0)),
        ] {
            assert_eq!(credits(tool, &args), price, "{tool} {args}");
        }
    }
}
