use std::net::Ipv4Addr;

use super::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

struct Request {
    line: String,
    headers: String,
    body: Vec<u8>,
}

async fn read_request(socket: &mut TcpStream) -> Request {
    let mut header_bytes = Vec::new();
    while !header_bytes.ends_with(b"\r\n\r\n") {
        header_bytes.push(socket.read_u8().await.unwrap());
        assert!(header_bytes.len() < 16384);
    }
    let headers = String::from_utf8(header_bytes)
        .unwrap()
        .to_ascii_lowercase();
    let len: usize = headers
        .lines()
        .find_map(|line| line.strip_prefix("content-length: "))
        .unwrap_or("0")
        .parse()
        .unwrap();
    let mut body = vec![0; len];
    socket.read_exact(&mut body).await.unwrap();
    Request {
        line: headers.lines().next().unwrap().to_owned(),
        headers,
        body,
    }
}

async fn respond(socket: &mut TcpStream, json: &str) {
    socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}", json.len()).as_bytes()).await.unwrap();
}

fn client(provider: ThreeDProvider, listener: &TcpListener) -> ThreeDClient {
    let url = Url::parse(&format!(
        "http://{}/gateway",
        listener.local_addr().unwrap()
    ))
    .unwrap();
    let mut client = ThreeDClient::new(provider, "example-key")
        .unwrap()
        .with_base_url(url);
    client.poll_interval = Duration::from_millis(1);
    client
}

fn test_model(provider: ThreeDProvider) -> Model {
    let name = match provider {
        ThreeDProvider::Meshy => "meshy:latest",
        ThreeDProvider::Tripo => "tripo:v3.1-20260211",
    };
    name.parse().unwrap()
}

#[tokio::test]
async fn meshy_balance_uses_spendable_balance_without_inventing_a_total() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Meshy, &listener);
    let server = async {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_request(&mut socket).await;
        assert_eq!(request.line, "get /gateway/openapi/v2/balance http/1.1");
        assert!(
            request
                .headers
                .contains("authorization: bearer example-key\r\n")
        );
        respond(
            &mut socket,
            r#"{"balance":50,"monthly_credits":600,"permanent_credits":400}"#,
        )
        .await;
    };
    let (balance, ()) = tokio::join!(client.credit_balance(), server);
    let balance = balance.unwrap().unwrap();
    assert_eq!(balance.remaining, Some(rust_decimal::Decimal::from(50)));
    assert_eq!(balance.total, None);
}

#[tokio::test]
async fn animate_rigs_generates_motion_and_applies_it() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Meshy, &listener);
    let server = async {
        for step in 0..6 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_request(&mut socket).await;
            let response = match step {
                0 => {
                    assert_eq!(req.line, "post /gateway/openapi/v2/rigging http/1.1");
                    r#"{"id":"rig-id"}"#
                }
                1 => {
                    assert_eq!(req.line, "get /gateway/openapi/v2/tasks/rig-id http/1.1");
                    r#"{"status":"SUCCEEDED","consumed_credits":5,"output":{"rigged_character_glb_url":"https://example.com/rigged.glb"}}"#
                }
                2 => {
                    assert_eq!(req.line, "post /gateway/openapi/v2/text-to-motion http/1.1");
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    assert_eq!(body["prompt"], "a slow wave");
                    assert_eq!(body["duration"], 3.5);
                    assert_eq!(body["mode"], "swift");
                    r#"{"id":"motion-id"}"#
                }
                3 => {
                    assert_eq!(req.line, "get /gateway/openapi/v2/tasks/motion-id http/1.1");
                    r#"{"status":"SUCCEEDED","consumed_credits":3,"output":{"motion_url":"https://example.com/motion.bvh"}}"#
                }
                4 => {
                    assert_eq!(req.line, "post /gateway/openapi/v2/animations http/1.1");
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    assert_eq!(body["rig_task_id"], "rig-id");
                    assert_eq!(body["motion_task_id"], "motion-id");
                    r#"{"id":"anim-id"}"#
                }
                _ => {
                    assert_eq!(req.line, "get /gateway/openapi/v2/tasks/anim-id http/1.1");
                    r#"{"status":"SUCCEEDED","consumed_credits":3,"output":{"animation_glb_url":"https://example.com/anim.glb"}}"#
                }
            };
            respond(&mut socket, response).await;
        }
    };
    let run = async {
        let mut ids = Vec::new();
        let motion = MotionRequest {
            prompt: "a slow wave",
            duration_seconds: 3.5,
            mode: MotionMode::Swift,
        };
        let result = client
            .animate(
                AnimationTarget::Model {
                    input: RigInput::Url("https://example.com/character.glb".parse().unwrap()),
                    remesh: false,
                    height_meters: 1.7,
                },
                Motion::Text(motion),
                |id| ids.push(id.to_owned()),
            )
            .await
            .unwrap();
        assert_eq!(result.url.as_str(), "https://example.com/anim.glb");
        assert_eq!(result.consumed_credits, Some(11));
        assert_eq!(ids, ["rig-id", "motion-id", "anim-id"]);
    };
    tokio::time::timeout(Duration::from_secs(15), async {
        tokio::join!(run, server);
    })
    .await
    .expect("The local endpoint should complete all tasks.");
}

#[tokio::test]
async fn animate_rejects_bad_motion_before_spending_credits() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Meshy, &listener);
    let target = || AnimationTarget::Rigged {
        rig_task_id: "rig".into(),
    };
    for (prompt, duration) in [("", 3.0), ("walk", 1.5), ("walk", 10.5), ("walk", 3.25)] {
        let motion = Motion::Text(MotionRequest {
            prompt,
            duration_seconds: duration,
            mode: MotionMode::Prime,
        });
        assert!(client.animate(target(), motion, |_| {}).await.is_err());
    }
    for ids in [vec![], vec![1, 1], (1..=11).collect()] {
        assert!(
            client
                .animate(target(), Motion::Presets(ids), |_| {})
                .await
                .is_err()
        );
    }
}

#[tokio::test]
async fn animate_applies_preset_actions_to_an_existing_rig() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Meshy, &listener);
    let server = async {
        for step in 0..4 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_request(&mut socket).await;
            let response = match step {
                0 | 2 => {
                    assert_eq!(req.line, "post /gateway/openapi/v2/animations http/1.1");
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    assert_eq!(body["rig_task_id"], "rig-id");
                    if step == 0 {
                        assert_eq!(body["action_id"], 7);
                        assert!(body.get("action_ids").is_none());
                    } else {
                        assert_eq!(body["action_ids"], json!([7, 9]));
                        assert!(body.get("action_id").is_none());
                    }
                    r#"{"id":"anim-id"}"#
                }
                _ => {
                    assert_eq!(req.line, "get /gateway/openapi/v2/tasks/anim-id http/1.1");
                    r#"{"status":"SUCCEEDED","consumed_credits":3,"output":{"animation_glb_url":"https://example.com/anim.glb"}}"#
                }
            };
            respond(&mut socket, response).await;
        }
    };
    let run = async {
        for ids in [vec![7], vec![7, 9]] {
            let target = AnimationTarget::Rigged {
                rig_task_id: "rig-id".into(),
            };
            let result = client
                .animate(target, Motion::Presets(ids), |_| {})
                .await
                .unwrap();
            assert_eq!(result.url.as_str(), "https://example.com/anim.glb");
            assert_eq!(result.consumed_credits, Some(3));
        }
    };
    tokio::time::timeout(Duration::from_secs(15), async {
        tokio::join!(run, server);
    })
    .await
    .expect("The local endpoint should complete both animations.");
}

#[tokio::test]
async fn generic_meshy_task_returns_the_finished_task_and_get_sends_the_query() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Meshy, &listener);
    let server = async {
        for step in 0..3 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_request(&mut socket).await;
            let response = match step {
                0 => {
                    assert_eq!(
                        req.line,
                        "post /gateway/openapi/creative-lab/lamp/v1/build http/1.1"
                    );
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    assert_eq!(body["input_task_id"], "src");
                    r#"{"result":"split-id"}"#
                }
                1 => {
                    assert_eq!(
                        req.line,
                        "get /gateway/openapi/creative-lab/lamp/v1/build/split-id http/1.1"
                    );
                    r#"{"status":"SUCCEEDED","consumed_credits":10,"part_count":3,"model_urls":{"glb":"https://example.com/split.glb"}}"#
                }
                _ => {
                    assert_eq!(
                        req.line,
                        "get /gateway/openapi/v2/animations/library?search=walk+fast&category=fighting http/1.1"
                    );
                    "[]"
                }
            };
            respond(&mut socket, response).await;
        }
    };
    let run = async {
        let mut ids = Vec::new();
        let output = client
            .meshy_task(
                "openapi/creative-lab/lamp/v1/build",
                json!({"input_task_id": "src"}),
                |id| ids.push(id.to_owned()),
            )
            .await
            .unwrap();
        assert_eq!(output.id, "split-id");
        assert_eq!(output.consumed_credits, Some(10));
        assert_eq!(output.task["part_count"], 3);
        assert_eq!(ids, ["split-id"]);
        let library = client
            .meshy_get(
                "openapi/v2/animations/library",
                &[
                    ("search", "walk fast".to_owned()),
                    ("category", "Fighting".to_owned()),
                ],
            )
            .await
            .unwrap();
        assert_eq!(library, json!([]));
    };
    tokio::time::timeout(Duration::from_secs(15), async {
        tokio::join!(run, server);
    })
    .await
    .expect("The local endpoint should complete the task and the query.");
}

#[tokio::test]
async fn generic_meshy_operations_reject_tripo() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Tripo, &listener);
    assert!(
        client
            .meshy_task("openapi/v1/remesh", json!({}), |_| {})
            .await
            .is_err()
    );
    assert!(client.meshy_get("openapi/v1/balance", &[]).await.is_err());
}

#[tokio::test]
async fn remeshes_local_glb_before_rigging_and_returns_rigged_model() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Meshy, &listener);
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("character.glb");
    fs::write(&model, b"example-glb").await.unwrap();
    let server = async {
        for step in 0..5 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_request(&mut socket).await;
            let response = match step {
                0 => {
                    assert_eq!(req.line, "post /gateway/openapi/v2/remesh http/1.1");
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    assert_eq!(
                        body["model_url"],
                        "data:model/gltf-binary;base64,ZXhhbXBsZS1nbGI="
                    );
                    assert_eq!(body["topology"], "triangle");
                    assert_eq!(body["target_polycount"], 300000);
                    r#"{"id":"remesh-id"}"#
                }
                1 => {
                    assert_eq!(req.line, "get /gateway/openapi/v2/tasks/remesh-id http/1.1");
                    r#"{"status":"SUCCEEDED","consumed_credits":5,"output":{"model_urls":{"glb":"https://example.com/remesh.glb"}}}"#
                }
                2 => {
                    assert_eq!(req.line, "post /gateway/openapi/v2/rigging http/1.1");
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    assert_eq!(body["input_task_id"], "remesh-id");
                    assert!(body.get("model_url").is_none());
                    assert_eq!(body["height_meters"], 1.8);
                    r#"{"id":"rig-id"}"#
                }
                3 => {
                    assert_eq!(req.line, "get /gateway/openapi/v2/tasks/rig-id http/1.1");
                    r#"{"status":"IN_PROGRESS","output":{"rigged_character_glb_url":""}}"#
                }
                _ => {
                    assert_eq!(req.line, "get /gateway/openapi/v2/tasks/rig-id http/1.1");
                    r#"{"status":"SUCCEEDED","consumed_credits":15,"output":{"rigged_character_glb_url":"https://example.com/rigged.glb"}}"#
                }
            };
            respond(&mut socket, response).await;
        }
    };
    let run = async {
        let mut ids = Vec::new();
        let result = client
            .rig_with_usage(RigInput::File(model), true, 1.8, |id| {
                ids.push(id.to_owned())
            })
            .await
            .unwrap();
        assert_eq!(result.consumed_credits, Some(20));
        assert_eq!(result.url.as_str(), "https://example.com/rigged.glb");
        assert_eq!(ids, ["remesh-id", "rig-id"]);
    };
    tokio::time::timeout(Duration::from_secs(15), async {
        tokio::join!(run, server);
    })
    .await
    .expect("The local endpoint should complete both tasks.");
}

#[tokio::test]
async fn rigs_url_without_remesh_and_reports_task_failure() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Meshy, &listener);
    let server = async {
        let (mut socket, _) = listener.accept().await.unwrap();
        let req = read_request(&mut socket).await;
        assert_eq!(req.line, "post /gateway/openapi/v2/rigging http/1.1");
        let body: Value = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(body["model_url"], "https://example.com/character.glb");
        respond(&mut socket, r#"{"id":"rig-id"}"#).await;
        let (mut socket, _) = listener.accept().await.unwrap();
        read_request(&mut socket).await;
        respond(
            &mut socket,
            r#"{"status":"FAILED","task_error":{"message":"Pose estimation failed"}}"#,
        )
        .await;
    };
    let run = async {
        let error = client
            .rig(
                RigInput::Url(Url::parse("https://example.com/character.glb").unwrap()),
                false,
                1.7,
                |_| {},
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("Pose estimation failed"));
    };
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(run, server);
    })
    .await
    .expect("The local endpoint should report failure.");
}

#[tokio::test]
async fn rigs_local_glb_without_remeshing() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Meshy, &listener);
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("character.glb");
    fs::write(&model, b"example-glb").await.unwrap();
    let server = async {
        let (mut socket, _) = listener.accept().await.unwrap();
        let req = read_request(&mut socket).await;
        assert_eq!(req.line, "post /gateway/openapi/v2/rigging http/1.1");
        let body: Value = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(
            body["model_url"],
            "data:model/gltf-binary;base64,ZXhhbXBsZS1nbGI="
        );
        respond(&mut socket, r#"{"id":"rig-id"}"#).await;
        let (mut socket, _) = listener.accept().await.unwrap();
        read_request(&mut socket).await;
        respond(&mut socket, r#"{"status":"SUCCEEDED","output":{"rigged_character_glb_url":"https://example.com/rigged.glb"}}"#).await;
    };
    let run = async {
        let url = client
            .rig(RigInput::File(model), false, 1.7, |_| {})
            .await
            .unwrap();
        assert_eq!(url.as_str(), "https://example.com/rigged.glb");
    };
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(run, server);
    })
    .await
    .expect("The local endpoint should rig the model.");
}

#[tokio::test]
async fn meshy_text_is_textured_in_one_task() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Meshy, &listener);
    let request = ThreeDRequest {
        model: "meshy:latest".parse().unwrap(),
        input: ThreeDInput::Text("example prompt".into()),
        texture: true,
        extra_args: serde_json::from_value(json!({"texture_resolution": "4k"})).unwrap(),
    }
    .with_polycount(5000)
    .unwrap();
    let server = async {
        let (mut socket, _) = listener.accept().await.unwrap();
        let req = read_request(&mut socket).await;
        assert_eq!(req.line, "post /gateway/openapi/v2/text-to-3d http/1.1");
        assert_eq!(
            serde_json::from_slice::<Value>(&req.body).unwrap(),
            json!({
                "prompt": "example prompt",
                "ai_model": "latest",
                "should_texture": true,
                "texture_model": "meshy-7",
                "texture_resolution": "4k",
                "target_formats": ["glb"],
                "target_polycount": 5000,
                "should_remesh": true,
                "topology": "triangle",
            })
        );
        respond(&mut socket, r#"{"result":"text-id","id":"text-id"}"#).await;
        let (mut socket, _) = listener.accept().await.unwrap();
        let req = read_request(&mut socket).await;
        assert_eq!(req.line, "get /gateway/openapi/v2/tasks/text-id http/1.1");
        respond(&mut socket, r#"{"status":"SUCCEEDED","consumed_credits":30,"output":{"model_urls":{"glb":"https://example.com/final.glb"}}}"#).await;
    };
    let mut ids = Vec::new();
    let (made, ()) = tokio::join!(
        client.generate_with_usage(request, |id| ids.push(id.to_owned())),
        server
    );
    let made = made.unwrap();
    assert_eq!(made.consumed_credits, Some(30));
    assert_eq!(made.url.as_str(), "https://example.com/final.glb");
    assert_eq!(ids, ["text-id"]);
}

#[tokio::test]
async fn an_earlier_task_of_an_animal_is_rigged_at_its_own_size() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Meshy, &listener);
    let server = async {
        let (mut socket, _) = listener.accept().await.unwrap();
        let req = read_request(&mut socket).await;
        assert_eq!(
            serde_json::from_slice::<Value>(&req.body).unwrap(),
            json!({"input_task_id": "dog-id", "animation_type": "quadruped"})
        );
        respond(&mut socket, r#"{"id":"rig-id"}"#).await;
        let (mut socket, _) = listener.accept().await.unwrap();
        read_request(&mut socket).await;
        respond(&mut socket, r#"{"status":"SUCCEEDED","output":{"rigged_character_glb_url":"https://example.com/dog.glb"}}"#).await;
    };
    let options = RigOptions {
        body: RigBody::Quadruped,
        ..RigOptions::default()
    };
    let (rigged, ()) = tokio::join!(
        client.rig_model(RigSource::Task("dog-id".into()), options, |_| {}),
        server
    );
    assert_eq!(rigged.unwrap().url.as_str(), "https://example.com/dog.glb");
}

#[tokio::test]
async fn tripo_uploads_local_image_then_submits_and_retrieves_model() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let client = client(ThreeDProvider::Tripo, &listener);
    let dir = tempfile::tempdir().unwrap();
    let image = dir.path().join("example.png");
    fs::write(&image, b"example-image").await.unwrap();
    let request = ThreeDRequest {
        model: "tripo:v3.1-20260211".parse().unwrap(),
        input: ThreeDInput::Images(vec![ThreeDImage::File(image)]),
        texture: false,
        extra_args: serde_json::from_value(
            json!({"symmetry_mode": "auto", "future_option": {"enabled": true}}),
        )
        .unwrap(),
    }
    .with_polycount(5000)
    .unwrap();
    let server = async {
        for step in 0..3 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_request(&mut socket).await;
            assert!(
                req.headers
                    .contains("authorization: bearer example-key\r\n")
            );
            let response = match step {
                0 => {
                    assert_eq!(req.line, "post /gateway/v3/files http/1.1");
                    assert!(req.headers.contains("multipart/form-data"));
                    assert!(
                        req.body
                            .windows(b"example-image".len())
                            .any(|window| window == b"example-image")
                    );
                    r#"{"code":0,"data":{"file_token":"example-token"}}"#
                }
                1 => {
                    assert_eq!(
                        req.line,
                        "post /gateway/v3/generation/image-to-model http/1.1"
                    );
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    assert_eq!(body["symmetry_mode"], "auto");
                    assert_eq!(body["future_option"], json!({"enabled": true}));
                    assert!(body.get("polycount").is_none());
                    assert_eq!(body["face_limit"], 5000);
                    assert_eq!(body["input"], "example-token");
                    assert_eq!(body["texture"], false);
                    assert_eq!(body["pbr"], false);
                    r#"{"code":0,"data":{"task_id":"example-task"}}"#
                }
                _ => {
                    assert_eq!(req.line, "get /gateway/v3/tasks/example-task http/1.1");
                    r#"{"code":0,"data":{"status":"success","output":{"model_url":"https://example.com/model.glb"}}}"#
                }
            };
            respond(&mut socket, response).await;
        }
    };
    let run = async {
        let mut ids = Vec::new();
        let url = client
            .generate(request, |id| ids.push(id.to_owned()))
            .await
            .unwrap();
        assert_eq!(url.as_str(), "https://example.com/model.glb");
        assert_eq!(ids, ["example-task"]);
    };
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(run, server);
    })
    .await
    .expect("The local endpoint should complete the task.");
}

#[tokio::test]
async fn meshy_image_and_tripo_text_use_their_native_fields() {
    for provider in [ThreeDProvider::Meshy, ThreeDProvider::Tripo] {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let client = client(provider, &listener);
        let input = match provider {
            ThreeDProvider::Meshy => ThreeDInput::Images(vec![ThreeDImage::Url(
                Url::parse("https://example.com/image.png").unwrap(),
            )]),
            ThreeDProvider::Tripo => ThreeDInput::Text("example prompt".into()),
        };
        let request = ThreeDRequest {
            model: test_model(provider),
            input,
            texture: true,
            extra_args: serde_json::from_value(
                json!({"symmetry_mode": "auto", "future_option": {"enabled": true}}),
            )
            .unwrap(),
        }
        .with_polycount(5000)
        .unwrap();
        let server = async {
            for step in 0..2 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let req = read_request(&mut socket).await;
                let response = match (provider, step) {
                    (ThreeDProvider::Meshy, 0) => {
                        assert_eq!(req.line, "post /gateway/openapi/v2/image-to-3d http/1.1");
                        let body: Value = serde_json::from_slice(&req.body).unwrap();
                        assert_eq!(body["symmetry_mode"], "auto");
                        assert_eq!(body["future_option"], json!({"enabled": true}));
                        assert!(body.get("polycount").is_none());
                        match provider {
                            ThreeDProvider::Meshy => {
                                assert_eq!(body["target_polycount"], 5000);
                                assert_eq!(body["should_remesh"], true);
                                assert_eq!(body["topology"], "triangle");
                            }
                            ThreeDProvider::Tripo => assert_eq!(body["face_limit"], 5000),
                        }
                        assert_eq!(body["image_url"], "https://example.com/image.png");
                        assert_eq!(body["should_texture"], true);
                        r#"{"id":"example-task"}"#
                    }
                    (ThreeDProvider::Meshy, _) => {
                        r#"{"status":"SUCCEEDED","output":{"model_urls":{"glb":"https://example.com/model.glb"}}}"#
                    }
                    (ThreeDProvider::Tripo, 0) => {
                        assert_eq!(
                            req.line,
                            "post /gateway/v3/generation/text-to-model http/1.1"
                        );
                        let body: Value = serde_json::from_slice(&req.body).unwrap();
                        assert_eq!(body["symmetry_mode"], "auto");
                        assert_eq!(body["future_option"], json!({"enabled": true}));
                        assert!(body.get("polycount").is_none());
                        match provider {
                            ThreeDProvider::Meshy => {
                                assert_eq!(body["target_polycount"], 5000);
                                assert_eq!(body["should_remesh"], true);
                                assert_eq!(body["topology"], "triangle");
                            }
                            ThreeDProvider::Tripo => assert_eq!(body["face_limit"], 5000),
                        }
                        assert_eq!(body["prompt"], "example prompt");
                        assert_eq!(body["texture"], true);
                        r#"{"code":0,"data":{"task_id":"example-task"}}"#
                    }
                    (ThreeDProvider::Tripo, _) => {
                        r#"{"code":0,"data":{"status":"success","output":{"model_url":"https://example.com/model.glb"}}}"#
                    }
                };
                respond(&mut socket, response).await;
            }
        };
        let run = async {
            let url = client.generate(request, |_| {}).await.unwrap();
            assert_eq!(url.as_str(), "https://example.com/model.glb");
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(run, server);
        })
        .await
        .expect("The local endpoint should complete the task.");
    }
}

#[tokio::test]
async fn multi_image_requests_use_each_providers_native_shape() {
    for provider in [ThreeDProvider::Meshy, ThreeDProvider::Tripo] {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let client = client(provider, &listener);
        let images = [
            "https://example.com/front.png",
            "https://example.com/left.png",
        ]
        .into_iter()
        .map(|url| ThreeDImage::Url(Url::parse(url).unwrap()))
        .collect();
        let request = ThreeDRequest {
            model: test_model(provider),
            input: ThreeDInput::Images(images),
            texture: false,
            extra_args: serde_json::from_value(
                json!({"symmetry_mode": "auto", "future_option": {"enabled": true}}),
            )
            .unwrap(),
        }
        .with_polycount(5000)
        .unwrap();
        let server = async {
            for step in 0..2 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let req = read_request(&mut socket).await;
                let response = match (provider, step) {
                    (ThreeDProvider::Meshy, 0) => {
                        assert_eq!(
                            req.line,
                            "post /gateway/openapi/v2/multi-image-to-3d http/1.1"
                        );
                        let body: Value = serde_json::from_slice(&req.body).unwrap();
                        assert_eq!(body["symmetry_mode"], "auto");
                        assert_eq!(body["future_option"], json!({"enabled": true}));
                        assert!(body.get("polycount").is_none());
                        match provider {
                            ThreeDProvider::Meshy => {
                                assert_eq!(body["target_polycount"], 5000);
                                assert_eq!(body["should_remesh"], true);
                                assert_eq!(body["topology"], "triangle");
                            }
                            ThreeDProvider::Tripo => assert_eq!(body["face_limit"], 5000),
                        }
                        assert_eq!(body["image_urls"].as_array().unwrap().len(), 2);
                        r#"{"id":"example-task"}"#
                    }
                    (ThreeDProvider::Meshy, _) => {
                        r#"{"status":"SUCCEEDED","output":{"model_urls":{"glb":"https://example.com/model.glb"}}}"#
                    }
                    (ThreeDProvider::Tripo, 0) => {
                        assert_eq!(
                            req.line,
                            "post /gateway/v3/generation/multiview-to-model http/1.1"
                        );
                        let body: Value = serde_json::from_slice(&req.body).unwrap();
                        assert_eq!(body["symmetry_mode"], "auto");
                        assert_eq!(body["future_option"], json!({"enabled": true}));
                        assert!(body.get("polycount").is_none());
                        match provider {
                            ThreeDProvider::Meshy => {
                                assert_eq!(body["target_polycount"], 5000);
                                assert_eq!(body["should_remesh"], true);
                                assert_eq!(body["topology"], "triangle");
                            }
                            ThreeDProvider::Tripo => assert_eq!(body["face_limit"], 5000),
                        }
                        assert_eq!(body["inputs"][0]["front"], "https://example.com/front.png");
                        assert_eq!(body["inputs"][1]["left"], "https://example.com/left.png");
                        r#"{"code":0,"data":{"task_id":"example-task"}}"#
                    }
                    (ThreeDProvider::Tripo, _) => {
                        r#"{"code":0,"data":{"status":"success","output":{"model_url":"https://example.com/model.glb"}}}"#
                    }
                };
                respond(&mut socket, response).await;
            }
        };
        let run = async {
            assert!(client.generate(request, |_| {}).await.is_ok());
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(run, server);
        })
        .await
        .expect("The local endpoint should complete the task.");
    }
}

#[tokio::test]
async fn downloads_are_streamed_and_insecure_urls_are_rejected() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let url = format!("http://{}/model", listener.local_addr().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("model.glb");
    let client = ThreeDClient::new(ThreeDProvider::Meshy, "example-key").unwrap();
    let mut file = File::create(&output).await.unwrap();
    assert!(
        client
            .save(&Url::parse(&url).unwrap(), &mut file)
            .await
            .is_err()
    );
    let server = async {
        let (mut socket, _) = listener.accept().await.unwrap();
        let req = read_request(&mut socket).await;
        assert!(!req.headers.contains("authorization:"));
        let data = "example-glb";
        socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: model/gltf-binary\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}", data.len()).as_bytes()).await.unwrap();
    };
    let run = async {
        let response = client.http.get(url).send().await.unwrap();
        write_model(response, &mut file).await.unwrap();
    };
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(run, server);
    })
    .await
    .expect("The local endpoint should complete the download.");
    drop(file);
    assert_eq!(fs::read(output).await.unwrap(), b"example-glb");
}

#[tokio::test]
async fn validates_every_local_image_before_uploading() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.png");
    fs::write(&first, b"image").await.unwrap();
    let missing = dir.path().join("missing.png");
    let client = ThreeDClient::new(ThreeDProvider::Tripo, "example-key")
        .unwrap()
        .with_base_url(Url::parse("https://example.invalid/").unwrap());
    let request = ThreeDRequest {
        model: "tripo:v3.1-20260211".parse().unwrap(),
        input: ThreeDInput::Images(vec![ThreeDImage::File(first), ThreeDImage::File(missing)]),
        texture: false,
        extra_args: Map::new(),
    };
    let error = client.generate(request, |_| {}).await.unwrap_err();
    assert!(error.to_string().contains("cannot read"));
}

#[tokio::test]
async fn rejects_conflicting_fields_before_submitting() {
    let client = ThreeDClient::new(ThreeDProvider::Tripo, "example-key").unwrap();
    let request = ThreeDRequest {
        model: "tripo:v3.1-20260211".parse().unwrap(),
        input: ThreeDInput::Images(vec![ThreeDImage::File(PathBuf::from("missing.png"))]),
        texture: false,
        extra_args: serde_json::from_value(json!({"pbr": true})).unwrap(),
    };
    let error = client.generate(request, |_| {}).await.unwrap_err();
    assert!(error.to_string().contains("pbr requires --texture"));
}

#[test]
fn polycount_ranges_and_conflicts() {
    for (model, extra, min, max) in [
        ("meshy:latest", json!({}), 100, 300000),
        (
            "meshy:meshy-t2",
            json!({"model_type": "smart-topology"}),
            100,
            15000,
        ),
        (
            "meshy:meshy-t2.5",
            json!({"model_type": "smart-topology"}),
            100,
            30000,
        ),
        ("tripo:v2.5-20250123", json!({}), 1, 500000),
        ("tripo:v3.0-20250812", json!({}), 1, 1000000),
        ("tripo:v3.1-20260211", json!({}), 1, 1500000),
        (
            "tripo:v3.1-20260211",
            json!({"geometry_quality": "detailed"}),
            1,
            2000000,
        ),
        ("tripo:v3.1-20260211", json!({"quad": true}), 1, 150000),
        (
            "tripo:v3.1-20260211",
            json!({"smart_low_poly": true}),
            500,
            20000,
        ),
        (
            "tripo:v3.1-20260211",
            json!({"smart_low_poly": true, "quad": true}),
            500,
            10000,
        ),
        ("tripo:P1-20260311", json!({}), 50, 20000),
        ("tripo:P2-20260801", json!({}), 48, 50000),
        ("tripo:P2-20260801", json!({"quad": true}), 48, 25000),
    ] {
        for count in [min - 1, min, max, max + 1] {
            let request = ThreeDRequest {
                model: model.parse().unwrap(),
                input: ThreeDInput::Text("chair".into()),
                texture: false,
                extra_args: serde_json::from_value(extra.clone()).unwrap(),
            };
            let result = request.with_polycount(count);
            if (min..=max).contains(&count) {
                let request = result.unwrap();
                if extra["model_type"] == "smart-topology" {
                    assert!(!request.extra_args.contains_key("should_remesh"));
                }
            } else {
                let error = result.err().unwrap().to_string();
                assert!(
                    error.contains(&format!("between {min} and {max}")),
                    "{error}"
                );
            }
        }
    }
    for (model, extra) in [
        ("meshy:latest", json!({"should_remesh": false})),
        ("meshy:latest", json!({"decimation_mode": 4})),
        ("meshy:latest", json!({"target_polycount": 6000})),
        ("tripo:v3.1-20260211", json!({"face_limit": 6000})),
        (
            "meshy:meshy-t2",
            json!({"model_type": "smart-topology", "topology": "quad"}),
        ),
    ] {
        let request = ThreeDRequest {
            model: model.parse().unwrap(),
            input: ThreeDInput::Text("chair".into()),
            texture: false,
            extra_args: serde_json::from_value(extra).unwrap(),
        };
        assert!(request.with_polycount(5000).is_err());
    }
}

mod meshy_v2 {
    use super::super::meshy_v2::read_limited;
    use super::*;

    const TASK: &str = "0199a8f6-3d27-7c2e-9b41-6e0c5d2f8a13";

    /// Answers one request per entry with its status line and body, then returns the
    /// requests. An empty status drops the connection.
    async fn serve(listener: TcpListener, answers: &[(&str, &str)]) -> Vec<Request> {
        let mut seen = Vec::new();
        for (status, body) in answers {
            let (mut socket, _) = listener.accept().await.unwrap();
            seen.push(read_request(&mut socket).await);
            if status.is_empty() {
                continue;
            }
            socket
                .write_all(
                    format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
        }
        seen
    }

    async fn setup() -> (ThreeDClient, TcpListener) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        (client(ThreeDProvider::Meshy, &listener), listener)
    }

    #[tokio::test]
    async fn starting_posts_the_body_and_reads_the_id() {
        let (client, listener) = setup().await;
        let body = json!({"prompt": "a chest"});
        let created = format!(r#"{{"result":"{TASK}","id":"{TASK}","status":"PENDING"}}"#);
        let answers = [("202 Accepted", created.as_str())];
        let (id, seen) = tokio::join!(
            client.meshy_start("text-to-3d", body.clone()),
            serve(listener, &answers)
        );
        assert_eq!(id.unwrap(), TASK);
        assert_eq!(seen[0].line, "post /gateway/openapi/v2/text-to-3d http/1.1");
        assert!(
            seen[0]
                .headers
                .contains("authorization: bearer example-key\r\n")
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&seen[0].body).unwrap(),
            body
        );
    }

    #[tokio::test]
    async fn waiting_reports_new_progress_once_and_returns_the_output() {
        let (client, listener) = setup().await;
        let half = r#"{"status":"IN_PROGRESS","progress":40}"#;
        let answers = [
            ("200 OK", r#"{"status":"PENDING","progress":0}"#),
            ("200 OK", half),
            ("200 OK", half),
            (
                "200 OK",
                r#"{"status":"SUCCEEDED","progress":100,"consumed_credits":30,"output":{"model_urls":{"glb":"https://example.com/a.glb"}}}"#,
            ),
        ];
        let mut progress = Vec::new();
        let (task, seen) = tokio::join!(
            client.meshy_finish(TASK, |percent| progress.push(percent)),
            serve(listener, &answers)
        );
        let task = task.unwrap();
        assert_eq!(
            seen[0].line,
            format!("get /gateway/openapi/v2/tasks/{TASK} http/1.1")
        );
        assert_eq!(progress, [40]);
        assert_eq!((task.id.as_str(), task.consumed_credits), (TASK, Some(30)));
        assert_eq!(
            task.output["model_urls"]["glb"],
            "https://example.com/a.glb"
        );
    }

    #[tokio::test]
    async fn waiting_outlives_passing_failures() {
        let (client, listener) = setup().await;
        let answers = [
            ("", ""),
            ("503 Service Unavailable", "{}"),
            ("429 Too Many Requests", "{}"),
            ("200 OK", "not json"),
            (
                "200 OK",
                r#"{"status":"SUCCEEDED","consumed_credits":null,"output":{}}"#,
            ),
        ];
        let (task, _) = tokio::join!(client.meshy_finish(TASK, |_| {}), serve(listener, &answers));
        assert_eq!(task.unwrap().consumed_credits, None);
    }

    #[tokio::test]
    async fn waiting_ends_when_meshy_keeps_refusing_and_names_the_task() {
        let (client, listener) = setup().await;
        let gone = ("404 Not Found", "{}");
        let answers = [gone; 3];
        let (task, _) = tokio::join!(client.meshy_finish(TASK, |_| {}), serve(listener, &answers));
        assert!(task.unwrap_err().to_string().contains(TASK));
    }

    #[tokio::test]
    async fn a_failed_task_gives_its_reason() {
        let (client, listener) = setup().await;
        let answers = [(
            "200 OK",
            r#"{"status":"FAILED","task_error":{"type":"invalid_input","code":"x","message":"No character found.","doc_url":null}}"#,
        )];
        let (task, _) = tokio::join!(client.meshy_finish(TASK, |_| {}), serve(listener, &answers));
        let error = task.unwrap_err().to_string();
        assert!(error.contains("refunded: No character found."), "{error}");
    }

    #[tokio::test]
    async fn cancelling_deletes_only_a_task_that_waits() {
        let pending = ("200 OK", r#"{"status":"PENDING"}"#);
        let cases: [(&[(&str, &str)], Stopped); 4] = [
            (&[pending, ("200 OK", "")], Stopped::Refunded),
            (&[pending, ("409 Conflict", "{}")], Stopped::Running),
            (
                &[("200 OK", r#"{"status":"IN_PROGRESS"}"#)],
                Stopped::Running,
            ),
            // Deleting a finished task would destroy what was paid for.
            (&[("200 OK", r#"{"status":"SUCCEEDED"}"#)], Stopped::Ended),
        ];
        for (answers, stopped) in cases {
            let (client, listener) = setup().await;
            let (cancelled, seen) =
                tokio::join!(client.meshy_cancel(TASK), serve(listener, answers));
            assert_eq!(cancelled.unwrap(), stopped);
            assert_eq!(seen[0].line.split(' ').next(), Some("get"));
            if let Some(delete) = seen.get(1) {
                assert_eq!(
                    delete.line,
                    format!("delete /gateway/openapi/v2/tasks/{TASK} http/1.1")
                );
            }
        }
    }

    #[tokio::test]
    async fn a_refusal_keeps_its_status_code_and_message() {
        for (body, code, message) in [
            (
                r#"{"type":"billing","code":"insufficient_credits","message":"Not enough credits.","doc_url":null}"#,
                "insufficient_credits",
                "Not enough credits.",
            ),
            // Text to 3D answers this way before it reads the key.
            (r#"{"message":"Invalid API key"}"#, "", "Invalid API key"),
            ("<html>", "", "it gave no reason"),
        ] {
            let (client, listener) = setup().await;
            let answers = [("402 Payment Required", body)];
            let (started, _) = tokio::join!(
                client.meshy_start("remesh", json!({})),
                serve(listener, &answers)
            );
            let error = started.unwrap_err();
            let refused = error.downcast_ref::<MeshyError>().unwrap();
            assert_eq!(
                (refused.status, &*refused.code, &*refused.message),
                (402, code, message)
            );
        }
    }

    #[tokio::test]
    async fn an_unclear_start_says_it_may_be_charged() {
        for (status, body, unsure) in [
            ("", "", true),
            ("502 Bad Gateway", "<html>", true),
            ("202 Accepted", "not json", true),
            ("400 Bad Request", r#"{"message":"No."}"#, false),
        ] {
            let (client, listener) = setup().await;
            // A dropped connection may be tried again by the HTTP client itself.
            let answers = [(status, body)];
            let started = client.meshy_start("remesh", json!({}));
            let server = async {
                serve(listener, &answers).await;
            };
            let (started, ()) = tokio::join!(started, server);
            let error = started.unwrap_err().to_string();
            assert_eq!(error.contains("may have been made"), unsure, "{error}");
        }
    }

    #[tokio::test]
    async fn a_get_that_is_refused_is_a_meshy_error_too() {
        let (client, listener) = setup().await;
        let answers = [("401 Unauthorized", r#"{"message":"Invalid API key"}"#)];
        let (balance, _) = tokio::join!(
            client.meshy_get("openapi/v2/balance", &[]),
            serve(listener, &answers)
        );
        let error = balance.unwrap_err();
        assert_eq!(error.downcast_ref::<MeshyError>().unwrap().status, 401);
    }

    #[tokio::test]
    async fn downloads_use_https_send_no_key_and_stop_at_the_limit() {
        let (client, listener) = setup().await;
        let url: Url = format!("http://{}/a.glb", listener.local_addr().unwrap())
            .parse()
            .unwrap();
        assert!(client.meshy_download(&url, 10).await.is_err());
        for (max, whole) in [(5, true), (4, false)] {
            let answers = [("200 OK", "model")];
            let (client, listener) = setup().await;
            let url = format!("http://{}/a.glb", listener.local_addr().unwrap());
            let (read, seen) = tokio::join!(
                async { read_limited(client.http.get(url).send().await.unwrap(), max).await },
                serve(listener, &answers)
            );
            assert_eq!(read.ok(), whole.then(|| b"model".to_vec()));
            assert!(!seen[0].headers.contains("authorization:"));
        }
    }
}
