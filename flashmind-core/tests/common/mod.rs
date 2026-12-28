//! An agent on a scripted model, with one tool that records its calls.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use flashmind_core::Agent;
use flashmind_types::tool::ToolResult;
use flashmind_types::{
    CompletionRequest, CompletionStream, LlmProvider, Provider, StreamEvent, Tool, ToolContext,
    ToolRegistry,
};
use futures_util::stream;
use serde_json::{Value, json};

pub struct ScriptedProvider {
    responses: Mutex<VecDeque<Vec<StreamEvent>>>,
    pub requests: Mutex<Vec<CompletionRequest>>,
}

#[async_trait]
impl LlmProvider for ScriptedProvider {
    fn name(&self) -> &str {
        "example"
    }

    fn provider(&self) -> Provider {
        Provider::Ollama
    }

    fn complete(&self, request: CompletionRequest) -> CompletionStream {
        self.requests.lock().unwrap().push(request);
        let response = self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("The test supplies every expected model response.");
        Box::pin(stream::iter(response.into_iter().map(Ok)))
    }
}

struct ChangeTool(Arc<Mutex<Vec<Value>>>);

#[async_trait]
impl Tool for ChangeTool {
    fn name(&self) -> &str {
        "change"
    }

    fn description(&self) -> &str {
        "Change example state."
    }

    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"text": {"type": "string"}}})
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        self.0.lock().unwrap().push(ctx.args);
        Ok(ToolResult::success(
            ctx.tool_call_id,
            "Changed example state.",
        ))
    }
}

pub struct Setup {
    pub agent: Agent,
    pub provider: Arc<ScriptedProvider>,
    pub executed: Arc<Mutex<Vec<Value>>>,
}

pub fn setup(responses: Vec<Vec<StreamEvent>>) -> Setup {
    let provider = Arc::new(ScriptedProvider {
        responses: Mutex::new(responses.into()),
        requests: Mutex::new(Vec::new()),
    });
    let executed = Arc::new(Mutex::new(Vec::new()));
    let mut tools = ToolRegistry::new();
    tools.register(Arc::new(ChangeTool(executed.clone())));
    Setup {
        agent: Agent::builder(provider.clone()).tools(tools).build_sync(),
        provider,
        executed,
    }
}
