//! Kubernetes `Tool` trait implementations.
//!
//! Eleven tools covering pods, deployments, services, events, manifests,
//! scaling, deletion, and exec — modeled after common `kubectl` workflows.

use std::cmp::Reverse;
use std::fmt::Write;
use std::sync::Arc;

use async_trait::async_trait;
use k8s_openapi::api::apps::v1::Deployment;
use k8s_openapi::api::core::v1::{Event, Pod, Service};
use kube::Client;
use kube::api::{
    Api, DeleteParams, DynamicObject, GroupVersionKind, ListParams, LogParams, Patch, PatchParams,
};
use kube::discovery::Scope;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt};
use tracing::debug;

use flashmind_types::Tool;
use flashmind_types::tool::{ToolContext, ToolResult, parse_args};

use super::types;

fn text_arg<'a>(args: &'a Value, key: &str, default: &'a str) -> &'a str {
    args.get(key).and_then(Value::as_str).unwrap_or(default)
}

// ---------------------------------------------------------------------------
// k8s_list_pods
// ---------------------------------------------------------------------------

/// List pods in a namespace, formatted like `kubectl get pods`.
pub struct K8sListPodsTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListPodsArgs {
    namespace: Option<String>,
    label_selector: Option<String>,
}

#[async_trait]
impl Tool for K8sListPodsTool {
    fn name(&self) -> &str {
        "k8s_list_pods"
    }

    fn description(&self) -> &str {
        "List Kubernetes pods in a namespace. Returns a table with name, ready \
         containers, status, restarts, and age."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace (defaults to configured namespace)"
                },
                "label_selector": {
                    "type": "string",
                    "description": "Label selector to filter pods (e.g. app=nginx)"
                }
            }
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: ListPodsArgs = parse_args(self.name(), ctx.args)?;
        let ns = args.namespace.as_deref().unwrap_or(&self.default_namespace);
        debug!(namespace = ns, "k8s_list_pods");

        let api: Api<Pod> = Api::namespaced((*self.client).clone(), ns);
        let mut lp = ListParams::default();
        if let Some(sel) = &args.label_selector {
            lp = lp.labels(sel);
        }
        let pods = api.list(&lp).await?;

        let mut out = String::new();
        let _ = writeln!(out, "NAME\tREADY\tSTATUS\tRESTARTS\tAGE");
        for pod in &pods.items {
            let name = pod.metadata.name.as_deref().unwrap_or("<unknown>");
            let (ready, total) = types::container_ready_count(pod);
            let status = types::pod_status(pod);
            let restarts = types::total_restarts(pod);
            let age = types::age(pod.metadata.creation_timestamp.as_ref());
            let _ = writeln!(out, "{name}\t{ready}/{total}\t{status}\t{restarts}\t{age}");
        }

        if pods.items.is_empty() {
            out.push_str("No pods found.");
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, args: &Value) -> String {
        let ns = text_arg(args, "namespace", &self.default_namespace);
        format!("Listing pods in {ns}")
    }
}

// ---------------------------------------------------------------------------
// k8s_get_pod
// ---------------------------------------------------------------------------

/// Get detailed information about a single pod.
pub struct K8sGetPodTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GetPodArgs {
    name: String,
    namespace: Option<String>,
}

#[async_trait]
impl Tool for K8sGetPodTool {
    fn name(&self) -> &str {
        "k8s_get_pod"
    }

    fn description(&self) -> &str {
        "Get detailed information about a Kubernetes pod including status, \
         conditions, containers, and recent events."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Pod name"
                },
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace (defaults to configured namespace)"
                }
            },
            "required": ["name"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: GetPodArgs = parse_args(self.name(), ctx.args)?;
        let ns = args.namespace.as_deref().unwrap_or(&self.default_namespace);
        debug!(pod = %args.name, namespace = ns, "k8s_get_pod");

        let api: Api<Pod> = Api::namespaced((*self.client).clone(), ns);
        let pod = api.get(&args.name).await?;

        let mut out = String::new();
        let name = pod.metadata.name.as_deref().unwrap_or("<unknown>");
        let namespace = pod.metadata.namespace.as_deref().unwrap_or(ns);
        let status = types::pod_status(&pod);
        let age = types::age(pod.metadata.creation_timestamp.as_ref());

        let _ = writeln!(out, "Name:      {name}");
        let _ = writeln!(out, "Namespace: {namespace}");
        let _ = writeln!(out, "Status:    {status}");
        let _ = writeln!(out, "Age:       {age}");

        // Node
        if let Some(spec) = &pod.spec
            && let Some(node) = &spec.node_name
        {
            let _ = writeln!(out, "Node:      {node}");
        }

        // Conditions
        if let Some(status) = &pod.status
            && let Some(conditions) = &status.conditions
        {
            let _ = writeln!(out, "\nConditions:");
            for cond in conditions {
                let _ = writeln!(out, "  {}: {}", cond.type_, cond.status);
            }
        }

        // Containers
        if let Some(spec) = &pod.spec {
            let _ = writeln!(out, "\nContainers:");
            for container in &spec.containers {
                let _ = writeln!(out, "  {}:", container.name);
                let _ = writeln!(
                    out,
                    "    Image: {}",
                    container.image.as_deref().unwrap_or("—")
                );

                // State from status
                if let Some(pod_status) = &pod.status
                    && let Some(statuses) = &pod_status.container_statuses
                    && let Some(cs) = statuses.iter().find(|s| s.name == container.name)
                {
                    let state_str = if let Some(state) = &cs.state {
                        if state.running.is_some() {
                            "Running".to_string()
                        } else if let Some(w) = &state.waiting {
                            format!("Waiting ({})", w.reason.as_deref().unwrap_or("unknown"))
                        } else if let Some(t) = &state.terminated {
                            format!("Terminated ({})", t.reason.as_deref().unwrap_or("unknown"))
                        } else {
                            "Unknown".to_string()
                        }
                    } else {
                        "Unknown".to_string()
                    };
                    let _ = writeln!(out, "    State: {state_str}");
                    let _ = writeln!(out, "    Restarts: {}", cs.restart_count);
                }
            }
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, args: &Value) -> String {
        let name = text_arg(args, "name", "unknown");
        format!("Getting pod {name}")
    }
}

// ---------------------------------------------------------------------------
// k8s_pod_logs
// ---------------------------------------------------------------------------

/// Retrieve logs from a pod container.
pub struct K8sPodLogsTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PodLogsArgs {
    name: String,
    namespace: Option<String>,
    container: Option<String>,
    tail_lines: Option<i64>,
    since_seconds: Option<i64>,
}

#[async_trait]
impl Tool for K8sPodLogsTool {
    fn name(&self) -> &str {
        "k8s_pod_logs"
    }

    fn description(&self) -> &str {
        "Retrieve logs from a Kubernetes pod. Optionally specify a container, \
         tail lines, or a time window."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Pod name"
                },
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace (defaults to configured namespace)"
                },
                "container": {
                    "type": "string",
                    "description": "Container name (required for multi-container pods)"
                },
                "tail_lines": {
                    "type": "integer",
                    "description": "Number of recent log lines to return (default 100)"
                },
                "since_seconds": {
                    "type": "integer",
                    "description": "Only return logs from the last N seconds"
                }
            },
            "required": ["name"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: PodLogsArgs = parse_args(self.name(), ctx.args)?;
        let ns = args.namespace.as_deref().unwrap_or(&self.default_namespace);
        debug!(pod = %args.name, namespace = ns, "k8s_pod_logs");

        let api: Api<Pod> = Api::namespaced((*self.client).clone(), ns);
        let lp = LogParams {
            container: args.container.clone(),
            tail_lines: Some(args.tail_lines.unwrap_or(100)),
            since_seconds: args.since_seconds,
            ..Default::default()
        };
        let logs = api.logs(&args.name, &lp).await?;

        // Truncate very large logs.
        const MAX_CHARS: usize = 50_000;
        let out = if logs.len() > MAX_CHARS {
            let start = logs.ceil_char_boundary(logs.len() - MAX_CHARS);
            format!("[truncated to {MAX_CHARS} chars]\n{}", &logs[start..])
        } else if logs.is_empty() {
            "No logs found.".into()
        } else {
            logs
        };

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, args: &Value) -> String {
        let name = text_arg(args, "name", "unknown");
        format!("Fetching logs for pod {name}")
    }
}

// ---------------------------------------------------------------------------
// k8s_list_deployments
// ---------------------------------------------------------------------------

/// List deployments in a namespace, formatted like `kubectl get deployments`.
pub struct K8sListDeploymentsTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListDeploymentsArgs {
    namespace: Option<String>,
    label_selector: Option<String>,
}

#[async_trait]
impl Tool for K8sListDeploymentsTool {
    fn name(&self) -> &str {
        "k8s_list_deployments"
    }

    fn description(&self) -> &str {
        "List Kubernetes deployments in a namespace. Returns a table with name, \
         ready replicas, up-to-date, available, and age."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace (defaults to configured namespace)"
                },
                "label_selector": {
                    "type": "string",
                    "description": "Label selector to filter deployments (e.g. app=nginx)"
                }
            }
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: ListDeploymentsArgs = parse_args(self.name(), ctx.args)?;
        let ns = args.namespace.as_deref().unwrap_or(&self.default_namespace);
        debug!(namespace = ns, "k8s_list_deployments");

        let api: Api<Deployment> = Api::namespaced((*self.client).clone(), ns);
        let mut lp = ListParams::default();
        if let Some(sel) = &args.label_selector {
            lp = lp.labels(sel);
        }
        let deployments = api.list(&lp).await?;

        let mut out = String::new();
        let _ = writeln!(out, "NAME\tREADY\tUP-TO-DATE\tAVAILABLE\tAGE");
        for dep in &deployments.items {
            let name = dep.metadata.name.as_deref().unwrap_or("<unknown>");
            let status = dep.status.as_ref();
            let desired = dep.spec.replicas.unwrap_or(0);
            let ready = status.and_then(|s| s.ready_replicas).unwrap_or(0);
            let up_to_date = status.and_then(|s| s.updated_replicas).unwrap_or(0);
            let available = status.and_then(|s| s.available_replicas).unwrap_or(0);
            let age = types::age(dep.metadata.creation_timestamp.as_ref());
            let _ = writeln!(
                out,
                "{name}\t{ready}/{desired}\t{up_to_date}\t{available}\t{age}"
            );
        }

        if deployments.items.is_empty() {
            out.push_str("No deployments found.");
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, args: &Value) -> String {
        let ns = text_arg(args, "namespace", &self.default_namespace);
        format!("Listing deployments in {ns}")
    }
}

// ---------------------------------------------------------------------------
// k8s_get_deployment
// ---------------------------------------------------------------------------

/// Get detailed information about a single deployment.
pub struct K8sGetDeploymentTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GetDeploymentArgs {
    name: String,
    namespace: Option<String>,
}

#[async_trait]
impl Tool for K8sGetDeploymentTool {
    fn name(&self) -> &str {
        "k8s_get_deployment"
    }

    fn description(&self) -> &str {
        "Get detailed information about a Kubernetes deployment including \
         strategy, replicas, conditions, and container specs."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Deployment name"
                },
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace (defaults to configured namespace)"
                }
            },
            "required": ["name"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: GetDeploymentArgs = parse_args(self.name(), ctx.args)?;
        let ns = args.namespace.as_deref().unwrap_or(&self.default_namespace);
        debug!(deployment = %args.name, namespace = ns, "k8s_get_deployment");

        let api: Api<Deployment> = Api::namespaced((*self.client).clone(), ns);
        let dep = api.get(&args.name).await?;

        let mut out = String::new();
        let name = dep.metadata.name.as_deref().unwrap_or("<unknown>");
        let namespace = dep.metadata.namespace.as_deref().unwrap_or(ns);
        let age = types::age(dep.metadata.creation_timestamp.as_ref());

        let _ = writeln!(out, "Name:      {name}");
        let _ = writeln!(out, "Namespace: {namespace}");
        let _ = writeln!(out, "Age:       {age}");

        // Replicas
        {
            let spec = &dep.spec;
            let desired = spec.replicas.unwrap_or(1);
            let _ = writeln!(out, "Replicas:  {desired} desired");

            // Strategy
            if let Some(strategy) = &spec.strategy {
                let strat_type = strategy.type_.as_deref().unwrap_or("RollingUpdate");
                let _ = writeln!(out, "Strategy:  {strat_type}");
            }
        }

        // Status
        if let Some(status) = &dep.status {
            let ready = status.ready_replicas.unwrap_or(0);
            let available = status.available_replicas.unwrap_or(0);
            let updated = status.updated_replicas.unwrap_or(0);
            let _ = writeln!(
                out,
                "Status:    {ready} ready, {available} available, {updated} up-to-date"
            );

            // Conditions
            if let Some(conditions) = &status.conditions {
                let _ = writeln!(out, "\nConditions:");
                for cond in conditions {
                    let _ = writeln!(
                        out,
                        "  {}: {} ({})",
                        cond.type_.as_deref().unwrap_or("<unknown>"),
                        cond.status.as_deref().unwrap_or("<unknown>"),
                        cond.reason.as_deref().unwrap_or("—"),
                    );
                }
            }
        }

        // Containers in the template
        if let Some(template_spec) = &dep.spec.template.spec {
            let _ = writeln!(out, "\nContainers:");
            for container in &template_spec.containers {
                let _ = writeln!(out, "  {}:", container.name);
                let _ = writeln!(
                    out,
                    "    Image: {}",
                    container.image.as_deref().unwrap_or("—")
                );
                if let Some(ports) = &container.ports {
                    let port_strs: Vec<String> = ports
                        .iter()
                        .map(|p| {
                            let proto = p.protocol.as_deref().unwrap_or("TCP");
                            format!("{}/{proto}", p.container_port)
                        })
                        .collect();
                    let _ = writeln!(out, "    Ports: {}", port_strs.join(", "));
                }
            }
        }

        // Labels
        if let Some(labels) = &dep.metadata.labels
            && !labels.is_empty()
        {
            let _ = writeln!(out, "\nLabels:");
            for (k, v) in labels {
                let _ = writeln!(out, "  {k}={v}");
            }
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, args: &Value) -> String {
        let name = text_arg(args, "name", "unknown");
        format!("Getting deployment {name}")
    }
}

// ---------------------------------------------------------------------------
// k8s_list_services
// ---------------------------------------------------------------------------

/// List services in a namespace, formatted like `kubectl get svc`.
pub struct K8sListServicesTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListServicesArgs {
    namespace: Option<String>,
}

#[async_trait]
impl Tool for K8sListServicesTool {
    fn name(&self) -> &str {
        "k8s_list_services"
    }

    fn description(&self) -> &str {
        "List Kubernetes services in a namespace. Returns a table with name, \
         type, cluster IP, external IP, ports, and age."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace (defaults to configured namespace)"
                }
            }
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: ListServicesArgs = parse_args(self.name(), ctx.args)?;
        let ns = args.namespace.as_deref().unwrap_or(&self.default_namespace);
        debug!(namespace = ns, "k8s_list_services");

        let api: Api<Service> = Api::namespaced((*self.client).clone(), ns);
        let services = api.list(&ListParams::default()).await?;

        let mut out = String::new();
        let _ = writeln!(out, "NAME\tTYPE\tCLUSTER-IP\tEXTERNAL-IP\tPORTS\tAGE");
        for svc in &services.items {
            let name = svc.metadata.name.as_deref().unwrap_or("<unknown>");
            let spec = svc.spec.as_ref();
            let svc_type = spec.and_then(|s| s.type_.as_deref()).unwrap_or("ClusterIP");
            let cluster_ip = spec
                .and_then(|s| s.cluster_ip.as_deref())
                .unwrap_or("<none>");
            let external_ip = spec
                .and_then(|s| s.external_ips.as_ref())
                .and_then(|ips| {
                    if ips.is_empty() {
                        None
                    } else {
                        Some(ips.join(","))
                    }
                })
                .or_else(|| {
                    svc.status
                        .as_ref()
                        .and_then(|s| s.load_balancer.as_ref())
                        .and_then(|lb| lb.ingress.as_ref())
                        .and_then(|ingress| {
                            let ips: Vec<String> = ingress
                                .iter()
                                .filter_map(|i| i.ip.clone().or_else(|| i.hostname.clone()))
                                .collect();
                            if ips.is_empty() {
                                None
                            } else {
                                Some(ips.join(","))
                            }
                        })
                })
                .unwrap_or_else(|| "<none>".into());
            let ports = spec
                .and_then(|s| s.ports.as_ref())
                .map(|ports| {
                    ports
                        .iter()
                        .map(|p| {
                            let proto = p.protocol.as_deref().unwrap_or("TCP");
                            if let Some(np) = p.node_port {
                                format!("{}:{np}/{proto}", p.port)
                            } else {
                                format!("{}/{proto}", p.port)
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_else(|| "<none>".into());
            let age = types::age(svc.metadata.creation_timestamp.as_ref());
            let _ = writeln!(
                out,
                "{name}\t{svc_type}\t{cluster_ip}\t{external_ip}\t{ports}\t{age}"
            );
        }

        if services.items.is_empty() {
            out.push_str("No services found.");
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, args: &Value) -> String {
        let ns = text_arg(args, "namespace", &self.default_namespace);
        format!("Listing services in {ns}")
    }
}

// ---------------------------------------------------------------------------
// k8s_list_events
// ---------------------------------------------------------------------------

/// List recent events in a namespace.
pub struct K8sListEventsTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListEventsArgs {
    namespace: Option<String>,
}

#[async_trait]
impl Tool for K8sListEventsTool {
    fn name(&self) -> &str {
        "k8s_list_events"
    }

    fn description(&self) -> &str {
        "List recent Kubernetes events in a namespace. Shows the last 50 events \
         with timestamp, type, reason, object, and message."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace (defaults to configured namespace)"
                }
            }
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: ListEventsArgs = parse_args(self.name(), ctx.args)?;
        let ns = args.namespace.as_deref().unwrap_or(&self.default_namespace);
        debug!(namespace = ns, "k8s_list_events");

        let api: Api<Event> = Api::namespaced((*self.client).clone(), ns);
        let events = api.list(&ListParams::default()).await?;

        let mut items: Vec<&Event> = events.items.iter().collect();
        // Sort by last timestamp descending, take last 50.
        items.sort_by_key(|e| Reverse(types::event_time(e).map(|t| t.0)));
        items.truncate(50);

        let mut out = String::new();
        let _ = writeln!(out, "LAST SEEN\tTYPE\tREASON\tOBJECT\tMESSAGE");
        for event in &items {
            let last_seen = types::age(types::event_time(event));
            let type_ = event.type_.as_deref().unwrap_or("Normal");
            let reason = event.reason.as_deref().unwrap_or("—");
            let object = event.involved_object.name.as_deref().unwrap_or("<unknown>");
            let kind = event.involved_object.kind.as_deref().unwrap_or("");
            let message = event.message.as_deref().unwrap_or("");
            let _ = writeln!(
                out,
                "{last_seen}\t{type_}\t{reason}\t{kind}/{object}\t{message}"
            );
        }

        if items.is_empty() {
            out.push_str("No events found.");
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, args: &Value) -> String {
        let ns = text_arg(args, "namespace", &self.default_namespace);
        format!("Listing events in {ns}")
    }
}

// ---------------------------------------------------------------------------
// k8s_apply_manifest
// ---------------------------------------------------------------------------

/// Apply a YAML or JSON manifest using server-side apply.
pub struct K8sApplyManifestTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ApplyManifestArgs {
    manifest: String,
}

/// The API of `gvk`, and the namespace it uses, which is `None` for a
/// cluster-wide kind. The cluster says which one it is, so this also works for
/// custom resources.
async fn api_for(
    client: &Client,
    gvk: &GroupVersionKind,
    namespace: &str,
) -> anyhow::Result<(Api<DynamicObject>, Option<String>)> {
    let (resource, capabilities) = kube::discovery::pinned_kind(client, gvk).await?;
    Ok(match capabilities.scope {
        Scope::Cluster => (Api::all_with(client.clone(), &resource), None),
        Scope::Namespaced => (
            Api::namespaced_with(client.clone(), namespace, &resource),
            Some(namespace.to_string()),
        ),
    })
}

/// Reads YAML, or JSON that YAML does not take, such as JSON with tabs.
fn parse_manifest(manifest: &str) -> anyhow::Result<DynamicObject> {
    serde_yaml::from_str(manifest).or_else(|yaml_error| {
        serde_json::from_str(manifest).map_err(|json_error| {
            if manifest.trim_start().starts_with('{') {
                anyhow::anyhow!("Failed to parse manifest: {json_error}")
            } else {
                anyhow::anyhow!("Failed to parse manifest: {yaml_error}")
            }
        })
    })
}

#[async_trait]
impl Tool for K8sApplyManifestTool {
    fn name(&self) -> &str {
        "k8s_apply_manifest"
    }

    fn description(&self) -> &str {
        "Apply a Kubernetes manifest (YAML or JSON) using server-side apply. \
         The manifest must include apiVersion, kind, and metadata."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "manifest": {
                    "type": "string",
                    "description": "Kubernetes resource manifest in YAML or JSON format"
                }
            },
            "required": ["manifest"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: ApplyManifestArgs = parse_args(self.name(), ctx.args)?;
        debug!("k8s_apply_manifest");

        // Parse the manifest into a DynamicObject.
        let resource = parse_manifest(&args.manifest)?;

        // Extract type metadata to build the API resource.
        let types = resource
            .types
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Manifest must include apiVersion and kind"))?;

        let gvk = GroupVersionKind::try_from(types)?;

        let name = resource
            .metadata
            .name
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Manifest must include metadata.name"))?;

        let ns = resource
            .metadata
            .namespace
            .as_deref()
            .unwrap_or(&self.default_namespace);

        let (api, scope) = api_for(&self.client, &gvk, ns).await?;

        let pp = PatchParams::apply("flashmind").force();
        let result = api.patch(name, &pp, &Patch::Apply(&resource)).await?;

        let kind = &types.kind;
        let result_name = result.metadata.name.as_deref().unwrap_or(name);
        let place = match scope {
            Some(ns) => format!(
                "in namespace {}",
                result.metadata.namespace.as_deref().unwrap_or(&ns)
            ),
            None => "cluster-wide".to_string(),
        };

        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("{kind}/{result_name} applied {place}"),
        ))
    }

    fn humanize(&self, _args: &Value) -> String {
        "Applying Kubernetes manifest".into()
    }
}

// ---------------------------------------------------------------------------
// k8s_delete_resource
// ---------------------------------------------------------------------------

/// Delete a Kubernetes resource by kind and name.
pub struct K8sDeleteResourceTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteResourceArgs {
    kind: String,
    name: String,
    namespace: Option<String>,
}

/// Map a user-friendly kind name to (group, version, kind).
fn kind_to_gvk(kind: &str) -> anyhow::Result<kube::api::GroupVersionKind> {
    let (group, version, k) = match kind.to_lowercase().as_str() {
        "pod" | "pods" => ("", "v1", "Pod"),
        "service" | "services" | "svc" => ("", "v1", "Service"),
        "deployment" | "deployments" | "deploy" => ("apps", "v1", "Deployment"),
        "statefulset" | "statefulsets" | "sts" => ("apps", "v1", "StatefulSet"),
        "daemonset" | "daemonsets" | "ds" => ("apps", "v1", "DaemonSet"),
        "replicaset" | "replicasets" | "rs" => ("apps", "v1", "ReplicaSet"),
        "configmap" | "configmaps" | "cm" => ("", "v1", "ConfigMap"),
        "secret" | "secrets" => ("", "v1", "Secret"),
        "namespace" | "namespaces" | "ns" => ("", "v1", "Namespace"),
        "job" | "jobs" => ("batch", "v1", "Job"),
        "cronjob" | "cronjobs" => ("batch", "v1", "CronJob"),
        "ingress" | "ingresses" | "ing" => ("networking.k8s.io", "v1", "Ingress"),
        "persistentvolumeclaim" | "persistentvolumeclaims" | "pvc" => {
            ("", "v1", "PersistentVolumeClaim")
        }
        other => {
            return Err(anyhow::anyhow!(
                "Unknown resource kind: {other}. Supported: pod, service, deployment, \
                 statefulset, daemonset, replicaset, configmap, secret, namespace, \
                 job, cronjob, ingress, pvc"
            ));
        }
    };
    Ok(kube::api::GroupVersionKind::gvk(group, version, k))
}

#[async_trait]
impl Tool for K8sDeleteResourceTool {
    fn name(&self) -> &str {
        "k8s_delete_resource"
    }

    fn description(&self) -> &str {
        "Delete a Kubernetes resource by kind and name. Supports pods, \
         deployments, services, statefulsets, configmaps, secrets, jobs, \
         cronjobs, ingresses, and PVCs."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "kind": {
                    "type": "string",
                    "description": "Resource kind (e.g. pod, deployment, service, configmap)"
                },
                "name": {
                    "type": "string",
                    "description": "Resource name"
                },
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace (defaults to configured namespace)"
                }
            },
            "required": ["kind", "name"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: DeleteResourceArgs = parse_args(self.name(), ctx.args)?;
        let ns = args.namespace.as_deref().unwrap_or(&self.default_namespace);
        debug!(kind = %args.kind, name = %args.name, namespace = ns, "k8s_delete_resource");

        let gvk = kind_to_gvk(&args.kind)?;
        let (api, scope) = api_for(&self.client, &gvk, ns).await?;

        api.delete(&args.name, &DeleteParams::default()).await?;

        let place = scope.map_or(String::new(), |ns| format!(" from namespace {ns}"));
        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("{}/{} deleted{place}", args.kind, args.name),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let kind = text_arg(args, "kind", "resource");
        let name = text_arg(args, "name", "unknown");
        format!("Deleting {kind}/{name}")
    }
}

// ---------------------------------------------------------------------------
// k8s_scale_deployment
// ---------------------------------------------------------------------------

/// Scale a deployment to a given number of replicas.
pub struct K8sScaleDeploymentTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScaleDeploymentArgs {
    name: String,
    namespace: Option<String>,
    replicas: i32,
}

#[async_trait]
impl Tool for K8sScaleDeploymentTool {
    fn name(&self) -> &str {
        "k8s_scale_deployment"
    }

    fn description(&self) -> &str {
        "Scale a Kubernetes deployment to a specified number of replicas."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Deployment name"
                },
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace (defaults to configured namespace)"
                },
                "replicas": {
                    "type": "integer",
                    "description": "Desired number of replicas"
                }
            },
            "required": ["name", "replicas"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: ScaleDeploymentArgs = parse_args(self.name(), ctx.args)?;
        let ns = args.namespace.as_deref().unwrap_or(&self.default_namespace);
        debug!(
            deployment = %args.name,
            namespace = ns,
            replicas = args.replicas,
            "k8s_scale_deployment"
        );

        let api: Api<Deployment> = Api::namespaced((*self.client).clone(), ns);
        let patch = json!({
            "spec": {
                "replicas": args.replicas
            }
        });
        api.patch(&args.name, &PatchParams::default(), &Patch::Merge(patch))
            .await?;

        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!(
                "Deployment {} scaled to {} replicas in namespace {ns}",
                args.name, args.replicas
            ),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let name = text_arg(args, "name", "unknown");
        let replicas = args.get("replicas").and_then(|v| v.as_i64()).unwrap_or(0);
        format!("Scaling {name} to {replicas} replicas")
    }
}

// ---------------------------------------------------------------------------
// k8s_exec_in_pod
// ---------------------------------------------------------------------------

/// Execute a command inside a running pod container.
pub struct K8sExecInPodTool {
    /// Shared Kubernetes API client.
    pub client: Arc<Client>,
    /// Fallback namespace when the caller omits one.
    pub default_namespace: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExecInPodArgs {
    name: String,
    namespace: Option<String>,
    container: Option<String>,
    command: Vec<String>,
}

/// Everything a stream of an exec prints, or nothing when it is not attached.
async fn read_output(stream: Option<impl AsyncRead + Unpin>) -> anyhow::Result<String> {
    let mut buf = Vec::new();
    if let Some(mut stream) = stream {
        stream.read_to_end(&mut buf).await?;
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

#[async_trait]
impl Tool for K8sExecInPodTool {
    fn name(&self) -> &str {
        "k8s_exec_in_pod"
    }

    fn description(&self) -> &str {
        "Execute a command inside a running Kubernetes pod. Returns combined \
         stdout and stderr output."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Pod name"
                },
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace (defaults to configured namespace)"
                },
                "container": {
                    "type": "string",
                    "description": "Container name (required for multi-container pods)"
                },
                "command": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Command to execute as an array (e.g. [\"ls\", \"-la\"])"
                }
            },
            "required": ["name", "command"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::success(ctx.tool_call_id, "Cancelled."));
        }
        let args: ExecInPodArgs = parse_args(self.name(), ctx.args)?;
        let ns = args.namespace.as_deref().unwrap_or(&self.default_namespace);
        debug!(
            pod = %args.name,
            namespace = ns,
            command = ?args.command,
            "k8s_exec_in_pod"
        );

        let api: Api<Pod> = Api::namespaced((*self.client).clone(), ns);
        let mut ap = kube::api::AttachParams::default().stdout(true).stderr(true);
        if let Some(container) = &args.container {
            ap = ap.container(container);
        }

        let mut attached = api.exec(&args.name, &args.command, &ap).await?;

        let stdout = read_output(attached.stdout()).await?;
        let stderr = read_output(attached.stderr()).await?;

        attached.join().await?;

        let mut out = stdout;
        if !stderr.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            let _ = write!(out, "[stderr]\n{stderr}");
        }
        if out.is_empty() {
            out.push_str("Command completed with no output.");
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, args: &Value) -> String {
        let name = text_arg(args, "name", "unknown");
        let cmd = args
            .get("command")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_else(|| "...".into());
        format!("Executing `{cmd}` in pod {name}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;
    use tokio_util::sync::CancellationToken;

    /// A client of an API server that knows namespaces and pods, answers every
    /// other request with an object, and sends the request lines it gets.
    async fn fake_cluster() -> (Arc<Client>, tokio::sync::mpsc::UnboundedReceiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let mut request = vec![0; 8192];
                let read = stream.read(&mut request).await.unwrap();
                let request = String::from_utf8_lossy(&request[..read]);
                let line = request.lines().next().unwrap_or_default().to_string();
                let body = if line.starts_with("GET /api/v1 ") {
                    json!({"kind": "APIResourceList", "groupVersion": "v1", "resources": [
                        {"name": "namespaces", "singularName": "", "namespaced": false,
                         "kind": "Namespace", "verbs": ["delete", "patch"]},
                        {"name": "pods", "singularName": "", "namespaced": true,
                         "kind": "Pod", "verbs": ["delete", "patch"]},
                    ]})
                } else {
                    json!({"apiVersion": "v1", "kind": "Any", "metadata": {"name": "sample"}})
                }
                .to_string();
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                     Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(reply.as_bytes()).await.unwrap();
                let _ = sender.send(line);
            }
        });
        let config = kube::Config::new(url.parse().unwrap());
        (Arc::new(Client::try_from(config).unwrap()), receiver)
    }

    #[tokio::test]
    async fn apply_and_delete_use_the_scope_of_the_kind() {
        let (client, mut requests) = fake_cluster().await;
        let apply = K8sApplyManifestTool {
            client: client.clone(),
            default_namespace: "work".into(),
        };
        let delete = K8sDeleteResourceTool {
            client,
            default_namespace: "work".into(),
        };
        let cancel = CancellationToken::new();
        for (kind, path) in [
            ("Namespace", "/api/v1/namespaces/sample"),
            ("Pod", "/api/v1/namespaces/work/pods/sample"),
        ] {
            let manifest = format!("apiVersion: v1\nkind: {kind}\nmetadata:\n  name: sample\n");
            for (tool, args, verb) in [
                (&apply as &dyn Tool, json!({"manifest": manifest}), "PATCH"),
                (&delete, json!({"kind": kind, "name": "sample"}), "DELETE"),
            ] {
                let ctx = ToolContext::new("id", args, None, &cancel);
                let result = tool.execute(ctx).await.unwrap();
                assert_eq!(result.output().contains("namespace work"), kind == "Pod");
                let mut line = requests.recv().await.unwrap();
                while line.starts_with("GET ") {
                    line = requests.recv().await.unwrap();
                }
                let target = line.split([' ', '?']).nth(1).unwrap();
                assert_eq!((line.split(' ').next(), target), (Some(verb), path));
            }
        }
    }

    #[test]
    fn manifest_errors_name_the_problem_in_the_given_format() {
        let error = |manifest| parse_manifest(manifest).unwrap_err().to_string();
        assert!(error("kind: Pod\n  name: a: b\n").contains("mapping values are not allowed"));
        assert!(error("{\"kind\": \"Pod\",}x").contains("trailing comma"));
        // YAML does not take tabs as indentation, JSON does.
        assert!(parse_manifest("{\n\t\"metadata\": {}\n}").is_ok());
    }
}

#[cfg(test)]
mod parameter_regression_tests {
    #[test]
    fn k8s_list_pods_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::ListPodsArgs>(serde_json::json!({}));
    }

    #[test]
    fn k8s_get_pod_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::GetPodArgs>(
            serde_json::json!({"name": "sample"}),
        );
    }

    #[test]
    fn k8s_pod_logs_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::PodLogsArgs>(
            serde_json::json!({"name": "sample"}),
        );
    }

    #[test]
    fn k8s_list_deployments_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::ListDeploymentsArgs>(serde_json::json!({}));
    }

    #[test]
    fn k8s_get_deployment_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::GetDeploymentArgs>(
            serde_json::json!({"name": "sample"}),
        );
    }

    #[test]
    fn k8s_list_services_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::ListServicesArgs>(serde_json::json!({}));
    }

    #[test]
    fn k8s_list_events_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::ListEventsArgs>(serde_json::json!({}));
    }

    #[test]
    fn k8s_apply_manifest_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::ApplyManifestArgs>(
            serde_json::json!({"manifest": "sample"}),
        );
    }

    #[test]
    fn k8s_delete_resource_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::DeleteResourceArgs>(
            serde_json::json!({"kind": "sample", "name": "sample"}),
        );
    }

    #[test]
    fn k8s_scale_deployment_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::ScaleDeploymentArgs>(
            serde_json::json!({"name": "sample", "replicas": 1}),
        );
    }

    #[test]
    fn k8s_exec_in_pod_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::ExecInPodArgs>(
            serde_json::json!({"name": "sample", "command": []}),
        );
    }
}
