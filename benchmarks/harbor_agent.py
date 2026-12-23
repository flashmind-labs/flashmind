"""Run the Flashmind CLI inside Harbor task containers."""

import hashlib
import json
import os
import re
import shlex
from pathlib import Path

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.installed.hermes import Hermes as HarborHermes
from harbor.agents.installed.pi import Pi as HarborPi, PiOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

PROVIDER_KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "ollama": None,
}
REPO = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = REPO / "target/x86_64-unknown-linux-musl/debug/flsh"
DEFAULT_PIKACHU_BINARY = REPO / "target/harness-bench/pikachu/bin/pikachu"
REMOTE_BINARY = "/installed-agent/flsh"
REMOTE_HOME = "/tmp/flashmind-harness"
# The task text goes through stdin, not argv: an agent's `pkill -f <name>`
# would otherwise match flsh whenever the task mentions that name.
REMOTE_PROMPT = f"{REMOTE_HOME}/prompt.md"
REMOTE_PIKACHU_BINARY = "/installed-agent/pikachu"
REMOTE_PIKACHU_HOME = "/tmp/pikachu-harness"
REMOTE_PIKACHU_PROMPT = f"{REMOTE_PIKACHU_HOME}/prompt.md"
REMOTE_PIKACHU_MODELS = f"{REMOTE_PIKACHU_HOME}/models.json"


def model_parts(model: str) -> tuple[str, str]:
    """Accept Flashmind's provider:model and Harbor's provider/model forms."""
    match = re.fullmatch(r"([^:/]+)[:/](.+)", model)
    if not match or match[1] not in PROVIDER_KEYS:
        raise ValueError("Use a supported provider:model or provider/model selector")
    return match[1], match[2]


def event_usage(event: dict) -> dict | None:
    while event.get("type") == "spawned_event":
        event = event["data"]["event"]
    return event["data"] if event.get("type") == "usage" else None


class FlashmindAgent(BaseInstalledAgent):
    def __init__(
        self,
        *args,
        binary_path: str = str(DEFAULT_BINARY),
        reasoning: str = "medium",
        tools: str | None = None,
        final_check: bool | str = False,
        openrouter_provider: str | None = None,
        **kwargs,
    ):
        if reasoning not in {"off", "low", "medium", "high"}:
            raise ValueError("reasoning must be off, low, medium, or high")
        if tools is not None and not isinstance(tools, str):
            raise TypeError("tools must be a comma-separated string")
        self.tool_names = (
            list(dict.fromkeys(name.strip() for name in tools.split(",")))
            if tools is not None
            else None
        )
        if self.tool_names is not None and any(
            re.fullmatch(r"[A-Za-z0-9_.-]+", name) is None for name in self.tool_names
        ):
            raise ValueError(
                "tools must contain nonempty tool names separated by commas"
            )
        self.binary_path = Path(binary_path).expanduser().resolve()
        if not self.binary_path.is_file():
            raise FileNotFoundError("Build flsh first or pass --ak binary_path=...")
        with self.binary_path.open("rb") as binary:
            self.binary_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
        self.reasoning = reasoning
        # Harbor passes --ak values as strings.
        self.final_check = str(final_check).lower() in {"true", "1", "yes"}
        self.openrouter_provider = openrouter_provider
        super().__init__(*args, **kwargs)
        if not self.model_name:
            raise ValueError("Pass --model with an explicit provider and model")

    @staticmethod
    def name() -> str:
        return "flashmind"

    def version(self) -> str:
        return self.binary_sha256

    def _parse_model_name(self, model_name: str) -> tuple[str, str]:
        return model_parts(model_name)

    async def install(self, environment: BaseEnvironment) -> None:
        await environment.upload_file(self.binary_path, REMOTE_BINARY)
        await self.exec_as_root(environment, command=f"chmod 755 {REMOTE_BINARY}")
        await self.exec_as_agent(environment, command=f"{REMOTE_BINARY} --help")

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        provider, model = model_parts(self.model_name)
        env = {"FLASHMIND_HOME": REMOTE_HOME}
        endpoint = {"openai": "OPENAI_BASE_URL", "ollama": "OLLAMA_URL"}.get(provider)
        for name in (PROVIDER_KEYS[provider], endpoint):
            if name:
                value = self._extra_env.get(name, os.environ.get(name))
                if value:
                    env[name] = value
                elif name == PROVIDER_KEYS[provider]:
                    raise ValueError(f"Set {name} before starting the benchmark")

        await self.exec_as_agent(environment, command=f"mkdir -p {REMOTE_HOME}")
        config_lines = [f'reasoning = "{self.reasoning}"']
        if self.final_check:
            config_lines.append("final_check = true")
        if provider == "openrouter" and self.openrouter_provider:
            config_lines.extend(
                [
                    "",
                    "[openrouter.routing]",
                    f"only = [{json.dumps(self.openrouter_provider)}]",
                    "allow_fallbacks = false",
                ]
            )
        await self._upload_config_text(
            environment,
            content="\n".join(config_lines) + "\n",
            remote_path=f"{REMOTE_HOME}/config.toml",
            filename="config.toml",
        )
        logs = shlex.quote(str(self.environment_logs_dir))
        arguments = [
            REMOTE_BINARY,
            "--model",
            f"{provider}:{model}",
            "--json",
        ]
        if self.tool_names is not None:
            arguments.extend(["--tools", ",".join(self.tool_names)])
        await self._upload_config_text(
            environment,
            content=instruction,
            remote_path=REMOTE_PROMPT,
            filename="prompt.md",
        )
        arguments.extend(["--prompt", "-"])
        command = shlex.join(arguments)
        await self.exec_as_agent(
            environment,
            command=f"{command} < {REMOTE_PROMPT} > {logs}/events.jsonl 2> {logs}/stderr.txt",
            env=env,
        )

    def populate_context_post_run(self, context: AgentContext) -> None:
        # Harbor calls this hook only while the context is still empty.
        context.metadata = {
            "binary_sha256": self.binary_sha256,
            "reasoning": self.reasoning,
            "tools": self.tool_names,
            "final_check": self.final_check,
        }
        events = self.logs_dir / "events.jsonl"
        if events.exists():
            totals = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cache_read_tokens": 0,
            }
            seen_usage = False
            with events.open() as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        # A timeout can leave the final event only partly written.
                        continue
                    usage = event_usage(event)
                    if usage is not None:
                        seen_usage = True
                        for key in totals:
                            totals[key] += usage.get(key, 0)
            if seen_usage:
                context.n_input_tokens = totals["prompt_tokens"]
                context.n_output_tokens = totals["completion_tokens"]
                context.n_cache_tokens = totals["cache_read_tokens"]

        stderr = self.logs_dir / "stderr.txt"
        if stderr.exists():
            match = re.search(
                r"^Cost: \$(\d+(?:\.\d+)?)$", stderr.read_text(), re.MULTILINE
            )
            if match:
                context.cost_usd = float(match[1])


class PikachuAgent(BaseInstalledAgent):
    """Run the static Pikachu CLI inside Harbor task containers."""

    def __init__(
        self,
        *args,
        binary_path: str = str(DEFAULT_PIKACHU_BINARY),
        reasoning: str = "medium",
        context_window: int = 1_000_000,
        max_tokens: int = 32_768,
        **kwargs,
    ):
        if reasoning not in {"off", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError(
                "reasoning must be off, low, medium, high, xhigh, or max"
            )
        self.binary_path = Path(binary_path).expanduser().resolve()
        if not self.binary_path.is_file():
            raise FileNotFoundError(
                "Download pikachu first or pass --ak binary_path=..."
            )
        with self.binary_path.open("rb") as binary:
            self.binary_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
        self.reasoning = reasoning
        self.context_window = int(context_window)
        self.max_tokens = int(max_tokens)
        super().__init__(*args, **kwargs)
        if not self.model_name:
            raise ValueError("Pass --model with an explicit provider and model")

    @staticmethod
    def name() -> str:
        return "pikachu"

    def version(self) -> str:
        return self.binary_sha256

    def _parse_model_name(self, model_name: str) -> tuple[str, str]:
        return model_parts(model_name)

    async def install(self, environment: BaseEnvironment) -> None:
        await environment.upload_file(self.binary_path, REMOTE_PIKACHU_BINARY)
        await self.exec_as_root(
            environment, command=f"chmod 755 {REMOTE_PIKACHU_BINARY}"
        )
        await self.exec_as_agent(
            environment, command=f"{REMOTE_PIKACHU_BINARY} --version"
        )

    def _models_config(self, provider: str, model: str) -> dict | None:
        if provider == "openrouter":
            return {
                "providers": {
                    "openrouter": {
                        "name": "OpenRouter",
                        "api": "openai-completions",
                        "baseUrl": "https://openrouter.ai/api/v1",
                        "apiKeyEnv": "OPENROUTER_API_KEY",
                        "models": [
                            {
                                "id": model,
                                "contextWindow": self.context_window,
                                "maxTokens": self.max_tokens,
                                "reasoning": self.reasoning != "off",
                            }
                        ],
                        "compat": {
                            "streamUsage": True,
                            "reasoningEffort": self.reasoning != "off",
                            "reasoningReplay": True,
                        },
                    }
                }
            }
        if provider == "ollama":
            base_url = self._extra_env.get(
                "OLLAMA_URL", os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
            ).rstrip("/")
            if not base_url.endswith("/v1"):
                base_url = f"{base_url}/v1"
            return {
                "providers": {
                    "ollama": {
                        "name": "Ollama",
                        "api": "openai-completions",
                        "baseUrl": base_url,
                        "requiresKey": False,
                        "models": [
                            {
                                "id": model,
                                "contextWindow": self.context_window,
                                "maxTokens": self.max_tokens,
                                "reasoning": self.reasoning != "off",
                            }
                        ],
                        "compat": {
                            "streamUsage": True,
                            "reasoningEffort": self.reasoning != "off",
                        },
                    }
                }
            }
        return None

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        provider, model = model_parts(self.model_name)
        logs = shlex.quote(str(self.environment_logs_dir))
        env = {
            "HOME": REMOTE_PIKACHU_HOME,
            "PIKACHU_UI": "plain",
            "PIKACHU_UPDATE_CHECK": "off",
            "PIKACHU_USAGE_LOG": f"{self.environment_logs_dir}/usage.jsonl",
        }
        endpoint = {"openai": "OPENAI_BASE_URL", "ollama": "OLLAMA_URL"}.get(provider)
        for name in (PROVIDER_KEYS[provider], endpoint):
            if name:
                value = self._extra_env.get(name, os.environ.get(name))
                if value:
                    env[name] = value
                elif name == PROVIDER_KEYS[provider]:
                    raise ValueError(f"Set {name} before starting the benchmark")

        await self.exec_as_agent(
            environment, command=f"mkdir -p {REMOTE_PIKACHU_HOME}"
        )
        models_config = self._models_config(provider, model)
        if models_config is not None:
            env["PIKACHU_MODELS_FILE"] = REMOTE_PIKACHU_MODELS
            await self._upload_config_text(
                environment,
                content=json.dumps(models_config, indent=2) + "\n",
                remote_path=REMOTE_PIKACHU_MODELS,
                filename="models.json",
            )
        await self._upload_config_text(
            environment,
            content=instruction,
            remote_path=REMOTE_PIKACHU_PROMPT,
            filename="prompt.md",
        )
        effort = "default" if self.reasoning == "off" else self.reasoning
        arguments = [
            REMOTE_PIKACHU_BINARY,
            "-y",
            "--no-color",
            "--plain",
            "-p",
            provider,
            "-m",
            model,
            "-e",
            effort,
            "--",
        ]
        command = shlex.join(arguments)
        await self.exec_as_agent(
            environment,
            command=(
                f'{command} "$(cat {REMOTE_PIKACHU_PROMPT})" '
                f"> {logs}/stdout.txt 2> {logs}/stderr.txt"
            ),
            env=env,
        )

    def populate_context_post_run(self, context: AgentContext) -> None:
        context.metadata = {
            "binary_sha256": self.binary_sha256,
            "reasoning": self.reasoning,
        }
        usage_log = self.logs_dir / "usage.jsonl"
        if not usage_log.exists():
            return
        total_input = 0
        total_output = 0
        total_cache = 0
        total_cost = 0.0
        seen_usage = False
        seen_cost = False
        requests = 0
        with usage_log.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                requests += 1
                if any(k in row for k in ("input", "cache_read", "output")):
                    seen_usage = True
                    total_input += (
                        row.get("input", 0)
                        + row.get("cache_read", 0)
                        + row.get("cache_write", 0)
                    )
                    total_output += row.get("output", 0)
                    total_cache += row.get("cache_read", 0)
                if isinstance(row.get("cost_usd"), (int, float)):
                    seen_cost = True
                    total_cost += float(row["cost_usd"])
        context.metadata["requests"] = requests
        if seen_usage:
            context.n_input_tokens = total_input
            context.n_output_tokens = total_output
            context.n_cache_tokens = total_cache
        if seen_cost:
            context.cost_usd = total_cost


class PiAgentOptions(PiOptions):
    openrouter_provider: str | None = None


class PiAgent(HarborPi):
    """Pi adapter with optional OpenRouter upstream provider pinning."""

    options_model = PiAgentOptions
    options: PiAgentOptions

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        if self.options.openrouter_provider and self.model_name:
            provider, model_id = self._parse_model_name(self.model_name)
            if provider == "openrouter":
                models_json = json.dumps(
                    {
                        "providers": {
                            "openrouter": {
                                "modelOverrides": {
                                    model_id: {
                                        "compat": {
                                            "openRouterRouting": {
                                                "only": [self.options.openrouter_provider],
                                                "allow_fallbacks": False,
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    indent=2,
                )
                await self.exec_as_agent(
                    environment,
                    command=(
                        'mkdir -p "$HOME/.pi/agent" && '
                        f"printf %s {shlex.quote(models_json + chr(10))} "
                        '> "$HOME/.pi/agent/models.json"'
                    ),
                )
        await super().run(instruction, environment, context)


class HermesAgent(HarborHermes):
    """Hermes adapter compatible with Hermes v1.0.8+ (`hermes --version`)."""

    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(
            environment, ("curl", "git", "ripgrep", "xz")
        )
        branch_flag = f" --branch {self._version}" if self._version else ""
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                'export HERMES_HOME="${HERMES_HOME:-/tmp/hermes}" && '
                "curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh "
                f"| bash -s -- --skip-setup --hermes-home \"$HERMES_HOME\"{branch_flag} && "
                'export PATH="$HOME/.local/bin:$PATH" && '
                'mkdir -p "$HERMES_HOME" "$HERMES_HOME/sessions" "$HERMES_HOME/skills" "$HERMES_HOME/memories" && '
                "hermes --version"
            ),
        )
