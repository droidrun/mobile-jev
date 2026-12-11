import importlib.util
from importlib import import_module
from inspect import signature
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def preflight():
    spec = importlib.util.spec_from_file_location("preflight", ROOT / "scripts/check_base_api.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_preflight_discovers_framework_and_core_imports(preflight, tmp_path):
    (tmp_path / "consumer.py").write_text(
        "from mobilerun.core.screen import ScreenProvider as View\n"
        "from mobilerun_core import AsyncDevice, StaleElement\n"
        "import mobilerun.core.runs as runs\n"
        "from mobilerun_agents import AgentOperator\n"
        "from .mobilerun_core import IgnoreMe\n"
    )
    assert preflight.required_imports(tmp_path) == {
        ("mobilerun.core.screen", "ScreenProvider"),
        ("mobilerun_core", "AsyncDevice"),
        ("mobilerun_core", "StaleElement"),
        ("mobilerun.core.runs", None),
    }


def test_preflight_reports_missing_exports_even_when_module_exists(preflight, capsys):
    framework = ModuleType("mobilerun.core")
    core = ModuleType("mobilerun_core")
    core.AsyncDevice = object
    imports = {("mobilerun.core", "Operator"), ("mobilerun_core", "AsyncDevice")}
    modules = {framework.__name__: framework, core.__name__: core}

    def load(name):
        if name not in modules:
            raise ModuleNotFoundError(name)
        return modules[name]

    assert preflight.check_imports(imports, load, "mobilerun 0.9.0 / mobilerun-core 1.13.0") == 1
    output = capsys.readouterr().err
    assert "mobilerun.core.Operator" in output
    assert "mobilerun_core.AsyncDevice" not in output
    framework.Operator = object
    assert preflight.check_imports(imports, load, "paired versions") == 0


def test_adapter_accepts_single_tool_request_options():
    module = import_module("llama_index.core.llms.function_calling")
    options = {"chat_history": [], "allow_parallel_tool_calls": False, "tool_required": True}
    prepare = signature(module.FunctionCallingLLM._prepare_chat_with_tools_compat)
    assert options.keys() <= prepare.parameters.keys()
    prepare.bind(object(), [], **options)


def test_memory_estimator_accepts_message_input():
    module = import_module("llama_index.core.memory")
    signature(module.Memory._estimate_token_count).bind(object(), [])


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    [
        ("llama_index.llms.openai.responses", "OpenAIResponses"),
        ("llama_index.llms.openai_like", "OpenAILike"),
        ("llama_index.llms.openai_like", "OpenAILikeResponses"),
        ("llama_index.llms.openrouter", "OpenRouter"),
    ],
)
def test_openai_adapter_accepts_async_credential_selector(module_name, class_name):
    adapter = getattr(import_module(module_name), class_name)
    signature(adapter._get_credential_kwargs).bind(object(), True)
