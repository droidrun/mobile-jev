"""Keep the installed add-on on the framework's supported import surface."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "mobilerun_agents"

PUBLIC = {
    "mobilerun.addons": {"plugins"},
    "mobilerun.addons.plugins": {"discover", "load_entry"},
    "mobilerun.cli.base": {"menu", "prompts"},
    "mobilerun.cli.base.menu": {"MenuGroup"},
    "mobilerun.cli.base.prompts": {"SelectChoice"},
    "mobilerun.cli.base.run": {"coro"},
    "mobilerun.cli.devices.base.device": {"device_command"},
    "mobilerun.config.settings": {"get_settings"},
    "mobilerun.core.credentials": {"CredentialProvider"},
    "mobilerun.core.extensions": {
        "Extension",
        "Tool",
        "ToolArgumentsError",
        "ToolCallInfo",
        "compile_tools",
        "get_function_declaration",
        "tool_dispatch_guard",
    },
    "mobilerun.core.mailbox": {"CloudMailbox", "Mailbox"},
    "mobilerun.core.operator": {"Operator", "load_operator"},
    "mobilerun.core.phone_number": {"CloudPhoneNumber", "PhoneNumber"},
    "mobilerun.core.runs": {
        "ActionRecording",
        "ScreenRecording",
        "observation_fingerprint",
        "recording_policy",
        "recording_scope",
    },
    "mobilerun.core.screen": {"ScreenProvider", "ScreenSnapshot"},
    "mobilerun.errors": {
        "AgentError",
        "CloudAPIError",
        "CloudAuthRequired",
        "CloudResourceNotFound",
        "CredentialFormatError",
        "CredentialNotFoundError",
        "MobilerunError",
        "PluginAPIVersionError",
    },
    "mobilerun.errors.base": {"MobilerunError"},
    "mobilerun.errors.cloud": {"CloudAPIError", "CloudAuthRequired", "CloudResourceNotFound"},
    "mobilerun.errors.operator_plugins": {"OperatorPluginError"},
    "mobilerun.errors.tools": {"ToolInvocationError"},
    "mobilerun.logs.handlers": {"CLILogHandler"},
    "mobilerun.macro": {
        "MacroError",
        "MacroPlayer",
        "MacroStep",
        "build_macro",
        "load_macro",
        "resolve_macro_path",
    },
    "mobilerun.macro.cli.replay": {"ReplayOptions", "replay_options", "run_replay"},
    "mobilerun.macro.errors": {"MacroError", "MacroHandoffRefused", "MacroMismatch"},
    "mobilerun.macro.operator": {"MacroOperator", "PlayerOptions"},
    "mobilerun.macro.player": {"MacroPlayer"},
    "mobilerun.macro.utils": {"compare_states", "has_masked_arguments"},
    "mobilerun.models": {"Fingerprint"},
    "mobilerun.models.context": {"ContextItem", "JSONValue"},
    "mobilerun.models.recording": {"Fingerprint", "RunStatus", "RunStep"},
    "mobilerun.models.results": {"ExecutionResult"},
    "mobilerun.models.screen": {"ModelGeometry", "ProjectedElement", "ScreenView"},
    "mobilerun.utils.codes": {"verification_read_codes"},
    "mobilerun.utils.images": {
        "anthropic_resized_size",
        "fit_dimensions_to_max_side",
        "image_dimensions",
    },
    "mobilerun.utils.prompts": {"PromptLoader"},
    "mobilerun.utils.redaction": {"Redactor", "mask_step_args", "redact", "secret_scope"},
}

TEMPORARY = {
    # No public framework resource exposes task trajectories yet.
    "cli/agent/task.py": {"mobilerun.clients.cloud.resources.tasks.Tasks"},
}


def test_addon_imports_only_allowed_framework_apis():
    allowed = {f"{module}.{name}" for module, names in PUBLIC.items() for name in names}
    violations = []
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            targets = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                targets = [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Call) and node.args:
                func, arg = node.func, node.args[0]
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and name
                    in {
                        "import_module",
                        "__import__",
                        "find_spec",
                    }
                ):
                    targets = [arg.value]
            for target in targets:
                if target != "mobilerun" and not target.startswith("mobilerun."):
                    continue
                if target not in allowed and target not in TEMPORARY.get(relative, set()):
                    violations.append(f"{relative}:{node.lineno}: {target}")
    assert not violations, "Non-public framework imports:\n" + "\n".join(violations)
