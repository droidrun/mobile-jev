import hashlib
import re


def model_name(name: str) -> str:
    alias = name.replace(".", "__")
    if len(alias) > 64 or not re.fullmatch(r"[a-zA-Z0-9_-]+", alias):
        return "action_" + hashlib.sha256(name.encode()).hexdigest()[:56]
    return alias
