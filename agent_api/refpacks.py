"""RefPacks for agents: list them with how to prompt each one (``GET /refpacks``) and create them (``POST /refpacks``).

Creation is the same ``build_pack`` the Video Builder's RefPack Studio calls (``minimax/refpack_build.py``). It runs as
a GPU job, because new pictures, video and voice recordings are encoded on the way in.
"""

from typing import Any, Dict

from ..minimax import refpack_build, refpack_library
from ..minimax.refpack_format import PACK_TYPES, ROLE_KINDS, normalize_spec, prompt_guide
from .errors import ValidationError
from .jobs.manager import JobManager
from .jobs.models import Job

REQUEST_KEYS = ("name", "type", "description", "prompt_notes", "quality", "parts", "overwrite")


def describe_refpacks(pack_type: str = "", name: str = "") -> Dict[str, Any]:
    """Every saved RefPack (optionally one type, or one by name), each with ``prompt_guide``."""
    if pack_type and pack_type not in PACK_TYPES:
        raise ValidationError(f"type must be one of: {', '.join(PACK_TYPES)}.")
    if name:
        entry = refpack_library.find_pack(name)
        if entry is None:
            available = [item["name"] for item in refpack_library.list_packs()][:40]
            raise ValidationError(f"RefPack '{name}' is not saved. Available: {', '.join(available) or 'none'}.")
        entries = [entry]
    else:
        entries = refpack_library.list_packs(pack_type)
    packs = [{**refpack_library.public_entry(entry), "prompt_guide": prompt_guide(entry)} for entry in entries]
    return {"refpacks": packs, "types": list(PACK_TYPES), "roles": {role: list(kinds) for role, kinds in ROLE_KINDS.items()}}


def refpack_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """The request a pack is built from, checked, so a bad one is a 400 before any job exists."""
    request = {key: payload[key] for key in REQUEST_KEYS if (payload or {}).get(key) is not None}
    try:
        normalize_spec(request)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    return request


def run_refpack_create_job(job: Job, manager: JobManager) -> Dict[str, Any]:
    manager.update_progress(job.id, 10.0, "refpack", message="Building the RefPack...")
    try:
        entry = refpack_build.build_pack(dict(job.params or {}))
    except refpack_build.PackExistsError as exc:
        raise ValidationError(f"{exc} Send overwrite: true to replace it.",
                              details={"exists": True, "path": exc.path}) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise ValidationError(str(exc)) from exc
    manager.update_progress(job.id, 100.0, "refpack", message="The RefPack is saved.")
    return {**refpack_library.public_entry(entry), "prompt_guide": prompt_guide(entry)}


def register_refpack_handlers(manager: JobManager) -> None:
    manager.register_handler("refpack.create", run_refpack_create_job)
