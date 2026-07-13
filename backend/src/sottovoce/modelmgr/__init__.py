"""Model download manager package (SPEC §4): registry + download orchestration.

Deliberately does NOT re-export from ``manager`` at package-import time.
``manager`` imports ``huggingface_hub``, and ``HF_HUB_OFFLINE`` is read at
hub-import time — callers that must check model completeness before
deciding whether to import the hub at all (cli.py) need
``import sottovoce.modelmgr.registry`` to stay hub-free. Since Python always
runs a package's ``__init__.py`` before any of its submodules, re-exporting
``manager`` symbols here would drag ``huggingface_hub`` into every
``sottovoce.modelmgr.*`` import, registry included. Import submodules
directly instead:
``from sottovoce.modelmgr.manager import ModelManager, ModelDownloadError, ProgressCb``
``from sottovoce.modelmgr.registry import MODELS, ModelSpec, is_spec_complete``
"""
