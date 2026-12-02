# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Forward caches track execution sources independently of terminal presentation."""

from types import SimpleNamespace

import flashinfer
import pytest

from ignition.preparation import aot
from ignition.preparation.source_identity import source_roots


def test_presentation_edits_preserve_forward_cache_but_execution_edits_invalidate(tmp_path, monkeypatch):
    core = tmp_path / "ignition"
    preparation = core / "preparation"
    preparation.mkdir(parents=True)
    backend = preparation / "aot.py"
    backend.write_text("backend = 1\n")
    progress = core / "progress.py"
    progress.write_text("splash = 'sun'\n")
    entrypoint = core / "__main__.py"
    entrypoint.write_text("port = 8000\n")
    publication = preparation / "core_file.py"
    publication.write_text("threads = 1\n")
    kernels = tmp_path / "flashinfer"
    kernels.mkdir()
    operator = kernels / "operator.py"
    operator.write_text("kernel = 1\n")
    external = tmp_path / "external_recipes"
    external.mkdir()
    recipe = external / "recipe.py"
    recipe.write_text("recipe = 1\n")
    monkeypatch.setattr(aot, "__file__", str(backend))
    monkeypatch.setattr(flashinfer, "__file__", str(kernels / "__init__.py"))
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device:
        SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=96))

    def root():
        return aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root

    original = root()
    progress.write_text("splash = 'solar flare'\n")
    entrypoint.write_text("port = 8001\n")
    publication.write_text("threads = 16\n")
    assert root() == original
    backend.write_text("backend = 2\n")
    changed = root()
    assert changed != original
    operator.write_text("kernel = 2\n")
    after_kernel = root()
    assert after_kernel != changed
    with source_roots((("external_recipes", external),)):
        with_external = root()
        assert with_external != after_kernel
        recipe.write_text("recipe = 2\n")
        assert root() != with_external
    with source_roots((("missing", tmp_path / "does_not_exist"),)):
        with pytest.raises(ValueError, match="does not exist"):
            root()


def test_rank_group_and_tuning_replicas_propagate_extra_source_roots(tmp_path, monkeypatch):
    """Spawned local TP peers and tuning replicas inherit bound source_roots for identical ForwardCache roots."""
    import sys
    from ignition import runtime_patches
    from ignition.preparation import rank_group, tuning_replicas
    from ignition.preparation.source_identity import _EXTRA_ROOTS

    monkeypatch.setattr(runtime_patches, "apply", lambda: None)

    external = tmp_path / "external_recipes"
    external.mkdir()
    (external / "recipe.py").write_text("recipe = 1\n")
    expected_roots = (("external_recipes", external),)

    # 1. Verify rank_group.prepare_group passes extra_roots into context.Process(target=_peer, args=...).
    captured_peer_args = []

    class _FakePipeEnd:
        def recv(self):
            return {"ok": True}

        def close(self):
            pass

    class _FakeProcess:
        pid = 99999

        def __init__(self, *, target, args, name):
            captured_peer_args.append((target, args, name))

        def start(self):
            pass

        def join(self):
            pass

    class _FakeMPContext:
        def Pipe(self):
            return _FakePipeEnd(), _FakePipeEnd()

        def Process(self, *, target, args, name):
            return _FakeProcess(target=target, args=args, name=name)

    fake_heliopause = SimpleNamespace(
        RankSupervisor=lambda pids: SimpleNamespace(
            abort=lambda msg: (_ for _ in ()).throw(RuntimeError(msg)),
        ),
        bind_parent_lifetime=lambda pid: None,
    )
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_heliopause)
    monkeypatch.setattr(rank_group.mp, "get_context", lambda method: _FakeMPContext())
    monkeypatch.setattr(rank_group.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(rank_group.dist, "init_process_group", lambda *a, **kw: None)

    fake_model = SimpleNamespace(manifest=lambda: None, export_manifest=lambda: None, memory_report={"rank": 0})
    fake_config = SimpleNamespace(devices=(0, 1), retain_graphs=False)
    with source_roots(expected_roots):
        group = rank_group.prepare_group(
            snapshot=tmp_path,
            config=fake_config,
            prepare=lambda *a, **kw: fake_model,
        )
    group.rendezvous.cleanup()
    assert len(captured_peer_args) == 1
    target, args, _name = captured_peer_args[0]
    assert target is rank_group._peer
    assert args[-1] == expected_roots

    # 2. Verify rank_group._peer binds source_roots(extra_roots) during prepare().
    observed_in_peer = []

    class _Control:
        def send(self, msg):
            pass

        def recv(self):
            return "close"

        def close(self):
            pass

    class _Conn:
        def close(self):
            pass

    class _Exit(BaseException):
        def __init__(self, code):
            self.code = code

    monkeypatch.setattr(rank_group.os, "_exit", lambda code: (_ for _ in ()).throw(_Exit(code)))
    monkeypatch.setattr(rank_group.dist, "destroy_process_group", lambda: None)

    def _peer_prepare(*a, **kw):
        observed_in_peer.append(_EXTRA_ROOTS.get())
        return SimpleNamespace(manifest=lambda: None, export_manifest=lambda: None, memory_report={}, close=lambda: None)

    with pytest.raises(_Exit) as exc_info:
        rank_group._peer(
            1, tmp_path, fake_config, 1, "file:///tmp/unused", _Conn(), _Control(),
            _peer_prepare, False, False, expected_roots,
        )
    assert exc_info.value.code == 0
    assert observed_in_peer == [expected_roots]
    assert _EXTRA_ROOTS.get() == ()

    # 3. Verify tuning_replicas._replica accepts and binds extra_roots.
    import contextlib

    observed_in_replica = []
    monkeypatch.setattr(tuning_replicas, "_resolve_recipe", lambda prepare, name: SimpleNamespace(name=name))
    monkeypatch.setattr(
        "ignition.preparation.core_storage.CoreStorage",
        lambda **kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr("ignition.planning.Plan", lambda **kw: SimpleNamespace(world_size=2))
    monkeypatch.setattr(aot.torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(aot.torch.cuda, "synchronize", lambda: None)

    def _replica_prepare(*a, **kw):
        observed_in_replica.append(_EXTRA_ROOTS.get())
        raise tuning_replicas.TuningComplete()

    tuning_replicas._replica(
        1, _replica_prepare, "qwen38", tmp_path, {}, ("GPU-0", "GPU-1"), {}, expected_roots
    )
    assert observed_in_replica == [expected_roots]
    assert _EXTRA_ROOTS.get() == ()
