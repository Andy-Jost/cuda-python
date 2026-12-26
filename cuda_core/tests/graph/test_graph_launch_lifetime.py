# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the lifetime of executable-graph resources across launches.

An executable graph made through cuda.core holds no CUDA user object: with
one, the driver signals the completion of every launch. The graph shares the
resource owners of its definition, records the stream of its most recent
launch, and releases the owners after that stream has passed the point where
the graph was closed or updated. The definition keeps its user objects, so
that copies made through the driver API still retain the resources.
"""

import ctypes
import gc
import os
import sys
import time
import weakref
from contextlib import closing

import pytest
from helpers.graph_kernels import compile_common_kernels
from helpers.latch import LatchKernel, hold_stream
from helpers.misc import run_in_threads

from cuda.core import CUDAWarning, Device, LaunchConfig, LegacyPinnedMemoryResource, launch
from cuda.core._utils._testing import weak_handle
from cuda.core._utils.cuda_utils import driver, handle_return
from cuda.core._utils.version import driver_version
from cuda.core.graph import GraphDefinition

_NODE_UPDATE_DRIVER = (12, 2, 0)

# Short enough that a stalled host call fails fast; long enough that the
# latch cannot time out on its own during the few calls it guards.
_LATCH_TIMEOUT_SEC = 10

_needs_latch_kernel = pytest.mark.skipif(
    Device().compute_capability.major < 7, reason="__nanosleep is only available starting Volta (sm70)"
)


def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(f"condition not satisfied within {timeout}s")
        gc.collect()
        time.sleep(0.02)


def _require_node_updates():
    if driver_version() < _NODE_UPDATE_DRIVER:
        pytest.skip("individual graph node updates require CUDA 12.2+")


class _UpdatedGraph:
    """An executable graph that alone owns one buffer.

    The buffer arrives through an executable-node update, so no definition
    shares it: it is released as soon as the executable graph lets go of it.
    Use as a context manager; it closes what it created.
    """

    def __init__(self):
        self.module = compile_common_kernels()
        self.kernel = self.module.get_kernel("add_one")
        self.config = LaunchConfig(grid=1, block=1)
        self.memory_resource = LegacyPinnedMemoryResource()
        size = ctypes.sizeof(ctypes.c_int)
        self.original = self.memory_resource.allocate(size)
        owned = self.memory_resource.allocate(size)
        self.owned_weak = weak_handle(owned)

        self.definition = GraphDefinition()
        self.node = self.definition.launch(self.config, self.kernel, self.original)
        self.graph = self.definition.instantiate()
        self.graph[self.node].update(config=self.config, kernel=self.kernel, args=(owned,))

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.graph.close()
        del self.node, self.definition
        self.original.close()


# =============================================================================
# Release of the owners of an executable graph
# =============================================================================


@pytest.mark.thread_unsafe(reason="one parameter launches on the default stream, which every thread shares")
@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize("stream_kind", ["created", "default"])
def test_closing_idle_executable_releases_its_owners_at_once(init_cuda, stream_kind):
    """With no launch in flight, close() releases the owners before it returns."""
    _require_node_updates()
    with _UpdatedGraph() as case, closing(init_cuda.create_stream()) as created:
        stream = created if stream_kind == "created" else init_cuda.default_stream

        case.graph.launch(stream)
        stream.sync()
        assert case.owned_weak

        case.graph.close()
        assert not case.owned_weak


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_closing_never_launched_executable_releases_its_owners_at_once(init_cuda):
    _require_node_updates()
    with _UpdatedGraph() as case:
        assert case.owned_weak

        case.graph.close()
        assert not case.owned_weak


@_needs_latch_kernel
@pytest.mark.thread_unsafe(reason="waits for deferred cleanup, which runs on the main thread")
@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize("held_launch", ["last", "first"])
def test_closing_executable_waits_for_launches_on_every_stream(init_cuda, held_launch):
    """The owners outlive a launch in flight, whichever stream it runs on.

    CUDA orders each launch of an executable graph behind its previous
    launches. With the first launch held, the launch on the other stream
    waits behind it, so both are in flight when the graph is closed.
    """
    _require_node_updates()
    latch = LatchKernel(init_cuda, timeout_sec=_LATCH_TIMEOUT_SEC)
    try:
        with (
            _UpdatedGraph() as case,
            closing(init_cuda.create_stream()) as held,
            closing(init_cuda.create_stream()) as other,
        ):
            if held_launch == "last":
                case.graph.launch(other)
                other.sync()
            with hold_stream(latch, held):
                case.graph.launch(held)
                if held_launch == "first":
                    case.graph.launch(other)
                case.graph.close()
                assert case.owned_weak
            other.sync()
            _wait_until(lambda: not case.owned_weak)
    finally:
        latch.close()


@pytest.mark.thread_unsafe(reason="collects garbage while it observes a release")
@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_closing_executable_after_its_launch_stream_was_closed(init_cuda):
    """The executable keeps the stream of its last launch usable for its own close."""
    _require_node_updates()
    with _UpdatedGraph() as case:
        stream = init_cuda.create_stream()

        case.graph.launch(stream)
        stream.sync()
        stream.close()
        del stream
        gc.collect()

        case.graph.close()
        assert not case.owned_weak


@_needs_latch_kernel
@pytest.mark.thread_unsafe(reason="holds a stream with the garbage collector off, which is process-wide")
@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_closing_executable_while_its_launch_stream_captures(init_cuda):
    """A close during a capture on the launch stream keeps the capture valid.

    The stream cannot be asked whether the launch has finished without
    invalidating the capture, so the owners stay alive and a warning says so.
    """
    _require_node_updates()
    latch = LatchKernel(init_cuda, timeout_sec=_LATCH_TIMEOUT_SEC)
    try:
        with _UpdatedGraph() as case, closing(init_cuda.create_stream()) as stream:
            empty_kernel = case.module.get_kernel("empty_kernel")
            config = LaunchConfig(grid=1, block=1)
            # Launch the kernel once before the hold: the first launch loads its
            # code on the device, and that waits for the work in progress.
            launch(stream, config, empty_kernel)
            stream.sync()
            with hold_stream(latch, stream):
                case.graph.launch(stream)
                builder = stream.create_graph_builder().begin_building()
                with pytest.warns(CUDAWarning):
                    case.graph.close()
                launch(builder, config, empty_kernel)
                # Raises if the close above invalidated the capture.
                builder.end_building()
            with closing(builder), closing(builder.complete()) as captured:
                captured.launch(stream)
                stream.sync()
            # The owners are leaked on purpose: nothing could show that the
            # launch had finished.
            assert case.owned_weak
    finally:
        latch.close()


@pytest.mark.thread_unsafe(reason="starts its own threads and waits for deferred cleanup on the main thread")
@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_concurrent_launches_of_one_executable_graph(init_cuda):
    """Several threads can launch one executable graph without a lock of their own.

    A smoke test of the record that each launch makes: the launches must not
    corrupt it, and the owners are released after the last launch.
    """
    _require_node_updates()
    with _UpdatedGraph() as case:
        streams = [init_cuda.create_stream() for _ in range(4)]
        try:

            def launch_many(stream):
                def run():
                    init_cuda.set_current()
                    for _ in range(50):
                        case.graph.launch(stream)

                return run

            run_in_threads([launch_many(stream) for stream in streams])
            case.graph.close()
            for stream in streams:
                stream.sync()
            _wait_until(lambda: not case.owned_weak)
        finally:
            for stream in streams:
                stream.close()


# =============================================================================
# The definition keeps its CUDA user objects
# =============================================================================


def _instantiate(source):
    return source.instantiate()


def _update(source):
    graph = source.instantiate()
    graph.update(source)
    return graph


def _child_update(source):
    _require_node_updates()
    placeholder = GraphDefinition()
    placeholder.callback(lambda: None)
    parent = GraphDefinition()
    node = parent.embed(placeholder)
    graph = parent.instantiate()
    graph[node].update(source)
    return graph


@pytest.mark.thread_unsafe(reason="waits for deferred cleanup, which runs on the main thread")
@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize("use", [_instantiate, _update, _child_update], ids=["instantiate", "update", "child-update"])
def test_driver_clone_made_after_executable_use_retains_attachments(init_cuda, use):
    """A definition copied into an executable graph still protects driver clones.

    cuda.core takes the user objects off the definition while CUDA copies it
    into the executable graph. They must be back afterwards: a clone made
    through the driver API has no other owner of the callback.
    """
    called = []

    def callback():
        called.append("callback")

    callback_weak = weakref.ref(callback)
    definition = GraphDefinition()
    definition.callback(callback)

    graph = use(definition)
    cloned = handle_return(driver.cuGraphClone(driver.CUgraph(definition.handle)))
    try:
        graph.close()
        del callback, definition, graph
        gc.collect()
        assert callback_weak() is not None

        graph_exec = handle_return(driver.cuGraphInstantiate(cloned, 0))
        try:
            with closing(init_cuda.create_stream()) as stream:
                handle_return(driver.cuGraphLaunch(graph_exec, driver.CUstream(int(stream.handle))))
                stream.sync()
        finally:
            handle_return(driver.cuGraphExecDestroy(graph_exec))
        assert called == ["callback"]
    finally:
        handle_return(driver.cuGraphDestroy(cloned))

    _wait_until(lambda: callback_weak() is None)


# =============================================================================
# A launch does not wake the driver's event thread
# =============================================================================


def _event_thread_runs():
    """Times the driver's event threads of this process ran, or None if unknown."""
    runs = None
    try:
        tids = os.listdir("/proc/self/task")
    except OSError:
        return None
    for tid in tids:
        try:
            with open(f"/proc/self/task/{tid}/comm") as f:
                if not f.read().startswith("cuda-EvtHandlr"):
                    continue
            with open(f"/proc/self/task/{tid}/schedstat") as f:
                runs = (runs or 0) + int(f.read().split()[2])
        except (OSError, IndexError, ValueError):
            continue
    return runs


def _event_thread_runs_per_launch(launch_once, stream, rounds=200):
    for _ in range(20):
        launch_once()
        stream.sync()
    before = _event_thread_runs()
    for _ in range(rounds):
        launch_once()
        stream.sync()
    return (_event_thread_runs() - before) / rounds


@pytest.mark.thread_unsafe(reason="counts the runs of a driver thread of the process")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads thread statistics from /proc")
@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_launch_of_executable_graph_does_not_wake_the_driver_event_thread(init_cuda):
    """A graph made through cuda.core launches like one without a user object.

    While an executable graph holds a CUDA user object, the driver signals the
    completion of each launch: a device interrupt that wakes its event thread.
    The check compares against two graphs captured through the driver API, one
    without and one with a user object, and is skipped where the driver shows
    no such difference.
    """
    _require_node_updates()
    if _event_thread_runs() is None:
        pytest.skip("the driver's event thread is not visible in /proc")

    stream = init_cuda.create_stream()
    raw_stream = driver.CUstream(int(stream.handle))
    module = compile_common_kernels()
    empty_kernel = module.get_kernel("empty_kernel")
    config = LaunchConfig(grid=1, block=1)

    def capture():
        handle_return(driver.cuStreamBeginCapture(raw_stream, driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_GLOBAL))
        launch(stream, config, empty_kernel)
        return handle_return(driver.cuStreamEndCapture(raw_stream))

    libc = ctypes.CDLL(None)
    libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
    raw = []
    try:
        plain = capture()
        raw.append((driver.cuGraphDestroy, plain))
        plain_exec = handle_return(driver.cuGraphInstantiate(plain, 0))
        raw.append((driver.cuGraphExecDestroy, plain_exec))

        with_object = capture()
        raw.append((driver.cuGraphDestroy, with_object))
        user_object = handle_return(
            driver.cuUserObjectCreate(
                libc.malloc(16),
                driver.CUhostFn(ctypes.cast(libc.free, ctypes.c_void_p).value),
                1,
                driver.CUuserObject_flags.CU_USER_OBJECT_NO_DESTRUCTOR_SYNC,
            )
        )
        handle_return(
            driver.cuGraphRetainUserObject(
                with_object, user_object, 1, driver.CUuserObjectRetain_flags.CU_GRAPH_USER_OBJECT_MOVE
            )
        )
        object_exec = handle_return(driver.cuGraphInstantiate(with_object, 0))
        raw.append((driver.cuGraphExecDestroy, object_exec))

        baseline = _event_thread_runs_per_launch(
            lambda: handle_return(driver.cuGraphLaunch(plain_exec, raw_stream)), stream
        )
        signalled = _event_thread_runs_per_launch(
            lambda: handle_return(driver.cuGraphLaunch(object_exec, raw_stream)), stream
        )
        if signalled - baseline < 0.25:
            pytest.skip("this driver does not signal the completion of launches for a user object")

        # Every way cuda.core copies a definition into an executable graph.
        definition = GraphDefinition()
        kernel_node = definition.launch(config, empty_kernel)
        child = GraphDefinition()
        child.launch(config, empty_kernel)
        child_node = kernel_node.embed(child)
        graph = definition.instantiate()
        measured = {"instantiate": _event_thread_runs_per_launch(lambda: graph.launch(stream), stream)}

        graph.update(definition)
        measured["update"] = _event_thread_runs_per_launch(lambda: graph.launch(stream), stream)

        graph[kernel_node].update(config=config, kernel=empty_kernel, args=())
        measured["node update"] = _event_thread_runs_per_launch(lambda: graph.launch(stream), stream)

        replacement = GraphDefinition()
        replacement.launch(config, empty_kernel)
        graph[child_node].update(replacement)
        measured["child update"] = _event_thread_runs_per_launch(lambda: graph.launch(stream), stream)
        graph.close()
    finally:
        stream.sync()
        for destroy, handle in reversed(raw):
            handle_return(destroy(handle))
        stream.close()

    for step, runs in measured.items():
        assert runs - baseline < 0.1, (step, runs, baseline, signalled)
