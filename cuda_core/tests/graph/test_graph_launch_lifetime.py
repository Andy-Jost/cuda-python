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

import pytest
from helpers.graph_kernels import compile_common_kernels
from helpers.latch import LatchKernel, hold_stream
from helpers.misc import run_in_threads

from cuda.core import CUDAWarning, LaunchConfig, LegacyPinnedMemoryResource, launch
from cuda.core._utils._testing import weak_handle
from cuda.core._utils.cuda_utils import driver, handle_return
from cuda.core._utils.version import driver_version
from cuda.core.graph import GraphDefinition

_NODE_UPDATE_DRIVER = (12, 2, 0)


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
    """

    def __init__(self):
        self.kernel = compile_common_kernels().get_kernel("add_one")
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


# =============================================================================
# Release of the owners of an executable graph
# =============================================================================


@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize("stream_kind", ["created", "default"])
def test_closing_idle_executable_releases_its_owners_at_once(init_cuda, stream_kind):
    """With no launch in flight, close() releases the owners before it returns."""
    _require_node_updates()
    case = _UpdatedGraph()
    stream = init_cuda.create_stream() if stream_kind == "created" else init_cuda.default_stream

    case.graph.launch(stream)
    stream.sync()
    assert case.owned_weak

    case.graph.close()
    assert not case.owned_weak


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_closing_never_launched_executable_releases_its_owners_at_once(init_cuda):
    _require_node_updates()
    case = _UpdatedGraph()
    assert case.owned_weak

    case.graph.close()
    assert not case.owned_weak


@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize("held_launch", ["last", "first"])
def test_closing_executable_waits_for_launches_on_every_stream(init_cuda, held_launch):
    """The owners outlive a launch in flight, whichever stream it runs on.

    CUDA orders each launch of an executable graph behind its previous
    launches. With the first launch held, the launch on the other stream
    waits behind it, so both are in flight when the graph is closed.
    """
    _require_node_updates()
    case = _UpdatedGraph()
    held = init_cuda.create_stream()
    other = init_cuda.create_stream()
    latch = LatchKernel(init_cuda)
    try:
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
    finally:
        latch.close()

    _wait_until(lambda: not case.owned_weak)


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_closing_executable_after_its_launch_stream_was_closed(init_cuda):
    """The executable keeps the stream of its last launch usable for its own close."""
    _require_node_updates()
    case = _UpdatedGraph()
    stream = init_cuda.create_stream()

    case.graph.launch(stream)
    stream.sync()
    stream.close()
    del stream
    gc.collect()

    case.graph.close()
    assert not case.owned_weak


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_closing_executable_while_its_launch_stream_captures(init_cuda):
    """A close during a capture on the launch stream keeps the capture valid.

    The stream cannot be asked whether the launch has finished without
    invalidating the capture, so the owners stay alive and a warning says so.
    """
    _require_node_updates()
    case = _UpdatedGraph()
    empty_kernel = compile_common_kernels().get_kernel("empty_kernel")
    stream = init_cuda.create_stream()
    latch = LatchKernel(init_cuda)
    try:
        t = [time.perf_counter()]

        def mark(label):
            t.append(time.perf_counter())
            print(f"DIAG {label}: {1e3 * (t[-1] - t[-2]):.2f} ms", flush=True)

        with hold_stream(latch, stream):
            mark("hold entered")
            case.graph.launch(stream)
            mark("graph.launch")
            builder = stream.create_graph_builder().begin_building()
            mark("begin_building")
            with pytest.warns(CUDAWarning, match="capturing"):
                case.graph.close()
                mark("graph.close")
            mark("warns exit")
            launch(builder, LaunchConfig(grid=1, block=1), empty_kernel)
            mark("launch into builder")
            # Raises if the close above invalidated the capture.
            builder.end_building()
            mark("end_building")
        captured = builder.complete()
        captured.launch(stream)
        stream.sync()
        captured.close()
        builder.close()
    finally:
        latch.close()

    assert case.owned_weak


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_concurrent_launches_keep_the_owners_until_the_last_one_finishes(init_cuda):
    """Launching one executable graph from several threads needs no caller lock."""
    _require_node_updates()
    case = _UpdatedGraph()
    streams = [init_cuda.create_stream() for _ in range(4)]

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

        stream = init_cuda.create_stream()
        graph_exec = handle_return(driver.cuGraphInstantiate(cloned, 0))
        try:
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

    for step, runs in measured.items():
        assert runs - baseline < 0.1, (step, runs, baseline, signalled)
