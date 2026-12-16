# Memory pools in tests

Read this before you construct a memory resource in a `cuda_core` test, or
allocate from a pool that a fixture gives you.
[`cuda_core/tests/AGENTS.md`](../../tests/AGENTS.md) holds the rules in short
form; `ci/tools/check_mempool_hygiene.py` enforces the cap for `.py` tests, and
the own-stream rule where one function both constructs the pool and names the
default stream.

## Why uncapped pools are a problem

A memory pool created without `max_size` reserves virtual address space similar
in size to the installed physical device memory regardless of what the test
actually allocates. The reservation is charged to the process address space
even though it is not backed by physical memory, and it is not returned until
the pool is destroyed *and* the stream-ordered frees of its outstanding
allocations retire. The whole suite shares one process and one device, so these
reservations accumulate across tests.

When a test needs its own pool, use the suite-wide cap from
`helpers/constants.py`:

```python
from helpers.constants import POOL_SIZE

mr = DeviceMemoryResource(dev, DeviceMemoryResourceOptions(max_size=POOL_SIZE))
```

`helpers/constants.py` re-exports `POOL_SIZE` from
`cuda_python_test_helpers.memory`, where the `cuda.bindings` tests import it
too. Use a larger value only if a test genuinely requires it, and prefer adding
a shared constant over redefining one per module.

## Passing no options is different from passing empty options

`DeviceMemoryResource(dev)` with no options does **not** create a pool. It
wraps the device's existing default mempool (`_mempool_owned` is false) and
costs no additional address space. Passing *any* options object creates a new
owned pool, and a new pool without `max_size` is uncapped:

```python
DeviceMemoryResource(dev)  # wraps default pool, free
DeviceMemoryResource(dev, DeviceMemoryResourceOptions())  # NEW uncapped pool, expensive
DeviceMemoryResource(dev, {"ipc_enabled": True})  # NEW uncapped pool, expensive
```

Do not add `max_size` to a call that currently passes no options: that
converts a free default-pool wrapper into a new pool and makes things worse.

## Exception: tests that also use the graph memory pool

The device default pool and the graph memory pool (used by `GraphMemoryResource`
and graph allocation nodes) each reserve about twice the device memory of
virtual address space for the lifetime of the process, and neither can be
capped. A single test that touches both needs both reservations at once, which
can exceed a small address space on a large-memory GPU. In such a test, prefer
a capped owned pool (`max_size=POOL_SIZE`) over the default-pool wrapper, and
release it at the end of the test. The capped pool's reservation is small and
returned on `close()`. Examples: `test_graph_alloc` and the `sample_buffer`
fixtures in `test_object_protocols.py`.

## Managed pools are exempt from the cap

`cuMemPoolCreate` requires `CUmemPoolProps.maxSize` to be zero for managed
pools, so `ManagedMemoryResourceOptions` has no `max_size` option. Managed
pools cannot be right-sized and are not checked for a cap.

## Document exemptions from the cap

When a call is deliberately exempt -- most often because it sits inside
`pytest.raises` and no pool is ever created -- annotate it:

```python
with pytest.raises(RuntimeError, match="IPC is not available"):
    # uncapped-pool-ok: raises before the pool is created
    DeviceMemoryResource(mempool_device, DeviceMemoryResourceOptions(ipc_enabled=True))
```

## Give an owned pool its own stream

In a test or fixture that works with an owned pool in the pytest process, do
that pool's work -- allocate and deallocate, fill, copy and close its buffers,
sync -- on a stream that you create with `device.create_stream()`, not on
`Device.default_stream`. An owned pool is one that the test suite creates and
destroys: a `DeviceMemoryResource`, `PinnedMemoryResource` or
`ManagedMemoryResource` given any options, whether the test constructs it or
takes it from a fixture or a factory. Sync your stream before another stream
uses a buffer of the pool:

```python
stream = device.create_stream()
buffer = mr.allocate(NBYTES, stream=stream)
buffer.fill(0, stream=stream)
stream.sync()
```

Free-threaded CI runs test bodies in several threads at once, and
`Device.default_stream` is by default the legacy default stream, which all
threads share. A driver-only reproducer crashes or hangs inside the driver in
most runs when three or more threads each create, use and destroy a pool on
that stream. It ran clean with per-thread or private streams, and when the
pools were never destroyed (#3350).
Free-threaded CI jobs have crashed intermittently in tests that create and
destroy a pool. That the reproduced failure is behind those crashes is
inferred, the root cause in the driver is not confirmed, and it is not shown
that this rule removes the crashes.

A test marked `thread_unsafe`, or limited to two threads, follows the rule too;
the check does not read those markers.

The rule does not cover:

- Work on a pool that the test suite does not create and destroy: the device's
  default pool (`Device.allocate`, `Device.memory_resource`,
  `DeviceMemoryResource(dev)` with no options), which is never destroyed, and a
  `PinnedMemoryResource` or `ManagedMemoryResource` constructed with no
  options, which wraps a pool that the driver owns.
- Virtual memory resources, which are not pools.
- Code that runs in a child process (`helpers/*_children.py`). Each child has
  its own default stream.

The rule ends when the driver version with the fix is recorded in #3350, the
reproducer passes on that version, the affected Windows configuration is
checked, and the affected CI runners use it. Then the rule, the check and the
markers go.

## Document exemptions from the own-stream rule

A test about default-stream behavior or identity, or one that needs the default
stream for another reason, may keep it. State the reason with a marker on the
line that names the default stream, or on a comment line directly above it:

```python
# default-stream-ok: needs a stream that carries no context of its own
buf = mr.allocate(256, stream=default_stream())
```

`ci/tools/check_mempool_hygiene.py` flags each default-stream expression
(`<expr>.default_stream`, `default_stream()`, `LEGACY_DEFAULT_STREAM`) in a
function that also constructs an owned pool. It cannot see a pool that comes
from a fixture or a factory, so a clean check does not show that a test follows
the rule. It treats only `helpers/*_children.py` as child-process code. In a
function that constructs an owned pool it also flags a default stream that does
none of the pool's work; mark that line too.

## Release resources at test boundaries

The `init_cuda` fixture in `conftest.py` runs `gc.collect()` and
`cuCtxSynchronize()` before popping the context. The collect runs only when the
count of live owned driver resources (owned memory pools or VA reservations,
tracked in the C++ layer) has changed since setup, so do not rely on it as a
substitute for cleaning up explicitly: prefer context managers for resources
whose lifetime fits a single scope, and keep pool lifetimes inside the test
that creates them. The collected items and imported modules are frozen after
collection, so the collect covers only objects created during the run.

An owned memory pool or VA reservation that outlives a test without `init_cuda`
makes the next `init_cuda` test fail with `UnreleasedMemoryResourceWarning`, and
an `init_cuda` test that releases one created before it started fails with
`BaselineMemoryResourceReleasedWarning` (both escalated to errors in
`pytest.ini`). Other resources -- wrappers of the device default pool,
`MemoryResource` subclasses that hold no pool, and their buffers -- are not
counted, so leaking one goes undetected. Release what you construct regardless,
and request `init_cuda` in any test that constructs a memory resource.
