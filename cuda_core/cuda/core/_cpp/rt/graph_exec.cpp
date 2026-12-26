// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

#include "py.hpp"
#include "api.hpp"
#include "context_scope.hpp"
#include "driver_api.hpp"
#include "error.hpp"
#include "internal.hpp"
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace cuda_core::rt {

using namespace detail;

// ============================================================================
// Graph Exec Handles
//
// An executable graph shares the resource owners of the definition it was made
// from (see GRAPH_ATTACHMENTS.md). CUDA is not asked to retain them for it: a
// CUDA user object on an executable graph makes every launch raise a device
// interrupt. The user objects of the definition are therefore taken off its
// graphs while CUDA copies the definition into the exec. The exec handle
// records the stream of its most recent launch, and releases a set of owners
// only after that stream has passed the point where the set was retired. CUDA
// orders each launch of an exec behind its previous launches, so every launch
// has finished by then.
// ============================================================================

namespace {

// The owners one executable graph holds: the resource owners of the definition
// it was instantiated or updated from, then the owners appended by individual
// executable-node updates. Inheriting DeferredCleanupItem lets a stream
// callback hand a retired set to the main thread without destroying owners on
// the callback thread.
struct ExecOwners : DeferredCleanupItem {
    std::vector<OpaqueHandle> owners;
    // Used once the set is retired: one count for retire_owners() and one for
    // each stream callback that has not run yet.
    std::atomic<std::size_t> pending{1};
};

struct GraphExecBox {
    CUgraphExec resource = nullptr;
    std::unique_ptr<ExecOwners> owners;

    // The stream of the most recent launch that may use `owners`; empty before
    // the first one. Launching is not a mutation of the graph for its callers,
    // so the record is guarded. The mutex is held across cuGraphLaunch, which
    // keeps the record in the order in which CUDA runs the launches. Never
    // acquire the GIL or release a handle while holding it.
    std::mutex launch_mutex;
    DeallocationStream last_launch;

    ~GraphExecBox() noexcept;
};

GraphExecBox *
get_exec_box(const GraphExecHandle &h) noexcept
{
    return const_cast<GraphExecBox *>(reinterpret_cast<const GraphExecBox *>(h.get()));
}

bool
is_default_stream_token(CUstream stream) noexcept
{
    return stream == nullptr || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD;
}

// Run a driver call with the calling thread in relaxed capture mode. The
// stream queries and waits below are calls the driver treats as unsafe while a
// capture is active: in the thread's default (global) mode they invalidate
// captures on unrelated streams (see sync_recorded_stream in
// virtual_memory.cpp).
template <typename Fn>
CUresult
in_relaxed_capture_mode(Fn &&call) noexcept
{
    CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_RELAXED;
    const CUresult swapped = DRIVER_CALL(cuThreadExchangeStreamCaptureMode, &mode);  // `mode` holds the previous mode
    const CUresult status = call();
    if (swapped == CUDA_SUCCESS) {
        DRIVER_CALL(cuThreadExchangeStreamCaptureMode, &mode);  // restore the previous mode
    }
    return status;
}

// Runs on a CUDA callback thread when a launch stream has passed the point
// where a set of owners was retired. Owners may run Python finalizers or CUDA
// calls, so the last callback only hands the set to the main thread.
void
retired_owners_stream_done(void *p) noexcept
{
    auto *retired = static_cast<ExecOwners *>(p);
    if (retired->pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        enqueue_cleanup(static_cast<DeferredCleanupItem *>(retired));
    }
}

// What one launch stream still owes a set of owners.
enum class StreamWork {
    Done,      // Every launch on the stream has finished.
    Deferred,  // A stream callback reports when they have.
    Unknown,   // It cannot be determined; the owners must stay alive.
};

void
report_stream_call(const char *call, CUstream stream, CUresult status, const char *detail) noexcept
{
    char operation[kOperationNameSize];
    format_operation(operation, sizeof(operation), call, handle_bits(stream));
    report_cuda_error(operation, status, detail);
}

// Report a set of owners that is leaked because its stream cannot be asked.
// The set is named, so that the warning registry does not collapse the
// reports of different executable graphs.
void
report_unreleased_owners(const char *reason, const ExecOwners *retired) noexcept
{
    char message[kErrorMessageSize];
    std::snprintf(
        message,
        sizeof(message),
        "an executable graph was closed or updated %s; the resources it retained were not released (owner set %p)",
        reason,
        static_cast<const void *>(retired)
    );
    report_message(message);
}

// Find out whether the launches on a stream have finished, and otherwise
// arrange for the stream to report when they have. Reports every failure. The
// caller must have released the GIL.
StreamWork
settle_launch_stream(const DeallocationStream &ds, ExecOwners *retired) noexcept
{
    static const char *const kept = "failed; the resources retained by the executable graph were not released";
    CUstream stream = as_cu(ds.h_stream);
    if (ds.ptds_tid != std::thread::id{} && ds.ptds_tid != std::this_thread::get_id()) {
        // The per-thread default stream of another thread has no name here,
        // and a wait for its whole context would invalidate every capture in
        // that context.
        report_unreleased_owners(
            "on a thread other than the one that launched it on the per-thread default stream",
            retired
        );
        return StreamWork::Unknown;
    }

    // A default-stream token resolves in the context recorded at the launch.
    ContextHandle h_context;
    if (is_default_stream_token(stream)) {
        h_context = get_stream_context(ds.h_stream);
    }
    CUcontext previous = nullptr;
    int changed = 0;
    CUresult status = enter_context(h_context, &previous, &changed);
    if (status != CUDA_SUCCESS) {
        report_stream_call(
            "cuStreamQuery",
            stream,
            status,
            "skipped (context activation failed); the resources retained by the executable graph were not released"
        );
        return StreamWork::Unknown;
    }

    StreamWork work = StreamWork::Unknown;
    const char *call = "cuStreamQuery";
    bool capturing = false;
    if (sync_would_disturb_capture(stream)) {
        // A query or a wait would invalidate the capture, and a stream
        // callback would become a node of the captured graph.
        capturing = true;
    }
    else {
        status = in_relaxed_capture_mode([stream]() noexcept { return DRIVER_CALL(cuStreamQuery, stream); });
        if (status == CUDA_SUCCESS) {
            work = StreamWork::Done;
        }
        else if (status == CUDA_ERROR_NOT_READY) {
            retired->pending.fetch_add(1, std::memory_order_relaxed);
            status = DRIVER_CALL(cuLaunchHostFunc, stream, &retired_owners_stream_done, retired);
            if (status == CUDA_SUCCESS) {
                work = StreamWork::Deferred;
            }
            else {
                // The stream takes no callback (under MPS, for example): wait
                // for it.
                retired->pending.fetch_sub(1, std::memory_order_relaxed);
                call = "cuStreamSynchronize";
                status =
                    in_relaxed_capture_mode([stream]() noexcept { return DRIVER_CALL(cuStreamSynchronize, stream); });
                if (status == CUDA_SUCCESS) {
                    work = StreamWork::Done;
                }
            }
        }
    }

    const CUresult restore = exit_context(previous, changed, CUDA_SUCCESS);
    if (restore != CUDA_SUCCESS) {
        // Nothing is raised here, so the detail exit_context recorded has no
        // exception to attach to; drop it.
        clear_last_error_detail();
    }
    if (status != CUDA_SUCCESS) {
        report_stream_call(call, stream, status, kept);
    }
    if (restore != CUDA_SUCCESS) {
        report_stream_call(call, stream, restore, "failed while restoring the caller's context");
    }
    if (capturing) {
        report_unreleased_owners(
            "while the stream of its last launch is capturing, or is the legacy stream while another stream in its "
            "context is capturing",
            retired
        );
    }
    return work;
}

// Release a set of owners once the launches that may use it have finished.
// `stream` is the stream of the most recent such launch; it is empty when
// there was none. Never blocks on a stream that accepts a callback, and never
// releases owners that a launch may still use: when the stream cannot be
// asked, the set is leaked.
void
retire_owners(std::unique_ptr<ExecOwners> owners, const DeallocationStream &stream) noexcept
{
    if (!owners || owners->owners.empty() || !stream.h_stream) {
        return;  // Nothing to keep alive, or no launch to wait for.
    }
    ExecOwners *retired = owners.release();
    if (!Py_IsInitialized() || py_is_finalizing()) {
        return;  // No callback can be served during shutdown: leak the set.
    }

    StreamWork work;
    {
        GILReleaseGuard gil;
        work = settle_launch_stream(stream, retired);
    }
    if (work == StreamWork::Unknown) {
        return;  // The count held here is never dropped, so the set leaks.
    }
    if (retired->pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        delete retired;  // The stream was idle: release on this thread.
    }
}

GraphExecBox::~GraphExecBox() noexcept
{
    if (resource) {
        GILReleaseGuard gil;
        pw_cuGraphExecDestroy(resource);
    }
    retire_owners(std::move(owners), last_launch);
    retry_deferred_cleanup();
}

// Takes the CUDA user objects of a definition hierarchy off its graphs for one
// CUDA call that copies the hierarchy into an executable graph: instantiation,
// a whole-graph update, or the update of a child-graph node. CUDA copies the
// user object references a graph holds at the time of the call, so the exec
// receives none; it shares the resource owners directly. The references go
// back to the graphs afterwards, so that copies made through the driver API
// still carry them.
//
// Between detach() and reattach() this object holds one reference to each user
// object, so no attachment is destroyed. The window is a mutation of the
// definition: like every other one, it needs the caller's synchronization.
class DetachedUserObjects {
   public:
    explicit DetachedUserObjects(std::vector<GraphUserObjectRef> refs) noexcept : refs_(std::move(refs)) {}
    DetachedUserObjects(const DetachedUserObjects &) = delete;
    DetachedUserObjects &operator=(const DetachedUserObjects &) = delete;

    ~DetachedUserObjects() noexcept { reattach(); }

    // Stops at the first failure. The destructor returns what was detached.
    CUresult
    detach() noexcept
    {
        GILReleaseGuard gil;
        for (; detached_ < refs_.size(); ++detached_) {
            const GraphUserObjectRef &ref = refs_[detached_];
            CUresult status = DRIVER_CALL(cuUserObjectRetain, ref.object, 1);
            if (status != CUDA_SUCCESS) {
                return status;
            }
            status = DRIVER_CALL(cuGraphReleaseUserObject, ref.graph, ref.object, 1);
            if (status != CUDA_SUCCESS) {
                pw_cuUserObjectRelease(ref.object, 1);
                return status;
            }
        }
        return CUDA_SUCCESS;
    }

    void
    reattach() noexcept
    {
        GILReleaseGuard gil;
        while (detached_ > 0) {
            const GraphUserObjectRef &ref = refs_[--detached_];
            // Moves the reference held here back to the graph. On failure the
            // reference stays with the user object, which leaks the attachment.
            report_cuda_error(
                "cuGraphRetainUserObject",
                DRIVER_CALL(cuGraphRetainUserObject, ref.graph, ref.object, 1, CU_GRAPH_USER_OBJECT_MOVE),
                "failed while returning an attachment to its graph definition; the attachment was leaked"
            );
        }
    }

   private:
    std::vector<GraphUserObjectRef> refs_;
    std::size_t detached_ = 0;
};

}  // namespace

// State held by PreparedExecAttachment between preparation and commit. It keeps
// the exec alive and remembers the size of the owner set before the append, so
// that rollback can drop owners staged for a mutation that CUDA rejected.
struct PreparedExecAttachmentState {
    GraphExecHandle h_exec;
    ExecOwners *owners = nullptr;
    size_t original_size = 0;
    // Set for a child-graph update: returns the child's user objects to its
    // graphs when the transaction ends, committed or not.
    std::unique_ptr<DetachedUserObjects> detached;

    PreparedExecAttachmentState(GraphExecHandle h_exec_, ExecOwners *owners_, size_t original_size_)
        : h_exec(std::move(h_exec_)), owners(owners_), original_size(original_size_)
    {
    }
};

static void
rollback_prepared_exec_attachment(PreparedExecAttachmentState *state) noexcept
{
    if (!state) {
        return;
    }
    if (state->owners) {
        while (state->owners->owners.size() > state->original_size) {
            state->owners->owners.pop_back();
        }
    }
    delete state;
}

GraphExecHandle
create_graph_exec_handle(const GraphHandle &h_source, CUDA_GRAPH_INSTANTIATE_PARAMS *params)
{
    if (!h_source || !*h_source || !params) {
        err = CUDA_ERROR_INVALID_VALUE;
        return {};
    }
    ensure_deferred_cleanup_ready();
    // Allocate the owner before CUDA creates the exec, so that nothing can
    // fail between the two.
    auto box = std::make_shared<GraphExecBox>();
    box->owners = std::make_unique<ExecOwners>();
    std::vector<GraphUserObjectRef> user_objects;
    graph_collect_attachments(h_source, user_objects, box->owners->owners);
    DetachedUserObjects detached(std::move(user_objects));

    CUgraphExec graph_exec = nullptr;
    {
        GILReleaseGuard gil;
        err = detached.detach();
        if (err == CUDA_SUCCESS) {
            err = DRIVER_CALL(cuGraphInstantiateWithParams, &graph_exec, *h_source, params);
        }
        detached.reattach();
    }
    if (err != CUDA_SUCCESS) {
        return {};
    }
    // CUDA can report a specific failure while returning success. The exec is
    // then unusable, so it stays unadopted for the caller to diagnose from
    // params->result_out.
    if (params->result_out != CUDA_GRAPH_INSTANTIATE_SUCCESS) {
        return {};
    }
    if (!graph_exec) {
        err = CUDA_ERROR_INVALID_VALUE;
        return {};
    }

    box->resource = graph_exec;
    return GraphExecHandle(box, &box->resource);
}

CUresult
graph_exec_update(const GraphExecHandle &h_exec, const GraphHandle &h_source, CUgraphExecUpdateResultInfo *result_info)
{
    if (!h_exec || !h_source || !*h_source || !result_info) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    GraphExecBox *box = get_exec_box(h_exec);
    if (!box->resource) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    // Everything that can fail to allocate happens before CUDA changes the exec.
    ensure_deferred_cleanup_ready();
    auto fresh = std::make_unique<ExecOwners>();
    std::vector<GraphUserObjectRef> user_objects;
    graph_collect_attachments(h_source, user_objects, fresh->owners);
    DetachedUserObjects detached(std::move(user_objects));

    CUresult status;
    DeallocationStream last_launch;
    {
        GILReleaseGuard gil;
        status = detached.detach();
        if (status == CUDA_SUCCESS) {
            status = DRIVER_CALL(cuGraphExecUpdate, box->resource, *h_source, result_info);
        }
        detached.reattach();
        if (status == CUDA_SUCCESS) {
            std::scoped_lock lock(box->launch_mutex);
            last_launch = box->last_launch;
        }
    }
    if (status != CUDA_SUCCESS) {
        // As with the CUDA user objects this replaces, a rejected update
        // adopts nothing: the exec keeps its owners and `fresh` is dropped.
        return status;
    }

    // Future launches use the new owners. Launches in flight may still use
    // the previous ones.
    std::unique_ptr<ExecOwners> previous = std::exchange(box->owners, std::move(fresh));
    retire_owners(std::move(previous), last_launch);
    return CUDA_SUCCESS;
}

CUresult
graph_exec_launch(const GraphExecHandle &h_exec, const StreamHandle &h_stream)
{
    if (!h_exec || !h_stream) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    GraphExecBox *box = get_exec_box(h_exec);
    if (!box->resource) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUstream stream = as_cu(h_stream);
    // A launch needs a record only when it uses a resource that this exec owns.
    const bool record = !box->owners->owners.empty();

    // A default-stream token names a stream only together with the current
    // context, and the per-thread token also with the calling thread.
    const bool is_token = is_default_stream_token(stream);
    CUcontext current = nullptr;
    if (record && is_token) {
        const CUresult status = DRIVER_CALL(cuCtxGetCurrent, &current);
        if (status != CUDA_SUCCESS) {
            return status;
        }
        if (!current) {
            return CUDA_ERROR_INVALID_CONTEXT;
        }
    }
    const std::thread::id tid = stream == CU_STREAM_PER_THREAD ? std::this_thread::get_id() : std::thread::id{};
    // A stream is identified by its CUstream, not by its handle: each launch on
    // a stream that another library owns arrives with a new handle.
    const auto is_recorded = [&](const DeallocationStream &last) noexcept {
        if (!last.h_stream || as_cu(last.h_stream) != stream) {
            return false;
        }
        return !is_token || (as_cu(get_stream_context(last.h_stream)) == current && last.ptds_tid == tid);
    };

    // Resolve the table before taking the lock: a fill acquires the GIL, and
    // nothing under launch_mutex may acquire it. The raw p_ call below relies
    // on this.
    if (!ensure_fn_table(FnTable::driver)) {
        report_unavailable_fn(FnTable::driver, "cuGraphLaunch");
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    DeallocationStream replacement;  // built outside the lock, only when needed
    bool have_replacement = false;
    DeallocationStream replaced;  // released after the lock
    for (;;) {
        {
            GILReleaseGuard gil;
            std::scoped_lock lock(box->launch_mutex);
            const bool recorded = !record || is_recorded(box->last_launch);
            if (recorded || have_replacement) {
                if (!recorded) {
                    replaced = std::exchange(box->last_launch, std::move(replacement));
                }
                // The record precedes the launch, so that the owners outlive it
                // and nothing can fail once it has started.
                const CUresult status = p_cuGraphLaunch(box->resource, stream);  // raw: under launch_mutex
                if (status != CUDA_SUCCESS && !recorded) {
                    // No launch started on this stream. Restore the stream of
                    // the launch that may still be in flight.
                    std::swap(box->last_launch, replaced);
                }
                return status;
            }
        }
        if (!make_deallocation_stream(h_stream, replacement)) {
            const CUresult status = get_last_error();
            return status != CUDA_SUCCESS ? status : CUDA_ERROR_INVALID_CONTEXT;
        }
        have_replacement = true;
    }
}

CUresult
graph_prepare_exec_attachment(
    const GraphExecHandle &h_exec, OpaqueHandle owner0, OpaqueHandle owner1, PreparedExecAttachment *out_prepared
)
{
    if (!out_prepared) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    out_prepared->reset();
    if (!h_exec) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    GraphExecBox *box = get_exec_box(h_exec);
    if (!box->resource) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    ExecOwners *owners = box->owners.get();
    const size_t original_size = owners->owners.size();
    const size_t additions =
        static_cast<size_t>(static_cast<bool>(owner0)) + static_cast<size_t>(static_cast<bool>(owner1));
    // Reserve before staging so that rollback and commit cannot allocate.
    owners->owners.reserve(original_size + additions);
    PreparedExecAttachment prepared(
        new PreparedExecAttachmentState(h_exec, owners, original_size),
        PreparedExecAttachmentDeleter{rollback_prepared_exec_attachment}
    );
    if (owner0) {
        owners->owners.emplace_back(std::move(owner0));
    }
    if (owner1) {
        owners->owners.emplace_back(std::move(owner1));
    }
    *out_prepared = std::move(prepared);
    return CUDA_SUCCESS;
}

CUresult
graph_prepare_exec_child_graph(
    const GraphExecHandle &h_exec, const GraphHandle &h_child, PreparedExecAttachment *out_prepared
)
{
    if (!out_prepared) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    out_prepared->reset();
    if (!h_exec || !h_child || !*h_child) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    GraphExecBox *box = get_exec_box(h_exec);
    if (!box->resource) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    std::vector<GraphUserObjectRef> user_objects;
    std::vector<OpaqueHandle> child_owners;
    graph_collect_attachments(h_child, user_objects, child_owners);

    ExecOwners *owners = box->owners.get();
    const size_t original_size = owners->owners.size();
    // Reserve before staging so that rollback and commit cannot allocate.
    owners->owners.reserve(original_size + child_owners.size());
    PreparedExecAttachment prepared(
        new PreparedExecAttachmentState(h_exec, owners, original_size),
        PreparedExecAttachmentDeleter{rollback_prepared_exec_attachment}
    );
    prepared->detached = std::make_unique<DetachedUserObjects>(std::move(user_objects));
    for (OpaqueHandle &owner : child_owners) {
        owners->owners.emplace_back(std::move(owner));
    }
    const CUresult status = prepared->detached->detach();
    if (status != CUDA_SUCCESS) {
        return status;  // Dropping `prepared` restores the graphs and the owner set.
    }
    *out_prepared = std::move(prepared);
    return CUDA_SUCCESS;
}

void
graph_commit_exec_attachment(PreparedExecAttachment &prepared) noexcept
{
    delete prepared.release();
}

}  // namespace cuda_core::rt
