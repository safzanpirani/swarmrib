# fork_theories 20261218-124216

backend: openai qwen4-35b-a3b-iq4_xs
trunk: 120,000 chars

```
kind        reqs    prompt    cached    fresh  written   output    hit     sec
all           15    399350         0   399350        0     4147   0.0%   98.84
gen           14    372783         0   372783        0     4146   0.0%   93.53
warm           1     26567         0    26567        0        1   0.0%    5.31
```

## Round 1

### branch 0: cancellation and cleanup

Assumption: Cancellation in this codebase is not an abrupt termination but a **cooperative state transition** where the responsibility of resource reclamation lies with the *initiator* of the cancellation, not the *target*.

This design theory prioritizes preventing "zombie" states (tasks that are logically dead but holding resources) by ensuring the initiator waits for the target to acknowledge the transition via standard completion protocols.

### Consequence 1: The `await` Barrier in Cleanup
The code strictly forbids "fire-and-forget" cancellation during critical shutdown paths, necessitating an explicit wait barrier (`_cancel_and_wait`).
*   **Derivation**: In `tasks.py`, `_cancel_and_wait` creates a temporary `waiter` Future and attaches it to the target's done callbacks. It calls `.cancel()` (requesting state change) but then immediately blocks on `await waiter`.
*   **Mechanism**: This enforces that the initiator cannot proceed until the target has fully traversed its cleanup logic (running `finally` blocks and releasing internal locks).

### Consequence 2: Decoupled Resource Release from Logical Termination
Resource cleanup is implemented via decoupled callbacks (`add_done_callback`) rather than inline execution within the cancellation routine.
*   **Derivation**: In `tasks.py`, functions like `_wait` and `_on_completion` rely on callbacks to trigger side effects (like cancelling timers or removing items from sets) only *after* the Future is confirmed done.
*   **Mechanism**: This ensures that cleanup logic runs even if the cancellation fails, is ignored by the coroutine, or results in an exception, maintaining system consistency without relying on the cooperative target's behavior.

### branch 1: fairness between tasks

**Assumption:** The scheduler operates as a non-preemptive, single-threaded cooperative multitasker that strictly enforces fairness by treating the event loop iteration as an atomic synchronization barrier for all runnable tasks.

This theory is derived from the following mechanisms in `base_events.py` and `tasks.py`:

1.  **Strict Turn-Taking via `_run_once`**:
    The method `BaseEventLoop._run_once` calculates a fixed number of callbacks to execute (`ntodo = len(self._ready)`) at the start of an iteration. It iterates exactly this many times, executing `handle._run()` for each. This guarantees that tasks added to the ready queue *during* the current iteration are deferred to the next, preventing long-running chains of synchronous callbacks from starving other pending I/O or timer events.

2.  **Cooperative Suspension via `Task.__step`**:
    The `Task.__step_run_and_handle_result` method advances a coroutine by exactly one step (`coro.send(None)`). If the coroutine yields a Future (indicating an await point), the task suspends and registers a callback (`__wakeup`) to resume later. This enforces that a task voluntarily relinquishes control, allowing the event loop to service other tasks before returning to the suspended one.

### branch 2: latency under load

Assumption: The event loop is architected as a strict, single-threaded cooperative scheduler where deterministic execution ordering and zero-lock state mutation are prioritized over raw I/O throughput or parallelism.

**Derivation of Consequences:**

1.  **Non-Blocking Latency Propagation via Executor Offloading**
    To maintain the "zero-lock" invariant and prevent blocking the main thread, all inherently synchronous system calls that introduce variable latency (DNS resolution in `getaddrinfo`, file I/O in `sock_sendfile_fallback`) are explicitly delegated to a `ThreadPoolExecutor`. The event loop never waits on these operations directly; instead, it utilizes `run_in_executor` to wrap them in Futures (`futures.wrap_future`). This ensures that high-latency blocking operations do not stall the `_run_once` cycle, preserving the scheduler's ability to service other ready callbacks while the I/O completes asynchronously.

2.  **O(1) Latency Determinism via Hierarchical Scheduling**
    The loop guarantees predictable wake-up latency by decoupling immediate work from timed work using distinct data structures: a `collections.deque` for FIFO `_ready` callbacks and a binary heap (`heapq`) for `_scheduled` timers. In `_run_once`, the system calculates a precise sleep duration based on the minimum timestamp in the heap (`self._scheduled[0]._when`). This design ensures that callback execution latency is bounded by the clock resolution and the cost of processing the current ready queue, rather than being subject to linear scans or contention, providing deterministic timing behavior under load.

### branch 3: failure isolation

Assumption: The event loop operates as a hostile execution environment where every callback and coroutine step is treated as a potential fault domain, requiring explicit isolation to prevent a single failure from corrupting the global scheduler state or halting I/O processing.

**Consequence 1: Exception Containment via `Handle._run`**
The scheduler enforces strict boundary checking in `base_events.py`. The function `BaseEventLoop._run_once` iterates over ready callbacks, delegating execution to `events.Handle._run`. This method wraps the user callback in a `try...except BaseException` block. This ensures that if a callback raises an unhandled exception (even a `KeyboardInterrupt` or `SystemExit`), the error is intercepted and routed to `call_exception_handler` rather than propagating up the stack. This prevents the `while True` loop in `run_forever` from crashing, allowing subsequent scheduled tasks to execute despite individual failures.

**Consequence 2: State Integrity Preservation via `Task.__step_run_and_handle_result`**
The task execution engine isolates coroutine state transitions from result processing logic. In `tasks.py`, `Task.__step_run_and_handle_result` separates the advancement of the coroutine (`coro.send` or `coro.throw`) from the handling of its output. If the coroutine raises an exception, it is caught and delegated to `Future.set_exception`. Crucially, if the yielded result is invalid (e.g., yielding a generator or a non-future object), the code constructs a specific `RuntimeError` and schedules it via `call_soon`, rather than raising it immediately. This guarantees that the `Task` object remains in a valid state for garbage collection and cleanup (`__del__`), preventing "zombie" tasks from blocking loop termination or leaking resources.

### branch 4: thread-safety

Assumption: The event loop operates as a single-threaded "actor," where mutable state is exclusively owned by the thread currently executing `_run_once`, and external interactions are strictly mediated through explicit synchronization primitives rather than shared memory.

**Derivation:**

1.  **Separation of Scheduling and Execution Contexts**:
    Methods like `call_soon` (internal scheduling) assume ownership of `_ready` without locking, enforcing single-threaded access via `_check_thread`. Conversely, `call_soon_threadsafe` acts as the sole authorized entry point for foreign threads, bypassing thread checks and utilizing `_write_to_self` to safely signal the I/O multiplexer (`_run_once`) across thread boundaries.

2.  **Deterministic State Transitions**:
    Critical state variables (e.g., `Task._fut_waiter`, `_must_cancel`) are treated as private to the running task's execution frame. Thread safety is achieved not by protecting these fields with mutexes, but by restricting modifications to the specific callback (`__step` or `__wakeup`) scheduled on the event loop thread, ensuring that state mutations occur sequentially within the loop's iteration cycle.

### branch 5: backpressure

Assumption: The event loop maintains a strict separation between the *scheduler* (the `Handle` and `_ready` queue in `base_events.py`) and the *executor* (the coroutine/task execution context in `tasks.py`), treating all control flow transfers as non-blocking, asynchronous message passing rather than synchronous function calls.

**Consequence 1: Decoupled Execution via Context-Aware Handles**
The system prevents unbounded stack growth by wrapping callbacks in `Handle` objects (`events.py`) that encapsulate the callback, arguments, and a `contextvars.Context`. The `BaseEventLoop._run_once` method processes these from a flat `_ready` deque rather than recursing into coroutines. This ensures that backpressure is applied at the *scheduling* layer; if callbacks are produced faster than they can be run, the system relies on the finite capacity of the `_ready` deque and the `MAXIMUM_SELECT_TIMEOUT` to throttle I/O polling, rather than allowing deep call stacks to exhaust memory or block the thread.

**Consequence 2: Cooperative Yielding via Future Chaining**
Tasks do not hold resources while waiting; instead, they suspend execution by yielding a `Future` to the scheduler (`tasks.py:__step_run_and_handle_result`). When a task awaits an I/O operation (like `sock_sendfile`), it registers a callback (`__wakeup`) and returns control immediately. This shifts backpressure management to the application logic: if a producer generates data faster than the transport can consume, the transport's protocol must pause reading (`_SendfileFallbackProtocol.pause_reading`), causing the task to suspend on a future that is not yet resolved, effectively stalling the coroutine without consuming CPU cycles or blocking the event loop thread.

### branch 6: testability

Assumption: The event loop's state and lifecycle are deterministically observable through explicit, queryable methods (`is_running`, `is_closed`, `get_debug`) rather than relying on implicit internal flags or external side effects.

**Consequence 1:**
Test harnesses can verify loop integrity without accessing private attributes (e.g., `_closed`, `_thread_id`). The public API surface (`close()`, `run_forever()`) enforces state transitions that tests can assert against directly, making regression detection reliable across refactors.

**Consequence 2:**
Concurrency safety assertions are testable via `_check_thread()` and `_check_running()`. Tests can deliberately violate thread affinity or re-entrancy to confirm that runtime guards fire correctly, validating the loop's defensive contracts without requiring complex mocking of internal scheduling state.

### branch 7: memory growth in long-running servers

Assumption: The event loop acts as a **centralized, monolithic state container** where the lifecycle of every scheduled operation (Task, Handle) is strictly bound to the mutable heap of the single `BaseEventLoop` instance, rather than being encapsulated in isolated, garbage-collectable execution contexts.

This design theory posits that memory stability relies on the explicit decoupling of **scheduling registration** from **execution completion**, necessitating manual intervention to break strong reference cycles inherent in callback-driven architectures.

### Consequences

1.  **Accumulation of "Zombie" Timers via WeakSet Reliance:**
    The loop maintains `_scheduled` (a `list`/heap) and `_ready` (a `deque`) as strong references. While the code attempts to mitigate memory growth through `_timer_handle_cancelled` and periodic cleanup in `_run_once`, the system fundamentally relies on the garbage collector to reclaim cancelled handles that are still referenced by the heap or external futures. In long-running servers, if a large volume of short-lived timers is created and cancelled faster than the loop's heuristic cleanup triggers (defined by `_MIN_SCHEDULED_TIMER_HANDLES`), the `_scheduled` heap will grow unbounded with dead entries, causing memory creep despite the objects being logically "cancelled."

2.  **Context Retention in Callback Chains:**
    The `Handle` class stores `_args`, `_callback`, and `_context` (`contextvars`) as strong attributes. Because the loop's core design pushes these handles into persistent queues (`_ready`, `_scheduled`) rather than executing them immediately, any closure or argument captured by a callback remains alive in memory for the entire duration of its scheduling latency. This prevents the reclamation of large object graphs (e.g., request payloads) attached to callbacks that are stalled behind slow I/O operations or blocked selectors, making the loop's queue depth a direct proxy for active memory retention.

## Rewound branch 0 at char 0



## Round 2

### alternative 0: callbacks may run on any thread

Assumption: callbacks may run on any thread.
**Consequence 1 (Cancellation is a request, not an event).** Because the canceller and the target can be on different threads, no single actor holds exclusive state. `Task.cancel()` in `tasks.py` therefore cannot atomically set a "cancelled" flag and stop execution — it can only increment `_num_cancels_requested`, attempt `_fut_waiter.cancel(msg=msg)`, or raise `_must_cancel`. The coroutine itself decides whether to honour the request via `try/except CancelledError/finally`. `Handle.cancel()` in `events.py` similarly just flips `_cancelled = True`; the handle is skipped lazily at pop-time inside `_run_once`, never torn down mid-flight.

**Consequence 2 (Cleanup must be idempotent and externally observable).** Since any callback may arrive late — after a peer disconnect, after shutdown, after cancellation already propagated — teardown paths are guarded by `done()` checks rather than locks. `Server._wakeup` iterates `_waiters` only if not `None`; `_detach` decrements `_active_count` before checking; `shield`'s `_inner_done_callback` guards on `outer.cancelled()`. The event loop's own `_run_once` periodically sweeps `_scheduled` for cancelled timer handles using a ratio threshold (`_MIN_SCHEDULED_TIMER_HANDLES`) rather than maintaining exact counts, tolerating drift from concurrent cancellation.

### alternative 1: the event loop can be paused for seconds at a time

Assumption: the event loop can be paused for seconds at a time.
**Consequence 1 (Cancellation is a hint, not a guarantee).** Because the loop can stall arbitrarily between a cancel request and its delivery, `Task.cancel()` cannot synchronously mark the task cancelled. It must set `_must_cancel` / call `_fut_waiter.cancel()` and *return* without knowing the outcome — giving the coroutine a chance to swallow the exception (`try/except CancelledError`). This is why `cancelling()`/`uncancel()` counters exist: cancellation is a request that can be denied, not a state transition.

**Consequence 2 (Cleanup must be idempotent and re-entrant).** Since any cleanup path may itself be cancelled mid-execution, teardown cannot rely on completing in one shot. `shield()`, `_cancel_and_wait()`, and `Server.wait_closed()` all use the same pattern: register a done-callback that sets a separate waiter future, then `await` *that* — so the cleanup coroutine survives cancellation of the thing it is cleaning up. The `_run_once` timer-heap pruning (checking `_cancelled` flags rather than removing handles eagerly) follows from the same premise: stale entries are harmless and cheaper to skip at iteration time than to purge at cancel time.

### alternative 2: most tasks are cancelled before they finish

Assumption: most tasks are cancelled before they finish.
Assumption: most tasks are cancelled before they finish.

**Consequence 1: Cancellation is cooperative and multi-step, not immediate.**

`Task.cancel()` does not mark the task done. It either propagates `CancelledError` into a child future via `self._fut_waiter.cancel()`, or sets `_must_cancel = True` so that the next `__step()` invocation throws the exception into the coroutine. The coroutine may catch it, clean up, and even return a value. This is visible in `__step_run_and_handle_result`: after `coro.throw(exc)`, if `StopIteration` fires and `_must_cancel` is still set, the task is explicitly cancelled via `super().cancel()` — acknowledging that the coroutine completed on its own terms but cancellation was still requested. The `_num_cancels_requested` counter (incremented by `cancel()`, decremented by `uncancel()`) tracks outstanding requests so callers can verify cleanup actually happened.

**Consequence 2: Cleanup paths are duplicated and layered to handle partial completion.**

Because a task may be cancelled at any point in its lifecycle, every aggregation primitive carries its own cancellation logic rather than relying on a single teardown path. `gather` builds a `_GatheringFuture` that cancels all children but does not itself become cancelled unless `_cancel_requested` is set — and even then it propagates via exception rather than state transition. `shield` creates an outer future whose `_outer_done_callback` explicitly removes the inner done-callback, preventing a race where cleanup touches a freed object. `wait_for` wraps the target in `timeouts.timeout`, cancels on expiry, and then calls `_cancel_and_wait` — a separate coroutine that awaits a dedicated waiter rather than awaiting the cancelled future directly, ensuring the cancellation handler itself remains cancellable. Each layer exists because the assumption is violated in practice: tasks are not cleanly terminated, they are interrupted mid-flight at unpredictable points.

### alternative 3: there are millions of tasks alive at once

Assumption: there are millions of tasks alive at once.
**Consequence 1 (WeakSet task registry):** Tasks register themselves in `_scheduled_tasks`, a `weakref.WeakSet`. The loop holds no strong reference. A task whose caller drops all references is garbage-collected immediately, and its `__del__` fires the "Task was destroyed but it is pending!" diagnostic through `call_exception_handler`. This makes leaks visible without preventing them—trading deterministic cleanup for scalability.

**Consequence 2 (Cancellation as cooperative request):** `Task.cancel()` increments `_num_cancels_requested`, throws `CancelledError` into the coroutine, and returns `True` optimistically—but does *not* mark the task done. The coroutine may catch the exception, suppress it, and return a value. Only when the coroutine actually terminates with `CancelledError` does `super().cancel()` finalize the future. This cooperative design lets cleanup code run (`try/finally`, `shield`) but means cancellation is never guaranteed to propagate through nested awaits without explicit checking via `cancelling()`/`uncancel()`.

### alternative 4: every I/O call can fail spuriously

Assumption: every I/O call can fail spuriously.
**Consequence 1: Deferred Cancellation Propagation.**
Because a cancellation request (`Task.cancel()`) targets an operation that might fail, the system treats cancellation as an asynchronous state transition rather than a synchronous action. In `tasks.py`, `Task.cancel()` sets `_must_cancel = True` and returns immediately if the task is waiting on a future that refuses to cancel (e.g., shielding). The actual cleanup is deferred until `__step` runs again, where the `CancelledError` is thrown into the coroutine via `coro.throw()`. This ensures the event loop remains responsive even if the underlying I/O operation cannot be immediately aborted.

**Consequence 2: Explicit Resource Reclamation.**
Since operations are assumed to fail or hang, resources (sockets, file descriptors) cannot rely on garbage collection for cleanup. The code enforces explicit lifecycle management in `base_events.py`. For example, `_connect_sock` uses a `try/except/finally` block where `sock.close()` is called unconditionally if connection fails, and `_SendfileFallbackProtocol` swaps the protocol to handle flow control explicitly during transfer. This prevents resource leaks when the "spuriously failing" assumption manifests as a timeout or partial write.

### alternative 5: the clock can jump backwards

Assumption: the clock can jump backwards.
Consequence 1: cancellation cannot be a single atomic state transition, because a handle marked `_cancelled = True` may still sit in `self._scheduled` and will eventually be popped by the heap ordering in `_run_once()`. The code therefore treats cancellation as a two-phase operation: the flag is set immediately (in `Handle.cancel()`), but physical removal from the scheduler is deferred to the next loop iteration. This is why `_run_once()` begins with a cleanup pass that checks `handle._cancelled` on scheduled handles before computing the select timeout—otherwise a cancelled handle at the head of the heap would pin the timeout to zero and spin the loop.

Consequence 2: every cooperative await point must be independently cancellable rather than relying on an outer scope to tear down nested work. This is why `Task.cancel()` propagates into `self._fut_waiter.cancel()` first, and only falls back to setting `_must_cancel` when no future is pending—the coroutine itself runs arbitrary code between suspension points, so the runtime cannot interrupt it mid-step. Cleanup responsibility is pushed down: each awaited future must handle its own cancellation (e.g., `_GatheringFuture.cancel()` iterates children), and `shield()` exists specifically to break this propagation chain when a caller wants an inner task to survive outer cancellation.
