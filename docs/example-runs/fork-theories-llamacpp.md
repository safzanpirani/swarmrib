# fork_theories 20261218-124445

backend: openai inkling-2-mini
trunk: 120,000 chars

```
kind        reqs    prompt    cached    fresh  written   output    hit     sec
all           15    513283    473088    40195        0     4005  92.2%   48.65
gen           14    479150    473088     6062        0     4004  98.7%   36.93
warm           1     34133         0    34133        0        1   0.0%   11.72
```

## Round 1

### branch 0: cancellation and cleanup

This is asyncio’s event-loop/task core: `BaseEventLoop` schedules callbacks and I/O, `Task` wraps coroutines, and `Handle`/`TimerHandle` carry cancellable callbacks.

Assumption: cancellation is cooperative and cleanup is deferred to the loop, not synchronous teardown.

- Consequence: cancellation must be delivered as `CancelledError` at await points and propagated through `_fut_waiter`/done callbacks, so tasks may catch/ignore it and cleanup runs in `finally`/`aclose`/`shutdown_*`.
- Consequence: resources are held weakly and finalized by the loop (`_asyncgens`, weak task sets, `_scheduled`/`_ready`, executor shutdown), so unclosed loops/tasks are diagnosed later via `ResourceWarning`/exception handlers rather than reclaimed immediately.

### branch 1: fairness between tasks

The code is asyncio’s event loop/task scheduler (`base_events.py`, `tasks.py`, `events.py`). It schedules callbacks/tasks cooperatively: ready handles run FIFO, tasks yield control at await points, and no task is preempted mid-step.

Assumption: fairness comes from bounded, explicit yields plus FIFO ready-queue order, not from time-slicing.
- Consequence: a task that never awaits/yields can starve others; fairness depends on tasks yielding.
- Consequence: ordering is deterministic-ish FIFO for ready callbacks, but not strict priority/deadline scheduling.

### branch 2: latency under load

This is asyncio’s core event loop and task scheduler (`base_events.py`, `tasks.py`, `events.py`). It is cooperative, single-threaded, and explicitly scheduled rather than preemptive.

Assumption: callbacks/tasks are short, non-blocking, and the loop is the only scheduler.
- One long/blocking callback delays every ready callback and I/O event behind it, so tail latency is set by the slowest run-to-completion unit.
- Under load, throughput and latency are governed by scheduling order and queue/heap behavior (`_ready`, `_scheduled`, `Task` wakeups), not by fairness or preemption.

### branch 3: failure isolation

This is asyncio’s event-loop core: `base_events.py` (loop, handles, servers, sendfile/subprocess), `tasks.py` (Task/gather/wait/sleep), and `events.py` (Handle/TimerHandle/loop policy). Failures are contained at callback/task boundaries so the loop survives and reports them.

Assumption: every scheduled unit of work is an isolated failure domain whose exceptions are caught and routed to the loop’s exception handler rather than propagating into the scheduler.

Consequences: (1) a bad callback/task cannot corrupt or stop the loop; it is logged/handled and the loop continues. (2) cancellation/timeout is enforced per task/future, so one failing or cancelled unit does not take down siblings.

### branch 4: thread-safety

This is asyncio’s base event loop (`base_events.py`) plus task scheduling (`tasks.py`, `events.py`). It is a single-threaded loop with explicit thread-safe handoff.

Assumption: all loop-owned state is mutated only on the loop thread; cross-thread interaction is marshalled through `call_soon_threadsafe`/`_write_to_self`, not locks.

Consequences: (1) non-thread-safe methods may assume the current thread is the loop thread (debug-checked via `_check_thread`), while thread-safe methods enqueue work and wake the loop; (2) `_ready`, `_scheduled`, `_current_tasks`, and task registration are intentionally unsynchronized, so correctness depends on discipline: no direct mutation from other threads and no shared mutable state outside the loop.

### branch 5: backpressure

The code is asyncio’s core event loop/task machinery: `BaseEventLoop` (ready queue, timer heap, `_run_once`), `Task`/`Future` scheduling, and flow-control hooks (`drain`, `pause_reading`/`resume_reading`, `_SendfileFallbackProtocol`).

Assumption: asynchronous progress is governed by explicit readiness and cancellation signals, not by unbounded buffering.
- Consequence: producers must await drain/resume points (e.g. `_sendfile_fallback` awaits `proto.drain()`), so slow consumers throttle writes.
- Consequence: cancellation and timeouts propagate through futures/tasks (`wait_for`, `gather`, `_cancel_and_wait`), keeping backpressure bounded and recoverable.

### branch 6: testability

asyncio’s base event loop, task scheduler, and handle/future primitives. They separate I/O multiplexing, timed/immediate callbacks, and task lifecycle into explicit, inspectable objects.

Assumption: testability comes from making scheduling and state transitions deterministic and injectable rather than implicit in OS/thread timing.

Consequences: callbacks/tasks can be driven and asserted in controlled order; failures can be isolated to handles, futures, tasks, and the loop’s state machine.

### branch 7: memory growth in long-running servers

The code is asyncio’s event-loop core: `base_events.py` (`BaseEventLoop`, `Server`, `_run_once`) plus `tasks.py`/`events.py` (`Task`, `Handle`, `TimerHandle`).

Assumption: long-running servers accumulate many short-lived handles/tasks/timers, and the loop keeps only bounded/weak bookkeeping plus lazy cleanup, so growth is governed by retained references and cleanup policy rather than by per-event allocation.

Consequences: (1) cancelled/expired timer handles and completed tasks can linger in heaps/weak sets until cleanup thresholds or GC, so memory grows with churn; (2) callbacks/tasks must not retain large objects via `_args`, `_context`, `_source_traceback`, or `_coro`, because the loop’s weak/lazy bookkeeping does not itself bound user-held references.

## Rewound branch 7 at char 160

The code is asyncio’s event-loop core: `base_events.py` (`BaseEventLoop`, `Server`, `_run_once`) plus `tasks.py`/`events.py` (`Task`, `Handle`, `TimerHandle`).


## Round 2

### alternative 0: callbacks may run on any thread

Assumption: callbacks may run on any thread.
- Consequence: every scheduled callback must be queued through `call_soon_threadsafe`/`_write_to_self`, so the loop wakes and drains the ready queue; unbounded `_ready`/`_scheduled` growth can occur if callbacks enqueue faster than the loop drains.
- Consequence: per-callback context/traceback and task bookkeeping (`_scheduled_tasks`, `_eager_tasks`, `_current_tasks`) are retained until the task/handle completes, so long-running servers can accumulate weak/strong references and heap entries if tasks/handles are not cancelled or drained.

### alternative 1: the event loop can be paused for seconds at a time

Assumption: the event loop can be paused for seconds at a time.
Consequence: timers scheduled with `call_later`/`call_at` sit in the `_scheduled` heap and are only processed in `_run_once`, so a long pause can leave many pending timer handles.
Consequence: cancelled timer handles are not removed eagerly; cleanup is deferred until the heap is large (`_MIN_SCHEDULED_TIMER_HANDLES`) and mostly cancelled (`_MIN_CANCELLED_TIMER_HANDLES_FRACTION`), so memory grows with the number of live/cancelled timers between cleanups.

### alternative 2: most tasks are cancelled before they finish

Assumption: most tasks are cancelled before they finish.
- Cancelled `TimerHandle`s accumulate in `self._scheduled`; `_run_once` only pops cancelled handles from the head of the heap, so a long-lived loop can retain many dead timer entries until the `_MIN_SCHEDULED_TIMER_HANDLES`/`_MIN_CANCELLED_TIMER_HANDLES_FRACTION` cleanup triggers.
- Cancelled handles are not removed from `_ready`; `_run_once` skips them at execution time, so a burst of cancellations can leave a large backlog of dead handles in `_ready` until they are popped.

### alternative 3: there are millions of tasks alive at once

Assumption: there are millions of tasks alive at once.
- Each task keeps a copied `contextvars.Context`, a `_coro`, a `_fut_waiter`, and a `_context`; these are per-task heap objects, so memory grows linearly with live tasks, not with the number of I/O events.
- `_scheduled` is a heap of `TimerHandle`s and `_ready` is a deque of `Handle`s; cancelled handles are only pruned when `_MIN_SCHEDULED_TIMER_HANDLES` (100) and 50% cancelled are exceeded, so stale handles and their `_source_traceback`s can accumulate between cleanups.

### alternative 4: every I/O call can fail spuriously

Assumption: every I/O call can fail spuriously.
- Consequence: loops/retries must be bounded and must not retain unbounded per-attempt state.
- Consequence: long-lived servers need explicit cancellation/cleanup of pending handles, tasks, and waiters, not just “fire and forget” callbacks.

### alternative 5: the clock can jump backwards

Assumption: the clock can jump backwards.
- `_run_once` computes `timeout = min(max(0, when - self.time()), MAXIMUM_SELECT_TIMEOUT)` and `end_time = self.time() + self._clock_resolution`, so a backward clock jump makes `timeout` 0 and `end_time` earlier, causing the loop to spin/poll more often and run timers early.
- `call_later`/`call_at` schedule `when = self.time() + delay`; if `time()` moves backward, the same absolute `when` is reached earlier, so timers fire sooner and the ready queue can grow (more callbacks per iteration), increasing memory pressure in long-running servers.
