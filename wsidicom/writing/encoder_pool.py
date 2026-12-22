#    Copyright 2021, 2022, 2023 SECTRA AB
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

"""Priority-based encoder pool for parallel tile encoding."""

import contextlib
from threading import Thread
from types import TracebackType

from wsidicom.thread import (
    CancelableQueue,
    CancellationToken,
    Cancelled,
    PriorityCancelableQueue,
    ShutdownSentinel,
    WriteOnlyQueue,
)
from wsidicom.writing.tasks import CoordinatePriority


class EncoderPool:
    """Pool of encoder worker threads taking tasks from a bounded priority queue.

    The queue is the only place tasks wait, so a full queue stops the producers
    until a worker takes a task.

    A worker never puts on the task queue. A task that follows from another is
    run by the same worker. A worker therefore only waits
    for output queues, and the producers waiting for the task queue can not be
    part of a cycle.
    """

    def __init__(
        self,
        num_workers: int,
        input_queue_maxsize: int | None = None,
        *,
        token: CancellationToken,
    ) -> None:
        """Create an encoder pool.

        Parameters
        ----------
        num_workers: int
            Number of encoder worker threads.
        input_queue_maxsize: int | None
            Maximum number of tasks waiting for a worker. If None, the number of
            workers. Provides backpressure when full.
        token: CancellationToken
            Shared cancellation token for fail-fast teardown. A worker that
            fails cancels it, and all blocking queue operations observe it so
            the pipeline unwinds instead of deadlocking.

        Raises
        ------
        ValueError
            If `num_workers` is below 1.
        """
        if num_workers < 1:
            raise ValueError(f"Number of workers must be at least 1, not {num_workers}")
        self._token = token
        self._input_queue: CancelableQueue[CoordinatePriority | ShutdownSentinel] = (
            PriorityCancelableQueue(maxsize=input_queue_maxsize or num_workers)
        )
        self._workers = [
            Thread(target=self._worker_loop, name=f"EncoderWorker-{index}")
            for index in range(num_workers)
        ]

    def start(self) -> None:
        """Start the worker threads."""
        if any(worker.is_alive() for worker in self._workers):
            raise RuntimeError("Encoder pool is already running")
        for worker in self._workers:
            worker.start()

    @property
    def queue(self) -> WriteOnlyQueue[CoordinatePriority]:
        """The queue for submitting encoding tasks."""
        return self._input_queue

    def shutdown(self, wait: bool = True) -> None:
        """Shutdown the encoder pool, after the submitted tasks are done.

        Parameters
        ----------
        wait: bool
            If True, wait for the workers to finish.
        """
        running = [worker for worker in self._workers if worker.is_alive()]
        # One sentinel per worker, sorted after all tasks. Cancel-aware: on the
        # cancel path the workers have exited and nothing drains the queue.
        with contextlib.suppress(Cancelled):
            for _ in running:
                self._input_queue.put(ShutdownSentinel(), self._token)
        if wait:
            for worker in running:
                worker.join()

    def _worker_loop(self) -> None:
        """Run tasks until a `ShutdownSentinel`, or the token is cancelled.

        A task that follows from another is run here rather than queued, as a
        worker waiting for the task queue could deadlock the pool.

        Any failure cancels the token, which is the single failure channel.
        """
        try:
            task = self._input_queue.get(self._token)
            while not isinstance(task, ShutdownSentinel):
                next_task: CoordinatePriority | None = task
                while next_task is not None and not self._token.is_cancelled():
                    next_task = next_task.run(self._token)
                task = self._input_queue.get(self._token)
        except Cancelled:
            return
        except BaseException as exception:
            self._token.cancel(exception)

    def __enter__(self) -> "EncoderPool":
        """Context manager entry."""
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        """Context manager exit."""
        self.shutdown(wait=True)
        return False
