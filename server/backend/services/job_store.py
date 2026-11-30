import asyncio
from collections import defaultdict
from schemas.jobs import ProcessingJob

jobs: dict[str, ProcessingJob] = {}
_subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = defaultdict(list)


def _notify(job: ProcessingJob) -> None:
    listeners = list(_subscribers.get(job.id, ()))
    if not listeners:
        return
    payload = job.model_dump(mode="json")
    for loop, queue in listeners:
        if not loop.is_closed():
            loop.call_soon_threadsafe(queue.put_nowait, payload)


def subscribe_job(job_id: str) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    _subscribers[job_id].append((loop, queue))
    return loop, queue


def unsubscribe_job(job_id: str, listener: tuple[asyncio.AbstractEventLoop, asyncio.Queue]) -> None:
    listeners = _subscribers.get(job_id)
    if not listeners:
        return
    try:
        listeners.remove(listener)
    except ValueError:
        pass
    if not listeners:
        _subscribers.pop(job_id, None)


def create_job(job: ProcessingJob):
    jobs[job.id] = job


def get_job(job_id: str):
    return jobs.get(job_id)


def update_job(job_id: str, **kwargs):
    job = jobs.get(job_id)
    if job:
        for key, value in kwargs.items():
            setattr(job, key, value)
        _notify(job)


def update_file(job_id: str, file_id: str, **kwargs):
    job = jobs.get(job_id)
    if not job:
        return
    for file in job.files:
        if file.id == file_id:
            for key, value in kwargs.items():
                setattr(file, key, value)
            break
    _notify(job)
