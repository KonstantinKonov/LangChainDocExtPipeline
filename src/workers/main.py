import logging

from src.core.queue import get_redis_settings
from src.workers.process_document import process_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class WorkerSettings:
    functions = [process_document]
    redis_settings = get_redis_settings()
    max_jobs = 10
    job_timeout = 300


if __name__ == "__main__":
    import asyncio
    from arq import run_worker

    run_worker(WorkerSettings)
