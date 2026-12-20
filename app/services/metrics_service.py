
import time
from collections import Counter
from threading import Lock


metrics_lock = Lock()

application_start_time = time.time()

metrics = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "total_response_time_ms": 0.0,
    "status_codes": Counter()
}


def record_request(status_code: int, response_time_ms: float):
    with metrics_lock:
        metrics["total_requests"] += 1

        if status_code < 400:
            metrics["successful_requests"] += 1
        else:
            metrics["failed_requests"] += 1

        metrics["total_response_time_ms"] += response_time_ms

        metrics["status_codes"][str(status_code)] += 1


def get_metrics():
    with metrics_lock:
        total = metrics["total_requests"]

        average_response_time = (
            metrics["total_response_time_ms"] / total
            if total > 0
            else 0.0
        )

        uptime_seconds = time.time() - application_start_time

        return {
            "total_requests": total,
            "successful_requests": metrics["successful_requests"],
            "failed_requests": metrics["failed_requests"],
            "average_response_time_ms": round(
                average_response_time, 2
            ),
            "uptime_seconds": round(uptime_seconds, 2),
            "status_codes": dict(metrics["status_codes"])
        }
