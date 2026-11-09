"""Durable aggregate page visits; no chat text, names, or IP addresses."""

import io
import json
import os
import threading
import time

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

STATS_REPO = "Umranz/Shruti-Soft-Chat-Stats"
RECENT_LIMIT = 512


class VisitorStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._cached = None
        self._cached_at = 0.0

    def _remember(self, total):
        self._cached = total
        self._cached_at = time.monotonic()
        return total

    def _read(self):
        token = os.environ.get("HF_VISITOR_TOKEN")
        if not token:
            raise RuntimeError("Visitor storage is not configured.")
        api = HfApi(token=token)
        info = api.dataset_info(STATS_REPO)
        if info.private is not True:
            raise RuntimeError("Visitor storage must remain private.")
        path = hf_hub_download(STATS_REPO, "visitors.json", repo_type="dataset",
                               revision=info.sha, token=token)
        with open(path, encoding="utf-8") as source:
            data = json.load(source)
        if (type(data.get("visitors")) is not int or data["visitors"] < 0
                or not isinstance(data.get("recent_ids"), list)
                or len(data["recent_ids"]) > RECENT_LIMIT):
            raise RuntimeError("Invalid visitor counter data.")
        return data, (api, info.sha)

    def _write(self, data, snapshot):
        api, parent = snapshot
        api.upload_file(
            repo_id=STATS_REPO, repo_type="dataset", path_in_repo="visitors.json",
            path_or_fileobj=io.BytesIO(json.dumps(data).encode("utf-8")),
            parent_commit=parent, commit_message="Update aggregate page visits",
        )

    def total(self):
        if self._cached is not None and (time.monotonic() - self._cached_at < 30
                                        or self._lock.locked()):
            return self._cached
        with self._lock:
            data, _ = self._read()
            return self._remember(data["visitors"])

    def visit(self, visit_id):
        with self._lock:
            for attempt in range(5):
                data, snapshot = self._read()
                if visit_id in data["recent_ids"]:
                    return self._remember(data["visitors"])
                data["visitors"] += 1
                data["recent_ids"] = (data["recent_ids"] + [visit_id])[-RECENT_LIMIT:]
                try:
                    self._write(data, snapshot)
                    return self._remember(data["visitors"])
                except HfHubHTTPError as error:
                    if (error.response is None or error.response.status_code not in (409, 412)
                            or attempt == 4):
                        raise
        raise RuntimeError("Visitor update did not complete.")
