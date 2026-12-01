import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class HistoryStore:
    """Локальный журнал расчётов в JSONL с мягким удалением и заделом на синхронизацию."""

    def __init__(self, file_path: str | Path, device: str = "windows"):
        self.path = Path(file_path)
        self.device = device
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append_many(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _append(self, record: dict[str, Any]) -> None:
        self._append_many([record])

    def add(
        self,
        mode: str,
        inputs: dict[str, Any],
        result: dict[str, Any],
        preview: str = "",
        title: str = "",
    ) -> dict[str, Any]:
        record = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "device": self.device,
            "mode": mode,
            "inputs": inputs,
            "result": result,
            "preview": preview,
            "title": title,
            "pinned": False,
            "deleted": False,
        }
        self._append(record)
        return record

    def _load_map_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        records: dict[str, dict[str, Any]] = {}
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    rec_id = rec["id"]
                    records[rec_id] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
        return records

    def _load_map(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return self._load_map_unlocked()

    def list_items(
        self,
        mode_filter: str = "",
        query: str = "",
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        records = [r for r in self._load_map().values() if not r.get("deleted", False)]
        if mode_filter:
            records = [r for r in records if r.get("mode") == mode_filter]
        if query.strip():
            q = query.strip().lower()
            records = [
                r
                for r in records
                if q in r.get("preview", "").lower()
                or q in r.get("title", "").lower()
                or q in json.dumps(r.get("inputs", {}), ensure_ascii=False).lower()
                or q in json.dumps(r.get("result", {}), ensure_ascii=False).lower()
            ]
        records.sort(
            key=lambda r: (1 if r.get("pinned") else 0, r.get("timestamp", "")),
            reverse=True,
        )
        return records[:limit]

    def get_latest(self) -> dict[str, Any] | None:
        records = [r for r in self._load_map().values() if not r.get("deleted", False)]
        if not records:
            return None
        return max(records, key=lambda r: r.get("timestamp", ""))

    def toggle_pin(self, record_id: str) -> None:
        with self._lock:
            records = self._load_map_unlocked()
            if record_id not in records:
                return
            updated = dict(records[record_id])
            updated["pinned"] = not updated.get("pinned", False)
            updated["updated_at"] = datetime.now(timezone.utc).isoformat()
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(updated, ensure_ascii=False) + "\n")

    def soft_delete(self, record_id: str) -> None:
        with self._lock:
            records = self._load_map_unlocked()
            if record_id not in records:
                return
            updated = dict(records[record_id])
            updated["deleted"] = True
            updated["updated_at"] = datetime.now(timezone.utc).isoformat()
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(updated, ensure_ascii=False) + "\n")

    def clear_unpinned(self) -> None:
        with self._lock:
            records = self._load_map_unlocked()
            now = datetime.now(timezone.utc).isoformat()
            to_write: list[dict[str, Any]] = []
            for rec in records.values():
                if not rec.get("deleted") and not rec.get("pinned"):
                    updated = dict(rec)
                    updated["deleted"] = True
                    updated["updated_at"] = now
                    to_write.append(updated)
            if to_write:
                with self.path.open("a", encoding="utf-8") as f:
                    for rec in to_write:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")