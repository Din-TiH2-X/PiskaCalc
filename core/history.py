import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class HistoryStore:
    """Локальный журнал расчётов в JSONL с мягким удалением и заделом на синхронизацию."""

    def __init__(self, file_path: str | Path, device: str = "windows"):
        self.path = Path(file_path)
        self.device = device
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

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

    def _load_map(self) -> dict[str, dict[str, Any]]:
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
        items = self.list_items(limit=1)
        return items[0] if items else None

    def toggle_pin(self, record_id: str) -> None:
        records = self._load_map()
        if record_id in records:
            updated = dict(records[record_id])
            updated["pinned"] = not updated.get("pinned", False)
            updated["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._append(updated)

    def soft_delete(self, record_id: str) -> None:
        records = self._load_map()
        if record_id in records:
            updated = dict(records[record_id])
            updated["deleted"] = True
            updated["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._append(updated)

    def clear_unpinned(self) -> None:
        records = self._load_map()
        now = datetime.now(timezone.utc).isoformat()
        for rec in records.values():
            if not rec.get("deleted") and not rec.get("pinned"):
                updated = dict(rec)
                updated["deleted"] = True
                updated["updated_at"] = now
                self._append(updated)