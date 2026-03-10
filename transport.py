from typing import Any, Dict
import json
import sys


class Publisher:
    """占位：用于未来对接外部 API/前端的传输接口。当前实现为空操作。"""
    def __init__(self, endpoint: str | None = None, enabled: bool = False, to_stdout: bool = True):
        self.endpoint = endpoint
        self.enabled = enabled
        self.to_stdout = to_stdout

    def publish_event(self, topic: str, payload: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        # 未来可实现：requests.post(self.endpoint, json={"topic": topic, "payload": payload})
        # 当前留空，保证架构一致
        if self.to_stdout:
            try:
                sys.stdout.write(f"[PUBLISH] {topic}: " + json.dumps(payload, ensure_ascii=False) + "\n")
                sys.stdout.flush()
            except Exception:
                pass
        return
