"""VTube Studio backend over the public WebSocket API, using pyvts.

Emotions  -> ExpressionActivationRequest (Live2D .exp3.json expressions, one active at a time)
Nonverbal -> HotkeyTriggerRequest (e.g. hotkeys that play a laugh/cough animation)
Optional  -> InjectParameterDataRequest into custom parameters (e.g. "AffectHappy" = confidence)

First run: VTube Studio shows a popup asking to allow the plugin. The token is cached in token_path.
Enable the API in VTube Studio: Settings -> "Start API (allow plugins)", default port 8001.
"""
from __future__ import annotations

import logging
import time

log = logging.getLogger(__name__)


class VTubeStudioAvatar:
    def __init__(self, cfg):
        import pyvts
        self.cfg = cfg
        self.vts = pyvts.vts(
            plugin_info={"plugin_name": cfg.plugin_name, "developer": cfg.developer,
                         "authentication_token_path": cfg.token_path},
            vts_api_info={"version": "1.0", "name": "VTubeStudioPublicAPI",
                          "host": cfg.host, "port": cfg.port},
        )
        self.emotion_to_expression = dict(cfg.emotion_to_expression or {})
        self.nonverbal_to_hotkey = dict(cfg.nonverbal_to_hotkey or {})
        self.emotion_parameters = dict(cfg.get("emotion_parameters") or {})  # emotion -> custom param name
        self.hotkey_ids: dict[str, str] = {}
        self.active_expression: str | None = None
        self.param_values: dict[str, float] = {}

    async def _req(self, message_type: str, data: dict | None = None) -> dict:
        resp = await self.vts.request(self.vts.vts_request.BaseRequest(message_type, data or {}))
        if resp.get("messageType") == "APIError":
            log.warning("VTS %s failed: %s", message_type, resp.get("data"))
        return resp

    async def connect(self) -> None:
        await self.vts.connect()
        authed = False
        try:
            await self.vts.read_token()
            authed = bool(await self.vts.request_authenticate())
        except Exception:  # noqa: BLE001  (no token file yet)
            authed = False
        if not authed:
            log.info("Requesting VTube Studio token: click 'Allow' in VTube Studio")
            await self.vts.request_authenticate_token()
            await self.vts.write_token()
            if not await self.vts.request_authenticate():
                raise RuntimeError("VTube Studio authentication failed")
        await self.refresh_model_info()
        for emotion, param in self.emotion_parameters.items():
            await self._req("ParameterCreationRequest", {
                "parameterName": param, "explanation": f"VTuberAffect {emotion} confidence",
                "min": 0, "max": 1, "defaultValue": 0})
            self.param_values[param] = 0.0
        log.info("connected to VTube Studio; hotkeys=%s", sorted(self.hotkey_ids))

    async def refresh_model_info(self) -> dict:
        resp = await self._req("HotkeysInCurrentModelRequest")
        for hk in resp.get("data", {}).get("availableHotkeys", []):
            self.hotkey_ids[hk["name"]] = hk["hotkeyID"]
        expr = await self._req("ExpressionStateRequest", {"details": False})
        files = [e["file"] for e in expr.get("data", {}).get("expressions", [])]
        missing = [f for f in self.emotion_to_expression.values() if f and f not in files]
        if missing:
            log.warning("expressions not found in current model: %s (available: %s)", missing, files)
        return {"hotkeys": self.hotkey_ids, "expressions": files}

    async def set_emotion(self, label: str, confidence: float) -> float:
        target = self.emotion_to_expression.get(label)
        if self.active_expression and self.active_expression != target:
            await self._req("ExpressionActivationRequest", {"expressionFile": self.active_expression, "active": False})
            self.active_expression = None
        if target and target != self.active_expression:
            await self._req("ExpressionActivationRequest", {"expressionFile": target, "active": True})
            self.active_expression = target
        if self.emotion_parameters:
            self.param_values = {p: (confidence if e == label else 0.0) for e, p in self.emotion_parameters.items()}
            await self._inject()
        return time.perf_counter()

    async def trigger_nonverbal(self, label: str, confidence: float) -> float:  # noqa: ARG002
        name = self.nonverbal_to_hotkey.get(label)
        if name:
            hotkey_id = self.hotkey_ids.get(name, name)  # allow raw IDs in config
            await self._req("HotkeyTriggerRequest", {"hotkeyID": hotkey_id})
        return time.perf_counter()

    async def _inject(self) -> None:
        if not self.param_values:
            return
        await self._req("InjectParameterDataRequest", {
            "faceFound": False, "mode": "set",
            "parameterValues": [{"id": p, "value": v} for p, v in self.param_values.items()]})

    async def keepalive(self) -> None:
        await self._inject()

    async def close(self) -> None:
        try:
            if self.active_expression:
                await self._req("ExpressionActivationRequest", {"expressionFile": self.active_expression, "active": False})
        finally:
            await self.vts.close()
