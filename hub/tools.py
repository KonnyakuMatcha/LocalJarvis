"""Security-tiered Agent tool registry (L1 read-only / L2 normal control / L3 confirmed privileged)."""

from __future__ import annotations

import asyncio
import datetime
import logging
import shlex
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
import psutil

from hub.config import DevicesConfig

logger = logging.getLogger("localjarvis.tools")

try:
    import asyncssh
except ImportError:
    asyncssh = None  # type: ignore[assignment]


@dataclass
class PendingConfirmation:
    action_id: str
    tool_name: str
    args: dict[str, Any]
    summary: str
    created_at: float
    expires_at: float


class ToolRegistry:
    """Manages safe device-control tools exposed to the LLM via Gemini Function Calling."""

    def __init__(
        self,
        devices_cfg: DevicesConfig,
        client_executor: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        list_connected_clients: Callable[[], list[str]] | None = None,
    ) -> None:
        self.devices_cfg = devices_cfg
        self._client_executor = client_executor
        self._list_connected_clients = list_connected_clients
        self._pending: PendingConfirmation | None = None

    def get_pending_confirmation(self) -> PendingConfirmation | None:
        if self._pending and time.time() > self._pending.expires_at:
            self._pending = None
        return self._pending

    def clear_pending_confirmation(self) -> None:
        self._pending = None

    def gemini_tool_declarations(self) -> list[dict[str, Any]]:
        """Return Gemini API `tools` payload (functionDeclarations)."""
        return [
            {
                "functionDeclarations": [
                    {
                        "name": "get_current_time",
                        "description": "[L1] 获取当前日期、星期和时间。",
                        "parameters": {"type": "OBJECT", "properties": {}},
                    },
                    {
                        "name": "get_hub_status",
                        "description": "[L1] 查看智能管家统一后端主机的 CPU、内存占用和在线端侧列表。",
                        "parameters": {"type": "OBJECT", "properties": {}},
                    },
                    {
                        "name": "list_devices",
                        "description": "[L1] 列出当前已配置的远程 SSH 服务器、智能家居 Webhook 和在线电脑端侧。",
                        "parameters": {"type": "OBJECT", "properties": {}},
                    },
                    {
                        "name": "ssh_readonly",
                        "description": "[L1 只读] 通过内网 SSH 在指定远程服务器上执行白名单只读检查命令（如 nvidia-smi、uptime、df -h、free -h、docker ps）。",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "host_alias": {
                                    "type": "STRING",
                                    "description": "在 devices.yaml 中配置的服务器别名",
                                },
                                "command": {
                                    "type": "STRING",
                                    "description": "只读查询命令，例如 nvidia-smi 或 docker ps",
                                },
                            },
                            "required": ["host_alias", "command"],
                        },
                    },
                    {
                        "name": "ssh_privileged",
                        "description": "[L3 高危，需用户二次口头确认] 请求在远程服务器上执行高危维护命令（如重启容器或服务）。首次调用不会直接执行，会返回待确认摘要让你向用户口头复述确认。",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "host_alias": {"type": "STRING", "description": "服务器别名"},
                                "command": {"type": "STRING", "description": "白名单维护命令，如 docker restart xxx"},
                            },
                            "required": ["host_alias", "command"],
                        },
                    },
                    {
                        "name": "confirm_pending_action",
                        "description": "[L3 确认] 当用户明确口头确认执行刚才待确认的高危操作时调用此工具真正执行。",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "approved": {
                                    "type": "BOOLEAN",
                                    "description": "true 表示用户明确同意执行，false 表示取消",
                                }
                            },
                            "required": ["approved"],
                        },
                    },
                    {
                        "name": "client_open_app",
                        "description": "[L2] 在指定在线电脑端侧上打开白名单应用程序。",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "client_id": {"type": "STRING", "description": "目标电脑端侧 ID，可留空使用当前对话端"},
                                "app_name": {"type": "STRING", "description": "白名单应用名称"},
                            },
                            "required": ["app_name"],
                        },
                    },
                    {
                        "name": "trigger_webhook",
                        "description": "[L2] 触发已配置的智能家居或音箱 HTTP Webhook。",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "webhook_alias": {"type": "STRING", "description": "devices.yaml 中的 webhook 别名"},
                                "message": {"type": "STRING", "description": "附带的文本参数（如音箱播报内容）"},
                            },
                            "required": ["webhook_alias"],
                        },
                    },
                ]
            }
        ]

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        active_client_id: str = "",
        strict_voiceprint_passed: bool = True,
    ) -> dict[str, Any]:
        logger.info("Executing tool %s args=%s client=%s", name, args, active_client_id)
        try:
            if name == "get_current_time":
                now = datetime.datetime.now()
                weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
                return {
                    "ok": True,
                    "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
                    "weekday": weekdays[now.weekday()],
                }
            if name == "get_hub_status":
                vm = psutil.virtual_memory()
                clients = self._list_connected_clients() if self._list_connected_clients else []
                return {
                    "ok": True,
                    "cpu_percent": psutil.cpu_percent(interval=0.1),
                    "memory_percent": vm.percent,
                    "memory_used_gb": round(vm.used / (1024**3), 2),
                    "memory_total_gb": round(vm.total / (1024**3), 2),
                    "connected_clients": clients,
                }
            if name == "list_devices":
                clients = self._list_connected_clients() if self._list_connected_clients else []
                return {
                    "ok": True,
                    "connected_clients": clients,
                    "ssh_hosts": {k: v.description or v.host for k, v in self.devices_cfg.ssh_hosts.items()},
                    "webhooks": list(self.devices_cfg.webhooks.keys()),
                    "allowed_local_apps": self.devices_cfg.allowed_local_apps,
                }
            if name == "ssh_readonly":
                return await self._ssh_run(
                    host_alias=str(args.get("host_alias", "")),
                    command=str(args.get("command", "")),
                    privileged=False,
                )
            if name == "ssh_privileged":
                return self._stage_privileged_ssh(
                    host_alias=str(args.get("host_alias", "")),
                    command=str(args.get("command", "")),
                )
            if name == "confirm_pending_action":
                return await self._handle_confirmation(
                    approved=bool(args.get("approved", False)),
                    strict_voiceprint_passed=strict_voiceprint_passed,
                )
            if name == "client_open_app":
                return await self._exec_client_open_app(
                    client_id=str(args.get("client_id") or active_client_id),
                    app_name=str(args.get("app_name", "")),
                )
            if name == "trigger_webhook":
                return await self._trigger_webhook(
                    alias=str(args.get("webhook_alias", "")),
                    message=str(args.get("message", "")),
                )
            return {"ok": False, "error": f"Unknown tool: {name}"}
        except Exception as exc:
            logger.exception("Tool %s raised exception", name)
            return {"ok": False, "error": str(exc)}

    def _validate_command_prefix(self, command: str, allowed_prefixes: list[str]) -> tuple[bool, str]:
        cmd = command.strip()
        if not cmd:
            return False, "命令为空"
        # Block shell metacharacters to prevent command chaining/injection
        forbidden = [";", "&&", "||", "|", "`", "$(", ">", "<", "\n"]
        for bad in forbidden:
            if bad in cmd:
                return False, f"禁止包含 shell 危险符号: {bad}"
        for prefix in allowed_prefixes:
            if cmd == prefix or cmd.startswith(prefix + " "):
                return True, ""
        return False, f"命令不在白名单内，允许前缀: {allowed_prefixes}"

    def _stage_privileged_ssh(self, host_alias: str, command: str) -> dict[str, Any]:
        host_cfg = self.devices_cfg.ssh_hosts.get(host_alias)
        if not host_cfg:
            return {"ok": False, "error": f"未找到服务器别名 '{host_alias}'"}
        ok, err = self._validate_command_prefix(command, host_cfg.allowed_privileged_prefixes)
        if not ok:
            return {"ok": False, "error": f"L3 安全拦截: {err}"}
        now = time.time()
        summary = f"在服务器 {host_alias} ({host_cfg.host}) 上执行 `{command}`"
        self._pending = PendingConfirmation(
            action_id=f"act_{int(now)}",
            tool_name="ssh_privileged",
            args={"host_alias": host_alias, "command": command},
            summary=summary,
            created_at=now,
            expires_at=now + 35.0,
        )
        return {
            "ok": True,
            "status": "PENDING_CONFIRMATION",
            "summary": summary,
            "instruction": "尚未执行！请立刻向用户口头复述该操作内容，并要求用户明确说“确认执行”后才可调用 confirm_pending_action。",
        }

    async def _handle_confirmation(self, approved: bool, strict_voiceprint_passed: bool) -> dict[str, Any]:
        pending = self.get_pending_confirmation()
        if not pending:
            return {"ok": False, "error": "当前没有待确认的高危操作（或已超时取消）。"}
        if not approved:
            summary = pending.summary
            self._pending = None
            return {"ok": True, "status": "CANCELLED", "summary": summary}
        if not strict_voiceprint_passed:
            return {
                "ok": False,
                "error": "高危操作要求严格本人声纹验证通过！请让用户完整说出“确认执行”并重试。",
            }
        self._pending = None
        if pending.tool_name == "ssh_privileged":
            return await self._ssh_run(
                host_alias=pending.args["host_alias"],
                command=pending.args["command"],
                privileged=True,
            )
        return {"ok": False, "error": f"不支持的待确认操作: {pending.tool_name}"}

    async def _ssh_run(self, host_alias: str, command: str, privileged: bool) -> dict[str, Any]:
        host_cfg = self.devices_cfg.ssh_hosts.get(host_alias)
        if not host_cfg:
            return {
                "ok": False,
                "error": f"未配置服务器 '{host_alias}'。已配置: {list(self.devices_cfg.ssh_hosts.keys())}",
            }
        prefixes = host_cfg.allowed_privileged_prefixes if privileged else host_cfg.allowed_readonly_prefixes
        ok, err = self._validate_command_prefix(command, prefixes)
        if not ok:
            return {"ok": False, "error": err}
        if asyncssh is None:
            return {"ok": False, "error": "后端未安装 asyncssh，请运行 uv pip install asyncssh"}

        connect_kwargs: dict[str, Any] = {
            "host": host_cfg.host,
            "port": host_cfg.port,
            "username": host_cfg.username,
            "known_hosts": None,
            "connect_timeout": 8,
        }
        if host_cfg.key_path:
            connect_kwargs["client_keys"] = [host_cfg.key_path]

        async with asyncssh.connect(**connect_kwargs) as conn:
            res = await asyncio.wait_for(conn.run(command, check=False), timeout=15)
        stdout = (res.stdout or "").strip()
        stderr = (res.stderr or "").strip()
        return {
            "ok": res.exit_status == 0,
            "exit_status": res.exit_status,
            "stdout": stdout[:1500],
            "stderr": stderr[:500],
        }

    async def _exec_client_open_app(self, client_id: str, app_name: str) -> dict[str, Any]:
        if app_name not in self.devices_cfg.allowed_local_apps:
            return {
                "ok": False,
                "error": f"应用 '{app_name}' 不在白名单中，允许列表: {self.devices_cfg.allowed_local_apps}",
            }
        if self._client_executor is None:
            return {"ok": False, "error": "端侧远程执行通道未启用"}
        if not client_id:
            return {"ok": False, "error": "未指定目标在线电脑端侧"}
        return await self._client_executor(client_id, "open_app", {"app_name": shlex.quote(app_name).strip("'")})

    async def _trigger_webhook(self, alias: str, message: str) -> dict[str, Any]:
        url = self.devices_cfg.webhooks.get(alias)
        if not url:
            return {"ok": False, "error": f"未配置 Webhook '{alias}'"}
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(url, json={"message": message})
            return {"ok": resp.is_success, "status_code": resp.status_code, "body": resp.text[:300]}
