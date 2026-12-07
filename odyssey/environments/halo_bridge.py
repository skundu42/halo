"""Bridge importing Halo's environment classes inside Halo images, with a minimal local fallback for host CPU tests."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

HALO_AVAILABLE = False

try:
    from halo.environments.environment_base import EnvironmentBase
    from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
    from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
    from halo.environments.registry import register_environment
    from halo.environments.sandbox.factory import build_sandbox
    from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

    HALO_AVAILABLE = True
except Exception:
    COMPLETED_KEY = "completed"
    CONTEXT_KEY = "context"

    @dataclass(frozen=True)
    class EpisodeGrade:
        objective: float
        shaping: dict[str, float] = field(default_factory=dict)

    @dataclass
    class Message:
        role: str
        content: str
        name: str | None = None
        tool_calls: list[dict[str, Any]] | None = None
        tool_call_id: str | None = None

        def to_dict(self, include_thinking: bool = False) -> dict[str, Any]:
            d: dict[str, Any] = {"role": self.role, "content": self.content}
            if self.name:
                d["name"] = self.name
            if self.tool_calls:
                d["tool_calls"] = self.tool_calls
            if self.tool_call_id:
                d["tool_call_id"] = self.tool_call_id
            return d

    @dataclass
    class Trajectory:
        messages: list[Message] = field(default_factory=list)
        info: dict[str, Any] = field(default_factory=dict)
        done: bool = False
        truncated: bool = False
        total_reward: float = 0.0

        def add_message(self, msg: Message) -> None:
            self.messages.append(msg)

    @dataclass
    class StepOutcome:
        trajectory: Trajectory
        reward: float
        done: bool
        truncated: bool
        info: dict[str, Any] = field(default_factory=dict)

    @dataclass
    class ToolParameter:
        name: str
        type: str | None
        description: str
        enum: list[str] | None = None
        required: bool = True

    @dataclass
    class NativeTool:
        name: str
        description: str
        parameters: list[ToolParameter] = field(default_factory=list)
        handler: Any = None

        def to_openai_schema(self) -> dict[str, Any]:
            props = {p.name: {"type": p.type or "string", "description": p.description} for p in self.parameters}
            req = [p.name for p in self.parameters if p.required]
            return {
                "type": "function",
                "function": {
                    "name": self.name,
                    "description": self.description,
                    "parameters": {"type": "object", "properties": props, "required": req},
                },
            }

    class NativeToolRegistry:
        def __init__(self):
            self._tools: dict[str, NativeTool] = {}

        def register(self, tool: NativeTool) -> NativeToolRegistry:
            self._tools[tool.name] = tool
            return self

        def get(self, name: str) -> NativeTool | None:
            return self._tools.get(name)

        def to_openai_tools(self) -> list[dict[str, Any]]:
            return [t.to_openai_schema() for t in self._tools.values()]

    class EnvironmentBase:
        DEFAULT_MAX_TURNS = 10
        requires_answer = False
        SHAPING_COMPONENTS: tuple[str, ...] = ()
        system_prompt: str | None = None

        def __init__(self, max_turns: int | None = None, reward_terms: Any = None, **kwargs):
            self.max_turns = self.DEFAULT_MAX_TURNS if max_turns is None else max_turns
            self.reward_terms = reward_terms
            self._trajectories: dict[int, Trajectory] = {}
            self._next_id = 0

        @staticmethod
        def _init_trajectory(
            prompt: str | list[dict[str, str]],
            context: dict[str, Any] | None = None,
            system_prompt: str | None = None,
            extra_info: dict[str, Any] | None = None,
        ) -> Trajectory:
            traj = Trajectory()
            if system_prompt:
                traj.add_message(Message(role="system", content=system_prompt))
            if isinstance(prompt, str):
                traj.add_message(Message(role="user", content=prompt))
            elif isinstance(prompt, list):
                for m in prompt:
                    traj.add_message(Message(role=m["role"], content=m.get("content", "")))
            traj.info.update({CONTEXT_KEY: context or {}, COMPLETED_KEY: False})
            if extra_info:
                traj.info.update(extra_info)
            return traj

        def reset(self, prompts: list[str | list[dict[str, str]]], contexts: list[dict[str, Any]] | None = None):
            ids, steps = [], []
            ctxs = contexts or [{} for _ in prompts]
            for p, c in zip(prompts, ctxs, strict=True):
                eid = self._next_id
                self._next_id += 1
                traj = self._reset_single(p, c)
                traj.info["episode_id"] = eid
                self._trajectories[eid] = traj
                ids.append(eid)
                steps.append(traj)
            return ids, steps

        def step(self, episode_ids: list[int], actions: list[str], contexts: list[dict[str, Any]] | None = None):
            outcomes = []
            ctxs = contexts or [{} for _ in episode_ids]
            for eid, act, ctx in zip(episode_ids, actions, ctxs, strict=True):
                traj = self._trajectories[eid]
                tcalls = (ctx or {}).get("tool_calls")
                traj.add_message(Message(role="assistant", content=act, tool_calls=tcalls))
                out = self._step_single(traj, act, ctx)
                traj.done = out.done
                traj.truncated = out.truncated
                traj.total_reward += out.reward
                if out.done:
                    grade = self._grade_episode(traj, ctx)
                    traj.info["grade"] = grade
                    traj.total_reward += grade.objective + sum(grade.shaping.values())
                outcomes.append(out)
            return outcomes

        def cleanup(self, episode_ids: list[int]) -> None:
            for eid in episode_ids:
                self._release_episode(eid)
                self._trajectories.pop(eid, None)

        def _release_episode(self, episode_id: int) -> None:
            pass

        def verify_backend(self) -> None:
            pass

        def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
            return {}

    class NativeToolUseEnvironment(EnvironmentBase):
        SHAPING_COMPONENTS: tuple[str, ...] = ("tool_shaping",)

        def __init__(self, tool_registry: NativeToolRegistry, system_prompt: str | None = None, **kwargs):
            super().__init__(**kwargs)
            self.registry = tool_registry
            self.system_prompt = system_prompt

        def get_tools_schema(self) -> list[dict[str, Any]]:
            return self.registry.to_openai_tools()

        def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
            return self._init_trajectory(prompt, context, system_prompt=self.system_prompt)

        @contextmanager
        def _episode_binding(self, trajectory: Trajectory):
            yield

        def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
            ctx = context or {}
            tcalls = ctx.get("tool_calls") or []
            if not tcalls:
                trajectory.info[COMPLETED_KEY] = True
                trajectory.info["final_response"] = action
                return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False)
            for idx, tc in enumerate(tcalls):
                fn = tc.get("function", tc)
                name = str(fn.get("name", ""))
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
                tool = self.registry.get(name)
                out = str(tool.handler(**args)) if tool and tool.handler else f"Error: unknown tool {name!r}"
                trajectory.add_message(
                    Message(role="tool", name=name, tool_call_id=tc.get("id", f"c_{idx}"), content=out)
                )
            return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False)

    def register_environment(name: str, factory: Any, override: bool = False) -> None:
        pass

    def build_sandbox(backend: str | None = None, url: str | None = None, **kwargs) -> Any:
        return None
