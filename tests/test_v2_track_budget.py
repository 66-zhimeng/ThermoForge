"""Independent token ceilings must not interrupt other candidates or active tools."""
import asyncio
from types import SimpleNamespace

from thermoforge_v2.engine import ResearchEngine


def test_track_ceiling_interrupts_only_spent_track_after_tool_settlement():
    async def scenario():
        run = {"status": "running", "tokens_used": 1100000,
               "config": {"token_budget": 3000000, "token_budget_per_track": 1000000}}
        tracks = {"candidate-1": {"usage": {"total": {"totalTokens": 1000000}}},
                  "candidate-2": {"usage": {"total": {"totalTokens": 100000}}}}
        engine = object.__new__(ResearchEngine)
        engine._closing = False
        engine.store = SimpleNamespace(get_run=lambda rid: run, get_track=lambda rid, tid: tracks[tid])
        calls = []
        class Backend:
            def __init__(self, tid): self.tid = tid
            async def interrupt(self): calls.append(self.tid)
        engine.sessions = {("r", tid): Backend(tid) for tid in tracks}
        engine.active_tools = {("r", "candidate-1"): True}
        task = asyncio.create_task(engine._watch_controls("r"))
        await asyncio.sleep(.6)
        assert calls == []
        engine.active_tools.clear()
        await asyncio.sleep(.6)
        engine._closing = True
        await task
        assert calls and set(calls) == {"candidate-1"}
        assert not engine._track_budget_left(run, tracks["candidate-1"])
        assert engine._track_budget_left(run, tracks["candidate-2"])
        run["config"]["token_budget_per_track"] = 2000000
        assert engine._track_budget_left(run, tracks["candidate-1"])
    asyncio.run(scenario())
