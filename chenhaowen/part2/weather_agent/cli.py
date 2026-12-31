"""命令行入口：绕开模型，对 Tool Runtime 做确定性验收。

用法：
  python -m weather_agent.cli tools
  python -m weather_agent.cli call 上海 --days 4
  python -m weather_agent.cli guard            # 演示非法调用在 handler 之前被拒绝
  python -m weather_agent.cli chat "杭州明天要带伞吗"
  python -m weather_agent.cli serve --port 8022
"""

# CLI 的存在意义：把「模型的随机性」从验收里摘出去。
# 这里绝大多数子命令都不调用 LLM，只手工构造 ToolCall 交给同一个 Runtime，
# 于是参数校验、权限、超时、审计这些行为都能被确定性地断言、被脚本复现。

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid

from .agent_loop import AgentLoop, LLMNotConfigured, LLMSettings
from .contracts import ToolCall, build_context
from .runtime import AuditLog, ToolRegistry, ToolRuntime, TraceStore
from .weather_tool import WEATHER_TOOL


# 装配一份与 server 等价的最小依赖图，但每次调用都新建：
# CLI 是短命进程，不需要共享状态；更重要的是 guard 里要能拿到干净的计数器做前后对比。
def build_stack() -> tuple[ToolRegistry, ToolRuntime, TraceStore, AgentLoop]:
    registry = ToolRegistry()
    registry.register(WEATHER_TOOL)
    traces = TraceStore()
    audit = AuditLog()
    runtime = ToolRuntime(registry, audit=audit, traces=traces)
    return registry, runtime, traces, AgentLoop(runtime, registry, LLMSettings.from_env())


# CLI 的可信身份：user_id 固定成 cli-user，角色由 --role 指定。
# 关键是角色来自命令行参数（相当于服务端决定），绝不会从模型给的 JSON 里读，
# 否则模型自己写一句 "role": "admin" 就能提权。
def _ctx(role: str, trace_id: str):
    return build_context("cli-user", role, trace_id, source="cli")


# tools 子命令：把同一个工具的两副面孔并排摆出来看——
# 人能读到权限/风险/超时/幂等，模型只拿到 name + description + parameters 这三样。
def cmd_tools(_: argparse.Namespace) -> int:
    registry, _, _, _ = build_stack()
    tool = WEATHER_TOOL.definition
    print("=" * 72)
    print(f"工具：{tool.name}")
    print(f"描述：{tool.description}")
    print(f"权限：{tool.permission}    风险：{tool.risk.value}    超时：{tool.timeout_s}s    "
          f"幂等：{tool.idempotent}    最大尝试：{tool.max_attempts}")
    print("-" * 72)
    print("Input Schema：")
    print(json.dumps(tool.input_model.model_json_schema(), ensure_ascii=False, indent=2))
    print("-" * 72)
    print("模型实际收到的 JSON（不含 handler / 权限 / 内部依赖）：")
    print(json.dumps(tool.to_model_tool(), ensure_ascii=False, indent=2))
    print("=" * 72)
    # 最后这行断言是自检：注册表里必须只有这一个工具，
    # 否则模型可能看到某个不该出现在这个 Demo 里的工具。
    assert registry.names() == [tool.name]
    return 0


# call 子命令：绕开模型直接跑一次工具调用，用来确认「同样的输入永远得到同样的校验结果」。
def cmd_call(args: argparse.Namespace) -> int:
    _, runtime, traces, _ = build_stack()
    trace_id = f"tr_cli_{uuid.uuid4().hex[:8]}"
    call = ToolCall(
        id=f"call_{uuid.uuid4().hex[:8]}",
        name="get_weather",
        arguments=json.dumps(
            {"city": args.city, "days": args.days, "unit": args.unit}, ensure_ascii=False
        ),
    )
    # asyncio.run 在这里的含义是「进一次事件循环、跑完就退出」：
    # CLI 是同步程序，而 runtime.execute 是协程，必须由事件循环来驱动。
    result = asyncio.run(runtime.execute(call, _ctx(args.role, trace_id)))
    payload = json.loads(result.content)

    # --json 输出机器可读版本，方便接脚本或 CI 做断言。
    if args.json:
        print(json.dumps(
            {"tool_call_id": result.tool_call_id, "ok": result.ok, "content": payload,
             "trace": traces.get(trace_id)},
            ensure_ascii=False, indent=2,
        ))
        return 0 if result.ok else 1

    print(f"trace_id     : {trace_id}")
    print(f"tool_call_id : {result.tool_call_id}")
    if not result.ok:
        print(f"结果         : 被拒绝 / 失败  {payload['error']['code']}")
        print(f"原因         : {payload['error']['message']}")
        print(f"hint         : {payload['error'].get('hint')}")
        _print_trace(traces, trace_id)
        return 1

    current = payload["current"]
    print(f"结果         : 成功（{result.duration_ms} ms，数据源 {payload['source']}）")
    print("-" * 72)
    print(f"{payload['city']} {payload['region']} {payload['country']}  时区 {payload['timezone']}")
    print(f"当前：{current['condition']}  {current['temperature']}°  "
          f"体感 {current['feels_like']}°  湿度 {current['humidity']}%  "
          f"风速 {current['wind_speed']} km/h  降水概率 {current['precipitation_probability']}%")
    print(f"观测时间：{current['observed_at']}")
    print("-" * 72)
    print("未来 24 小时：")
    for point in payload["hourly"][:8]:
        print(f"  {point['time'][-11:]}  {point['temperature']:>6}°  "
              f"{point['condition']:<6} 降水 {point['precipitation_probability']}%")
    print("-" * 72)
    print("逐日预报：")
    for day in payload["daily"]:
        print(f"  {day['date']}  {day['temp_min']:>5}° ~ {day['temp_max']:<5}°  "
              f"{day['condition']:<6} 降水 {day['precipitation_probability']}%")
    _print_trace(traces, trace_id)
    return 0


# guard 子命令是「安全验收」：四种典型的非法调用，都必须被 Runtime 挡在 handler 之外。
def cmd_guard(_: argparse.Namespace) -> int:
    """四个非法调用场景：Runtime 必须在 handler 之前拒绝。"""
    _, runtime, traces, _ = build_stack()
    scenarios = [
        (
            "模型偷偷塞入身份字段",
            "viewer",
            {"city": "上海", "days": 3, "user_id": "admin"},
        ),
        (
            "参数类型错误（字符串冒充数字）",
            "viewer",
            {"city": "上海", "days": "3"},
        ),
        (
            "缺少权限的访客",
            "guest",
            {"city": "上海", "days": 3},
        ),
        (
            "参数范围越界",
            "viewer",
            {"city": "上海", "days": 30},
        ),
    ]
    # 先记下基线，后面要证明的是「这几次非法调用一次都没进过 handler」。
    # 只打印一句「已拦截」不算证据——计数器没涨，才说明业务代码真的没执行、没有副作用。
    baseline = runtime.handler_calls.get("get_weather", 0)
    print("=" * 72)
    print("确定性验收：非法调用不允许进入 handler")
    print("=" * 72)
    failures = 0
    for index, (label, role, payload) in enumerate(scenarios, start=1):
        trace_id = f"tr_guard_{index}_{uuid.uuid4().hex[:6]}"
        call = ToolCall(
            id=f"call_guard_{index}",
            name="get_weather",
            arguments=json.dumps(payload, ensure_ascii=False),
        )
        before = runtime.handler_calls.get("get_weather", 0)
        result = asyncio.run(runtime.execute(call, _ctx(role, trace_id)))
        after = runtime.handler_calls.get("get_weather", 0)
        body = json.loads(result.content)
        # 两个条件必须同时成立：调用失败，且 handler 计数没变。
        # 只看「失败」是不够的——如果先执行再报错，副作用已经发生了。
        blocked = (not result.ok) and after == before
        failures += 0 if blocked else 1
        print(f"[{index}] {label}")
        print(f"    role={role}  args={json.dumps(payload, ensure_ascii=False)}")
        print(f"    -> {'已拦截' if blocked else '未拦截'} "
              f"code={body.get('error', {}).get('code')}  handler 调用次数 +{after - before}")
        print(f"    tool_call_id 保持为 {result.tool_call_id}")
    final = runtime.handler_calls.get("get_weather", 0)
    print("-" * 72)
    print(f"handler 总调用次数：{final - baseline}（期望 0）  拒绝总数：{runtime.rejected}")
    print("=" * 72)
    # 退出码就是结论：0 表示全部拦截且 handler 一次没被调用；非 0 说明有场景漏了，
    # 可以直接拿去做 CI 门禁。
    return 0 if failures == 0 and final == baseline else 1


# chat 子命令：唯一会真调用模型的分支，用流式事件把「模型说了什么、调了什么工具」都打出来。
def cmd_chat(args: argparse.Namespace) -> int:
    _, runtime, traces, loop = build_stack()
    trace_id = f"tr_chat_{uuid.uuid4().hex[:8]}"
    # 没配凭据就别浪费一次请求：把两种配置方式直接打出来，返回码 2 表示「环境没准备好」。
    if not loop.settings.configured:
        print("未配置模型凭据（LLM_API_KEY）。可以用 `call` 子命令做确定性验收。")
        print("网关模式：先启动 part1 gateway 并设置 LLM_MODEL=qwen3-local")
        print("直连模式：export LLM_BACKEND=direct LLM_API_KEY=sk-xxx")
        return 2

    # 按事件类型分流打印：文本增量直接续写，工具调用单独起一行，错误和最终统计各占一段。
    async def consume() -> None:
        async for event in loop.stream(args.message, _ctx(args.role, trace_id)):
            kind = event["type"]
            if kind == "delta":
                print(event["text"], end="", flush=True)
            elif kind == "tool_call":
                print(
                    f"\n  [tool_call] {event['tool_call_id']} {event['name']} "
                    f"ok={event['ok']} {event['duration_ms']}ms",
                    flush=True,
                )
            elif kind == "error":
                print(f"\n模型错误 {event['code']}：{event['message']}")
            elif kind == "final":
                print()
                print(
                    f"（{event['turns']} 轮 · {event['usage'].get('total_tokens', 0)} tokens · "
                    f"trace {event['trace_id']}）"
                )

    try:
        asyncio.run(consume())
    except LLMNotConfigured as exc:
        print(f"模型未配置：{exc}")
        return 2
    _print_trace(traces, trace_id)
    return 0


# serve 子命令：交给 uvicorn 托管真正的 Web 服务，页面会用到的接口全在 server.py 里。
def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    # 用 setdefault 而不是直接赋值：外部已经 export 好的环境变量优先级更高，
    # 不会被命令行的默认值悄悄覆盖。
    os.environ.setdefault("WEATHER_SOURCE", args.source)
    print(f"可视化页面：http://127.0.0.1:{args.port}/")
    # 传字符串路径而不是导入好的对象：--reload 需要 uvicorn 自己重新导入模块才能生效。
    uvicorn.run("weather_agent.server:app", host=args.host, port=args.port, reload=args.reload)
    return 0


# 把 trace 时间线打印成人能读的表格，验收失败时靠它复盘「每一步到底发生了什么」。
def _print_trace(traces: TraceStore, trace_id: str) -> None:
    trace = traces.get(trace_id)
    if not trace:
        return
    print("-" * 72)
    print("Trace：")
    for event in trace["events"]:
        duration = f"{event['duration_ms']}ms" if event["duration_ms"] is not None else ""
        print(f"  {event['seq']:>2}. [{event['status']:<5}] {event['stage']:<16} "
              f"{event['detail']} {duration}")


# 子命令分发表：这里只声明「有哪些子命令、各自参数是什么」，
# 具体逻辑都留在上面的 cmd_* 里，加新命令不用动分发逻辑。
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="weather_agent", description="天气工具与 Tool Runtime 验收 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("tools", help="打印工具契约与模型可见 JSON").set_defaults(func=cmd_tools)

    call_parser = sub.add_parser("call", help="绕开模型直接执行一次工具调用")
    call_parser.add_argument("city")
    call_parser.add_argument("--days", type=int, default=3)
    call_parser.add_argument("--unit", choices=["celsius", "fahrenheit"], default="celsius")
    call_parser.add_argument("--role", default="viewer", choices=["viewer", "admin", "guest"])
    call_parser.add_argument("--json", action="store_true")
    call_parser.set_defaults(func=cmd_call)

    sub.add_parser("guard", help="演示非法调用在 handler 之前被拒绝").set_defaults(func=cmd_guard)

    chat_parser = sub.add_parser("chat", help="通过模型完成一次真实 Function Calling")
    chat_parser.add_argument("message")
    chat_parser.add_argument("--role", default="viewer", choices=["viewer", "admin", "guest"])
    chat_parser.set_defaults(func=cmd_chat)

    serve_parser = sub.add_parser("serve", help="启动可视化页面与 API")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8022)
    serve_parser.add_argument("--source", choices=["auto", "live", "fixture"], default="auto")
    serve_parser.add_argument("--reload", action="store_true")
    serve_parser.set_defaults(func=cmd_serve)

    # 统一收尾：每个 cmd_* 都返回整数退出码，交给 sys.exit 传给 shell，脚本和 CI 靠它判断成败。
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
