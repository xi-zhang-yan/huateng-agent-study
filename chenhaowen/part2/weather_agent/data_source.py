"""天气数据源：Open-Meteo 实时数据 + 可离线运行的确定性 fixture。

数据源不属于工具协议，它只是 handler 内部的依赖。Runtime 只关心 handler 返回的
WeatherQueryOutput 是否通过 Output Schema 校验。
"""

# ---------------------------------------------------------------------------
# 本文件在整条链路里的位置：
#   用户提问 -> 模型提议调用 -> Runtime 校验参数/权限 -> handler(get_weather)
#   -> WeatherService（本文件）-> Open-Meteo 实时数据或本地 fixture
#   -> Output Schema 校验 -> 结果回写给模型
# 它只管「把天气数据拿到手」，既不认识 HTTP 框架，也不认识模型。这样同一份数据层
# 能被 Web 服务、CLI 和测试共用，将来换数据源也不用动任何协议代码。
# ---------------------------------------------------------------------------

from __future__ import annotations

import hashlib
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import httpx

from .contracts import (
    CurrentWeather,
    DailyPoint,
    HourlyPoint,
    ToolErrorCode,
    ToolFailure,
    WeatherQueryInput,
    WeatherQueryOutput,
)

# 上游两个地址：先把城市名换成坐标（geocode），再用坐标查预报（forecast）。
# 提成模块常量，是为了测试替换或将来切到自建代理时只改这一处。
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

#: WMO weather code -> (中文描述, 图标 key)
WMO_CONDITIONS: dict[int, tuple[str, str]] = {
    0: ("晴", "clear"),
    1: ("晴间多云", "partly"),
    2: ("多云", "cloudy"),
    3: ("阴", "overcast"),
    45: ("雾", "fog"),
    48: ("雾凇", "fog"),
    51: ("小毛毛雨", "drizzle"),
    53: ("毛毛雨", "drizzle"),
    55: ("强毛毛雨", "drizzle"),
    56: ("冻毛毛雨", "drizzle"),
    57: ("强冻毛毛雨", "drizzle"),
    61: ("小雨", "rain"),
    63: ("中雨", "rain"),
    65: ("大雨", "rain"),
    66: ("冻雨", "rain"),
    67: ("强冻雨", "rain"),
    71: ("小雪", "snow"),
    73: ("中雪", "snow"),
    75: ("大雪", "snow"),
    77: ("雪粒", "snow"),
    80: ("阵雨", "rain"),
    81: ("强阵雨", "rain"),
    82: ("暴雨", "rain"),
    85: ("阵雪", "snow"),
    86: ("强阵雪", "snow"),
    95: ("雷阵雨", "thunder"),
    96: ("雷阵雨伴冰雹", "thunder"),
    99: ("强雷暴伴冰雹", "thunder"),
}


# 上游只给 WMO 数字代码，而页面要中文、模型要语义，所以统一在这里翻译。
# 查不到的代码退化成「未知天气」：不能让一个新出现的代码把整次工具调用打成 500。
def describe_weather(code: int) -> tuple[str, str]:
    return WMO_CONDITIONS.get(code, ("未知天气", "cloudy"))


# 地理编码结果的最小载体。frozen=True 表示创建后字段不可变，
# 避免下游顺手改掉经纬度、拿错城市的天气去回答用户。
@dataclass(frozen=True)
class GeoPlace:
    name: str
    region: str
    country: str
    latitude: float
    longitude: float
    timezone: str


# 数据层门面：对外只暴露 query()，由它决定这次走实时接口还是本地 fixture。
# 把「数据从哪来」收敛到一个类里，handler 就永远是干净的一行委托，也不用自己写网络重试。
class WeatherService:
    """天气查询服务。WEATHER_SOURCE=auto|live|fixture 控制数据来源。"""

    # 三个轻量依赖：来源模式、网络超时、以及一个进程内的地理编码缓存。
    # 缓存只活在内存里、重启即失效；作用是同一会话里反复查同一城市时不再打一次网络。
    def __init__(self, source_mode: str | None = None, timeout_s: float = 6.0) -> None:
        self.source_mode = (source_mode or os.getenv("WEATHER_SOURCE", "auto")).lower()
        self.timeout_s = timeout_s
        self._geo_cache: dict[str, GeoPlace] = {}

    # 统一入口，只回答一个问题：这次的数据该从哪来。
    # 设计要点是「失败分两种」：显式要求实时数据时必须让错误上抛；
    # 而 auto 模式要能降级到 demo 数据，保证离线环境也能跑完整条链路。
    async def query(self, params: WeatherQueryInput) -> WeatherQueryOutput:
        if self.source_mode == "fixture":
            return _fixture_output(params)
        try:
            return await self._live_output(params)
        except ToolFailure:
            # 显式 live 时必须把异常继续上抛：使用者要的是真实数据，偷偷换假数据比失败更糟。
            if self.source_mode == "live":
                raise
            # auto：网络不可用时降级为演示数据，并用 source 字段把事实告诉模型
            return _fixture_output(params)

    # 城市名 -> 经纬度。上游预报接口只认坐标，所以每个没缓存过的城市都要先解析一次。
    # 这一步是「用户说的话」变成「可查询参数」的边界，所以查不到城市要明确报错而不是猜。
    async def geocode(self, city: str) -> GeoPlace:
        # 归一化后再当缓存键：「 上海 」和「上海」不该各存一份，否则缓存几乎不命中。
        key = city.strip().lower()
        if key in self._geo_cache:
            return self._geo_cache[key]
        params = {
            "name": city,
            "count": 1,
            "language": "zh",
            "format": "json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(GEOCODE_URL, params=params)
                resp.raise_for_status()
                payload = resp.json()
        except httpx.TimeoutException as exc:
            raise ToolFailure.of(
                ToolErrorCode.TIMEOUT, "地理编码服务超时", "稍后重试，或改用 WEATHER_SOURCE=fixture"
            ) from exc
        except httpx.HTTPError as exc:
            raise ToolFailure.of(
                ToolErrorCode.UPSTREAM_ERROR, f"地理编码服务不可用：{exc}", "检查网络后重试"
            ) from exc

        results = payload.get("results") or []
        # 查不到城市属于「需要用户补信息」，不是「等会儿再试」，所以标记 retryable=False：
        # 否则 Runtime 会白重试一次，还会把同一个错误重复讲给模型和用户。
        if not results:
            raise ToolFailure.of(
                ToolErrorCode.NOT_FOUND,
                f"未找到城市：{city}",
                "请让用户提供更完整的城市名称，例如「上海」或「Tokyo」",
                retryable=False,
            )
        item = results[0]
        place = GeoPlace(
            name=str(item.get("name", city)),
            region=str(item.get("admin1") or ""),
            country=str(item.get("country") or ""),
            latitude=float(item["latitude"]),
            longitude=float(item["longitude"]),
            timezone=str(item.get("timezone") or "auto"),
        )
        self._geo_cache[key] = place
        return place

    # 实时链路三步走：地理编码拿坐标 -> 按坐标请求预报 -> 把上游 JSON 映射成 Output Schema。
    # 任何一步的网络或结构问题都转成 ToolFailure，交给 Runtime 统一决定重试还是回写错误。
    async def _live_output(self, params: WeatherQueryInput) -> WeatherQueryOutput:
        place = await self.geocode(params.city)
        query = {
            "latitude": place.latitude,
            "longitude": place.longitude,
            "current": ",".join(
                [
                    "temperature_2m",
                    "relative_humidity_2m",
                    "apparent_temperature",
                    "weather_code",
                    "wind_speed_10m",
                ]
            ),
            "hourly": "temperature_2m,precipitation_probability,weather_code",
            "daily": ",".join(
                [
                    "weather_code",
                    "temperature_2m_max",
                    "temperature_2m_min",
                    "precipitation_probability_max",
                ]
            ),
            "timezone": "auto",
            "forecast_days": params.days,
            "temperature_unit": params.unit,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(FORECAST_URL, params=query)
                resp.raise_for_status()
                payload = resp.json()
        except httpx.TimeoutException as exc:
            raise ToolFailure.of(ToolErrorCode.TIMEOUT, "天气服务超时", "可重试") from exc
        except httpx.HTTPError as exc:
            raise ToolFailure.of(
                ToolErrorCode.UPSTREAM_ERROR, f"天气服务不可用：{exc}", "可重试"
            ) from exc

        # 上游字段可能缺失或为 null，这里逐个兜底成 0 / 空串：
        # 次要字段没值不该让整次调用失败，但紧接着会单独检查关键结构是否完整。
        current_raw = payload.get("current") or {}
        hourly_raw = payload.get("hourly") or {}
        daily_raw = payload.get("daily") or {}
        if not current_raw or not daily_raw:
            raise ToolFailure.of(
                ToolErrorCode.UPSTREAM_ERROR, "天气服务返回结构不完整", "可重试"
            )

        code = int(current_raw.get("weather_code", 0))
        condition, icon = describe_weather(code)
        current = CurrentWeather(
            observed_at=str(current_raw.get("time", "")),
            temperature=float(current_raw.get("temperature_2m", 0.0)),
            feels_like=float(current_raw.get("apparent_temperature", 0.0)),
            humidity=int(current_raw.get("relative_humidity_2m", 0) or 0),
            wind_speed=float(current_raw.get("wind_speed_10m", 0.0) or 0.0),
            precipitation_probability=int(
                (hourly_raw.get("precipitation_probability") or [0])[0] or 0
            ),
            weather_code=code,
            condition=condition,
            icon=icon,
        )

        hourly_times = hourly_raw.get("time") or []
        hourly_temps = hourly_raw.get("temperature_2m") or []
        hourly_probs = hourly_raw.get("precipitation_probability") or []
        hourly_codes = hourly_raw.get("weather_code") or []
        # 逐小时序列从当天 00:00 开始，这里裁到"当前小时"起的 24 小时
        current_hour = str(current_raw.get("time", ""))[:13]
        start = next(
            (i for i, label in enumerate(hourly_times) if str(label)[:13] >= current_hour),
            0,
        )
        hourly: list[HourlyPoint] = []
        # 三组数组理论上等长，但上游偶尔会缺项，所以每次取值都带下标检查并用 0 兜底，
        # 避免一个 IndexError 把一次本来正常的查询整体打成失败。
        for idx in range(start, min(start + 24, len(hourly_times))):
            time_label = hourly_times[idx]
            hour_code = int(hourly_codes[idx] or 0) if idx < len(hourly_codes) else 0
            hourly.append(
                HourlyPoint(
                    time=str(time_label),
                    temperature=float(hourly_temps[idx] or 0.0)
                    if idx < len(hourly_temps)
                    else 0.0,
                    precipitation_probability=int(hourly_probs[idx] or 0)
                    if idx < len(hourly_probs)
                    else 0,
                    weather_code=hour_code,
                    condition=describe_weather(hour_code)[0],
                )
            )

        daily_times = daily_raw.get("time") or []
        daily_max = daily_raw.get("temperature_2m_max") or []
        daily_min = daily_raw.get("temperature_2m_min") or []
        daily_probs = daily_raw.get("precipitation_probability_max") or []
        daily_codes = daily_raw.get("weather_code") or []
        daily: list[DailyPoint] = []
        for idx, day_label in enumerate(daily_times):
            day_code = int(daily_codes[idx] or 0) if idx < len(daily_codes) else 0
            day_condition, day_icon = describe_weather(day_code)
            daily.append(
                DailyPoint(
                    date=str(day_label),
                    temp_max=float(daily_max[idx] or 0.0) if idx < len(daily_max) else 0.0,
                    temp_min=float(daily_min[idx] or 0.0) if idx < len(daily_min) else 0.0,
                    precipitation_probability=int(daily_probs[idx] or 0)
                    if idx < len(daily_probs)
                    else 0,
                    weather_code=day_code,
                    condition=day_condition,
                    icon=day_icon,
                )
            )

        # 序列为空说明上游返回了残缺数据：报可重试的上游错误，
        # 而不是把空列表交出去，让模型自己猜「为什么没有预报」。
        if not hourly or not daily:
            raise ToolFailure.of(
                ToolErrorCode.UPSTREAM_ERROR, "天气服务返回空序列", "可重试"
            )

        return WeatherQueryOutput(
            city=place.name or params.city,
            region=place.region,
            country=place.country,
            timezone=str(payload.get("timezone") or place.timezone),
            latitude=place.latitude,
            longitude=place.longitude,
            unit=params.unit,
            current=current,
            hourly=hourly,
            daily=daily,
            source="open-meteo",
            fetched_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        )


# ---------------------------------------------------------------------------
# 离线 fixture：同一个城市 + 同一天生成稳定数据，供 CLI / 测试 / 演示使用
# ---------------------------------------------------------------------------


# 降级/演示数据生成器：不访问网络，也不依赖当前时刻的秒级细节。
# 关键设计是「同城市 + 同日期 + 同单位 -> 完全相同的输出」，让 CLI 验收和单测都能稳定断言。
def _fixture_output(params: WeatherQueryInput) -> WeatherQueryOutput:
    now = datetime.now().astimezone().replace(minute=0, second=0, microsecond=0)
    # 把「城市 + 日期 + 单位」拼成种子文本，再用 sha256 转成整数当作随机种子：
    # 于是同一天多次运行得到一模一样的数字，只有跨天才「换一套天气」。
    seed_text = f"{params.city.strip().lower()}::{now.date().isoformat()}::{params.unit}"
    seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed)

    # 用余弦模拟季节：北半球 7 月最热、1 月最冷，再叠一点随机偏移让不同城市不像复制粘贴。
    month = now.month
    season = -11.0 * math.cos((month - 1) / 12 * 6.283)
    base = 20.0 + season + rng.uniform(-4.0, 4.0)
    # 基准温度先按摄氏度算好，最后整体换算成华氏度：两种单位下的曲线形状因此保持一致。
    if params.unit == "fahrenheit":
        base = base * 9 / 5 + 32

    hourly: list[HourlyPoint] = []
    # 逐小时温度用正弦曲线拟合日夜温差：约 15 点最高、凌晨最低，比纯随机更像真实天气。
    for step in range(24):
        moment = now + timedelta(hours=step)
        amplitude = 5.0 if params.unit == "celsius" else 9.0
        daily_wave = math.sin((moment.hour - 9) / 24 * 6.283)
        temp = round(base + amplitude * daily_wave + rng.uniform(-0.8, 0.8), 1)
        # 用加权随机挑天气代码，晴天权重最高：让演示数据大概率是可读的好天气。
        code = rng.choices(
            [0, 1, 2, 3, 61, 63, 80, 95], weights=[35, 20, 18, 10, 8, 4, 3, 2]
        )[0]
        hourly.append(
            HourlyPoint(
                time=moment.strftime("%Y-%m-%dT%H:00"),
                temperature=temp,
                precipitation_probability=rng.choice([0, 0, 10, 20, 35, 55, 75]),
                weather_code=code,
                condition=describe_weather(code)[0],
            )
        )

    daily: list[DailyPoint] = []
    # 只生成用户要的那几天；最高温和最低温分开取值，保证「最高温高于最低温」这个常识成立。
    for step in range(params.days):
        day = now + timedelta(days=step)
        day_code = rng.choices(
            [0, 1, 2, 3, 61, 80, 95], weights=[30, 22, 20, 12, 10, 4, 2]
        )[0]
        day_condition, day_icon = describe_weather(day_code)
        high = round(base + rng.uniform(2.0, 6.0), 1)
        low = round(base - rng.uniform(2.0, 7.0), 1)
        daily.append(
            DailyPoint(
                date=day.strftime("%Y-%m-%d"),
                temp_max=high,
                temp_min=low,
                precipitation_probability=rng.choice([0, 10, 20, 40, 60, 80]),
                weather_code=day_code,
                condition=day_condition,
                icon=day_icon,
            )
        )

    # 当前天气直接复用逐小时序列的第一项：这样「现在」和「未来 24 小时」在数据上自洽，
    # 不会出现「现在 30 度、下一小时 12 度」这种自相矛盾的演示。
    current_code = hourly[0].weather_code
    current_condition, current_icon = describe_weather(current_code)
    current = CurrentWeather(
        observed_at=hourly[0].time,
        temperature=hourly[0].temperature,
        feels_like=round(hourly[0].temperature - rng.uniform(0.5, 2.5), 1),
        humidity=rng.randint(45, 88),
        wind_speed=round(rng.uniform(3.0, 18.0), 1),
        precipitation_probability=hourly[0].precipitation_probability,
        weather_code=current_code,
        condition=current_condition,
        icon=current_icon,
    )

    # source 和 region 明确写成 fixture / 演示数据：降级后如果还标成实时来源，
    # 模型会把编造的温度当成事实讲给用户，这是这类系统最危险的失败方式。
    return WeatherQueryOutput(
        city=params.city,
        region="演示数据",
        country="--",
        timezone=str(now.tzinfo or "Asia/Shanghai"),
        latitude=0.0,
        longitude=0.0,
        unit=params.unit,
        current=current,
        hourly=hourly,
        daily=daily,
        source="fixture",
        fetched_at=datetime.now().astimezone().isoformat(timespec="seconds"),
    )


# 工厂函数：从环境变量读 WEATHER_SOURCE，把「怎么读配置」收在一处，
# server 与工具装配都复用它，避免两处对默认值的理解不一致。
def weather_service_from_env() -> WeatherService:
    return WeatherService(source_mode=os.getenv("WEATHER_SOURCE", "auto"))
