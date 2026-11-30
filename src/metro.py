"""地铁线路加载、加权图构建与双目标规划。

线路分层建模：
- 节点 = (station, line)：同一站不同线路视为不同节点。
- 运行边：同一线路内相邻站，权 1（一站）。
- 换乘边：同站跨线，权 = transfer_penalty。

双目标：
- 最快路径：transfer_penalty = 极小正数（先比站数，同站数再比换乘）。
- 最少换乘：transfer_penalty = 站点总数（先比换乘，同换乘再比站数）。
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

from graph import dijkstra

Node = Tuple[str, str]  # (station, line)


def load_metro(path: str) -> dict:
    """读取 metro.json：{"lines": {线路: [站...]}, "coords": {站: [x,y]}}。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_graph(lines: Dict[str, List[str]], transfer_penalty: float = 0.0) -> dict:
    """按线路分层构建邻接表。"""
    g: dict = {}
    # 运行边：同一线路内相邻站
    for line, stations in lines.items():
        for i in range(len(stations) - 1):
            a = (stations[i], line)
            b = (stations[i + 1], line)
            g.setdefault(a, []).append((b, 1.0))
            g.setdefault(b, []).append((a, 1.0))
    # 换乘边：同站跨线
    station_lines: Dict[str, List[str]] = {}
    for line, stations in lines.items():
        for s in stations:
            station_lines.setdefault(s, []).append(line)
    for station, ls in station_lines.items():
        for i in range(len(ls)):
            for j in range(i + 1, len(ls)):
                a = (station, ls[i])
                b = (station, ls[j])
                g.setdefault(a, []).append((b, transfer_penalty))
                g.setdefault(b, []).append((a, transfer_penalty))
    return g


def _count_transfers(path: List[Node]) -> int:
    lines = [line for _, line in path]
    return sum(1 for i in range(1, len(lines)) if lines[i] != lines[i - 1])


def plan_route(
    lines: Dict[str, List[str]],
    start: str,
    goal: str,
    transfer_penalty: float = 0.0,
) -> Optional[dict]:
    """规划 start → goal。

    返回 {"stations": [站序列], "transfers": 换乘次数, "cost": 总代价}
    ；起点终点不连通返回 None。
    """
    if start == goal:
        return {"stations": [start], "transfers": 0, "cost": 0.0}

    g = build_graph(lines, transfer_penalty)
    S, T = "__START__", "__GOAL__"
    g[S] = []
    g[T] = []
    for line, stations in lines.items():
        if start in stations:
            g[S].append(((start, line), 0.0))
        if goal in stations:
            g.setdefault((goal, line), []).append((T, 0.0))

    res = dijkstra(g, S, T)
    if res.path is None:
        return None

    path: List[Node] = [n for n in res.path if n not in (S, T)]
    stations: List[str] = []
    for st, _line in path:
        if not stations or stations[-1] != st:
            stations.append(st)
    transfers = _count_transfers(path)
    return {"stations": stations, "transfers": transfers, "cost": res.cost}


def _hops(route: Optional[dict]) -> Optional[dict]:
    """把 cost 统一改成乘坐站数（不含换乘惩罚），便于两种方案直接比较。"""
    if route is not None:
        route["cost"] = float(len(route["stations"]) - 1)
    return route


def fastest_path(lines: Dict[str, List[str]], start: str, goal: str) -> Optional[dict]:
    """最快路径：先比站数，站数相同再比换乘次数。

    换乘惩罚取一个很小的正数 eps：只要「换乘次数 × eps < 1」，它就不会让
    站数更多的路线胜出，只在站数相同时起决胜作用。惩罚为 0 时，同站数的
    几条路线谁先出堆完全取决于入堆顺序，可能报出多余的换乘。
    """
    eps = 1.0 / (len(build_graph(lines)) + 1)  # 换乘次数 < 分层节点数
    return _hops(plan_route(lines, start, goal, transfer_penalty=eps))


def fewest_transfers_path(lines: Dict[str, List[str]], start: str, goal: str) -> Optional[dict]:
    """最少换乘路径：先比换乘次数，换乘相同再比站数。

    惩罚必须大于任何一条路线可能的站数，才能保证「少一次换乘」永远划算。
    简单路径最多经过全部站点，所以取「站点总数」即可；固定取 10 时，
    一条超过 10 站的直达线会输给「2 站 + 1 次换乘」的路线。
    """
    n_stations = len({s for stations in lines.values() for s in stations})
    return _hops(plan_route(lines, start, goal, transfer_penalty=float(n_stations)))
