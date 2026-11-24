"""v5 四个物理身份、坐标与独占输出约定。"""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

IDENTITIES = ("main_left", "main_right", "tail_left", "tail_right")
NAMES = dict(zip(IDENTITIES, ("左主翼", "右主翼", "左尾翼", "右尾翼")))
NUMBERS = {name: index + 1 for index, name in enumerate(IDENTITIES)}
WIDTH, HEIGHT = 4096, 3000
FULL = [0, 0, WIDTH, HEIGHT]
VERSION = "v5"


def dump_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now():
    return datetime.now(ZoneInfo("Asia/Singapore")).isoformat()


def crop(point):
    left = max(0, min(WIDTH - 1000, int(round(point[0])) - 500))
    top = max(0, min(HEIGHT - 1000, int(round(point[1])) - 500))
    return [left, top, left + 1000, top + 1000]


def entry(detection, box):
    return dict(camera=detection["camera"], frame=detection["frame"],
                path=detection["source"], crop=list(box))


def unique_matching(edges):
    """标准增广路最大匹配；删去选中边仍能同阶匹配时，该边并非唯一。"""
    adjacency = {name: tuple(sorted(set(edges.get(name, ())))) for name in IDENTITIES}

    def solve(forbidden=None):
        owners = {}

        def augment(identity, visited):
            for candidate in adjacency[identity]:
                if (identity, candidate) == forbidden or candidate in visited:
                    continue
                visited.add(candidate)
                if candidate not in owners or augment(owners[candidate], visited):
                    owners[candidate] = identity
                    return True
            return False

        for identity in IDENTITIES:
            augment(identity, set())
        return {identity: candidate for candidate, identity in owners.items()}

    selected = solve()
    fixed = {identity: candidate for identity, candidate in selected.items()
             if len(solve((identity, candidate))) < len(selected)}
    return dict(fixed=fixed, maximum_size=len(selected),
                ambiguous=[name for name in IDENTITIES if adjacency[name] and name not in fixed],
                admissible={name: list(values) for name, values in adjacency.items()})
