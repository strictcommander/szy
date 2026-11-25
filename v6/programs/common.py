"""四点身份、文件输出和坐标定义。"""
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

IDENTITIES = ('main_left', 'main_right', 'tail_left', 'tail_right')
NAMES = ('左主翼', '右主翼', '左尾翼', '右尾翼')


def now():
    return datetime.now(ZoneInfo('Asia/Singapore')).isoformat()


def save_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def atomic_status(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.writing')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


@dataclass(frozen=True)
class Frame:
    camera: str
    index: int
    timestamp: int
    path: Path


def crop_box(center, half, width, height):
    x, y = center
    return (max(0, int(x-half)), max(0, int(y-half)),
            min(width, int(x+half)+1), min(height, int(y+half)+1))


def fixed_matching(edges):
    """只接受所有最大基数匹配共有的边，不用最近候选打破身份歧义。"""
    edges = {name: tuple(sorted(set(edges.get(name, ())))) for name in IDENTITIES}
    def solve(forbidden=None):
        owners = {}
        def augment(name, visited):
            for candidate in edges[name]:
                if (name, candidate) == forbidden or candidate in visited:
                    continue
                visited.add(candidate)
                if candidate not in owners or augment(owners[candidate], visited):
                    owners[candidate] = name
                    return True
            return False
        for name in IDENTITIES:
            augment(name, set())
        return {name: candidate for candidate, name in owners.items()}
    selected = solve()
    fixed = {name: candidate for name, candidate in selected.items()
             if len(solve((name, candidate))) < len(selected)}
    return dict(fixed=fixed, ambiguous=[n for n in IDENTITIES if edges[n] and n not in fixed])
