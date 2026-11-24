"""沿用v4锁定依赖，保持图像计算一致。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = ROOT / 'runtime_dependencies'
if not DEPENDENCIES.is_dir():
    raise RuntimeError('当前版本runtime_dependencies不存在，先设置锁定依赖')
sys.dont_write_bytecode = True
sys.path.insert(0, str(DEPENDENCIES))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONPATH'] = str(DEPENDENCIES) + os.pathsep + str(ROOT / 'dependencies')
import cv2

if cv2.__version__ != '5.1.0' or not Path(cv2.__file__).resolve().is_relative_to(DEPENDENCIES.resolve()):
    raise RuntimeError('必须使用锁定的OpenCV 5.1.0；拒绝不同检测行为')

VERSIONS = {'opencv': cv2.__version__, 'opencv_python': '5.1.0.95', 'opencv_module': str(cv2.__file__)}
