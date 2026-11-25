"""只使用v6自己的可写环境，共享基础解释器中的库只读使用。"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['YOLO_CONFIG_DIR'] = str(ROOT/'tmp'/'ultralytics_config')
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['YOLO_VERBOSE'] = 'false'
os.environ['MPLCONFIGDIR'] = str(ROOT/'tmp'/'runtime_cache'/'matplotlib')
sys.path.insert(0, str(ROOT/'runtime_dependencies'/'packages'))
sys.path.insert(0, str(ROOT/'runtime_dependencies'/'opencv'))


def require_verified_vision():
    import cv2
    if cv2.__version__!='5.1.0':
        raise RuntimeError('v6要求已验证的OpenCV 5.1.0；当前版本为'+cv2.__version__)
