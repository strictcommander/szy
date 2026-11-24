from pathlib import Path
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
DEPLOY = ROOT.parent.parent / "qwen3-vl-8b"
old_pid = int((DEPLOY / "run/server.pid").read_text())
subprocess.run([sys.executable, str(DEPLOY / "manage.py"), "stop"], cwd=ROOT, check=True)
try:
    for _ in range(300):
        if not Path(f"/proc/{old_pid}").exists():
            break
        time.sleep(0.1)
    else:
        raise TimeoutError("Previous model service did not stop")
    with (ROOT / "qwen_run.log").open("xb") as output:
        subprocess.run([str(DEPLOY / ".venv/bin/python"), "-u", str(ROOT / "evaluate_qwen.py")],
                       cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)
finally:
    # 本批次运行结束后恢复此前的后台模型服务。
    subprocess.run([sys.executable, str(DEPLOY / "manage.py"), "start"], cwd=ROOT, check=True)
    restored_pid = int((DEPLOY / "run/server.pid").read_text())
    deadline = time.monotonic() + 240
    while True:
        if not Path(f"/proc/{restored_pid}").exists():
            raise RuntimeError("Restored model service exited")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
                health = json.load(response)
            break
        except urllib.error.URLError:
            if time.monotonic() > deadline:
                raise TimeoutError("Restored service did not become ready")
            time.sleep(3)
    with (ROOT / "service_restored.json").open("x") as output:
        json.dump({"server_pid": restored_pid, "health": health}, output, indent=2)
    print("SERVICE_RESTORED", restored_pid, flush=True)
print("BATCH_MODEL_RUN_COMPLETED", flush=True)
