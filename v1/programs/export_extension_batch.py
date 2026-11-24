from pathlib import Path
import subprocess,time,json,sys
r=Path(__file__).resolve().parents[1]
start,end=map(int,sys.argv[1:3]);t=time.perf_counter()
cmd=[sys.executable,"-B",str(r/"programs/render_merged_report.py"),"--input",str(r/"tmp/merged_extension.json"),"--images-only","--render-frames",f"{start}:{end}","--output-root",str(r/"results")]
p=subprocess.run(cmd)
d=dict(start=start,end=end,seconds=time.perf_counter()-t,exit_code=p.returncode)
with (r/f"tmp/export_{start}_{end}_timing.json").open("x") as f:json.dump(d,f)
raise SystemExit(p.returncode)
