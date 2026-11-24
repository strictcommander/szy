"""实图验证同次查询四标记与逐标记查询的切片一致性。"""
import runtime_environment
import argparse
import json
from pathlib import Path
import numpy as np
from common_v5 import IDENTITIES,FULL,read_json,dump_new,entry
from association_v5 import seed_markers,query_fits
from association_v4 import reference_queries
from mose3_runtime_v4 import ModelRunner


def main(run):
    config=read_json(run/"configuration.json")
    seeds=read_json(run/"automatic_seeds.json")
    if not seeds or len(config["frames"])<2:
        raise RuntimeError("GPU实图验证需要本轮四点参考和至少两帧")
    source,markers=None,None
    for seed in seeds:
        candidate=read_json(run/"detections"/f"{seed['camera']}_{seed['frame']:06d}.json")
        mapped=seed_markers(candidate)
        if mapped is not None and set(mapped)==set(IDENTITIES) and all(query_fits(m,FULL) for m in mapped.values()):
            source,markers=candidate,mapped
            break
    if source is None:
        raise RuntimeError("本轮实图缺少可同时查询四个标记的画面")
    camera,frame=source["camera"],source["frame"]
    target=next(f for f in config["frames"] if f!=frame)
    destination=read_json(run/"detections"/f"{camera}_{target:06d}.json")
    queries=np.vstack([reference_queries(markers[n]) for n in IDENTITIES])
    entries=[entry(source,FULL),entry(destination,FULL)]
    runner=ModelRunner()
    checks=[]
    for query_index in (0,1):
        together=runner.infer(entries,queries,query_index)
        for index,name in enumerate(IDENTITIES):
            separately=runner.infer(entries,reference_queries(markers[name]),query_index)
            for field in ("point_tracks_top","point_visibility_logits"):
                same=all(np.array_equal(np.asarray(all_row[field])[index*17:(index+1)*17],np.asarray(one_row[field]))
                         for all_row,one_row in zip(together["rows"],separately["rows"]))
                checks.append(dict(query_frame_idx=query_index,identity_id=name,field=field,passed=bool(same)))
            print(json.dumps(dict(event="gpu_probe",checks=len(checks),query_frame_idx=query_index,identity_id=name)),flush=True)
    passed=sum(c["passed"] for c in checks)
    report=dict(version="v5",passed=passed,failed=len(checks)-passed,checks=checks,
                source_frames=[frame,target],camera=camera,gpu=runner.gpu_name,
                scope="同一模型输入下68点与17点查询结果逐值一致；不验证物理身份真值")
    dump_new(run/"gpu_probe.json",report)
    if report["failed"]:
        raise RuntimeError("四标记查询切片与逐标记查询不一致")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--run-dir",type=Path,required=True)
    main(parser.parse_args().run_dir.resolve(strict=True))
