"""Verify the released weights against one real fixed-validation sample."""
import json,sys,time
from pathlib import Path
import torch
from torch.utils.data import default_collate

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from method.irwm_bev_t_occ.release import load_world,predict_future,CHECKPOINT_SHA256
from method.irwm_bev_t_occ.data import CachedWorldDataset
from method.full_diffusionv8 import world_network
from method.full_diffusionv8.world_geometry import align_to_anchor

def main():
    torch.set_num_threads(1);torch.cuda.set_device(0)
    config=json.loads((ROOT/"ckps/irwm_bev_t_occ_only/release/training_config.server.json").read_text())
    assert Path(world_network.__file__).resolve().is_relative_to(ROOT)
    model=load_world(device="cuda:0")
    dataset=CachedWorldDataset(config["index_directory"],"val",include_feature_targets=False)
    sample=default_collate([dataset[0]])
    batch={k:v.to("cuda:0") if isinstance(v,torch.Tensor) else v for k,v in sample.items()}
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        output=predict_future(model,batch["history_bev"],batch["history_poses"],batch["temporal_delta"],batch["speed"])
        aligned,valid=align_to_anchor(batch["history_bev"].flatten(0,1),batch["history_poses"].flatten(0,1))
        expected=model(aligned.unflatten(0,(1,3)),valid.unflatten(0,(1,3)),batch["temporal_delta"],batch["speed"])
    assert output.shape==(1,6,64,64,64) and torch.isfinite(output).all()
    torch.testing.assert_close(output,expected,rtol=0,atol=0)
    result={"passed":True,"checkpoint_sha256":CHECKPOINT_SHA256,"epoch":17,
            "strict_load":True,"all_finite":True,"future_shape":list(output.shape),
            "wrapper_equal_to_original_forward":True,"real_validation_route_id":int(batch["route_id"][0]),
            "implementation_path":str(world_network.__file__),"unix":time.time()}
    (ROOT/"docs/irwm_bev_t_occ_only/release_validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
