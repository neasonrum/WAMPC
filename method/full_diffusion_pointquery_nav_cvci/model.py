"""Initialize the joint planner from the trained navigation E2E head."""
import torch

from method.full_diffusion_pointquery_cvci.model import FuturePointPlanner, blocks
from method.full_diffusion_pointquery_nav import FORMAT as NAV_FORMAT, METHOD as NAV_METHOD
from method.full_diffusion_pointquery_nav.model import PointQueryHead
from .utils import sha


class NavigationFuturePlanner(FuturePointPlanner):
    def load_pretrained(self, config, artifact):
        checkpoint = config["planner_checkpoint"]
        if sha(checkpoint) != config["planner_checkpoint_sha256"]:
            raise ValueError("The selected navigation E2E checkpoint checksum differs")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (state["format"] != NAV_FORMAT or state["method"] != NAV_METHOD
                or state["progress"]["epoch"] != 10 or state["progress"]["updates"] != 9270
                or state["config"]["model"] != config["model"]
                or state["dataset"]["normalization"]["normalization"] != artifact["normalization"]):
            raise ValueError("Expected the completed navigation E2E experiment")
        self.base.load_state_dict(state["model"], strict=True)
        self.initialization = {
            "checkpoint": checkpoint, "sha256": config["planner_checkpoint_sha256"],
            "method": NAV_METHOD, "strict": True, "loaded_tensors": len(state["model"]),
            "progress": state["progress"], "new_future_gate_initial_probability": config["future_readout"]["initial_probability"],
        }

    def forward(self, noisy, time, condition):
        base = self.base
        self.codec.check_shape(noisy)
        features = blocks.gen_sineembed_for_position(noisy, hidden_dim=base.slot_width)
        features = features + base.type_embedding(base.type_ids)[None] + base.slot_embedding(base.slot_ids)[None]
        navigation = condition["navigation_token"]
        path_query = base.fuse_navigation(
            base.path_query_encoder(features[:, :10]), navigation, base.path_navigation_fusion,
        ) + condition["behavior_offset"]
        temporal_query = base.fuse_navigation(
            base.temporal_query_encoder(features[:, 10:]), navigation, base.temporal_navigation_fusion,
        ) + condition["temporal_behavior_offset"]
        path_time = base.time_mlp(time * 1000)[:, None]
        temporal_time = base.temporal_time_mlp(time * 1000)[:, None]
        metric = self.codec.to_metric(noisy)
        predictions = []
        for index, (layer, temporal_layer) in enumerate(zip(base.layers, base.temporal_layers)):
            path_query, path = self.decode(
                layer, path_query, metric[:, :10], condition["bev"][index], condition["ego"],
                path_time, self.adapter["spatial"][index], condition["future"][index],
            )
            temporal_query, temporal = self.decode(
                temporal_layer, temporal_query, metric[:, 10:], condition["temporal_bev"][index], condition["ego"],
                temporal_time, self.adapter["temporal"][index], condition["temporal_future"][index],
            )
            prediction = self.codec.encode_metric(torch.cat((path, temporal), 1))
            predictions.append(prediction)
            metric = self.codec.to_metric(prediction.detach())
        return {"predictions": torch.stack(predictions), "behavior_logits": condition["behavior_logits"]}


def build_planner(config, normalization):
    return NavigationFuturePlanner(PointQueryHead(**config["model"], normalization=normalization), config)
