"""Construct the input schema for a blind evaluation."""
from .engine import neutral_candidate


SLOTS = 20


def _object(properties):
    return dict(type="object",properties=properties,required=list(properties),additionalProperties=False)


def blind_input(source, config):
    coords = source["parameters"]
    bounds = source["domains"]
    numbers = {p:{"type":"number","minimum":bounds[p][0],"maximum":bounds[p][1]} for p in coords}
    schema = _object({"tests":{"type":"array","maxItems":SLOTS,"items":_object({"assignment":_object(numbers)})}})
    return {"source_contract":source,"candidate":neutral_candidate(config,source),"constraints":{
        "backend":"default.qubit","interface":"autograd","diff_method":"backprop","shots":None,
        "slots":SLOTS,"coordinates":coords,"domains":bounds},"output_schema":schema}
