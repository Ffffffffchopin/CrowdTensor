from pathlib import Path
from crowdtensor.aggregation.streaming import Int8BlockwiseCodec, aggregate_vectors
from crowdtensor.core.delta_policy import make_plan
from crowdtensor.core.v01_contracts import ArtifactRef, CheckpointRef, DataSlice, DeltaArtifact, DeltaSyncConfig
from datetime import datetime, timezone

def artifact(name="a"):
    return ArtifactRef(name, name, 1, "0"*64, "int8_blockwise", 256, 1)
def delta(name, step=0, tokens=10):
    return DeltaArtifact(artifact(name), step, step+1, tokens, 1, 2.0, 1.0, 1.0, True)
def test_policy_staleness_and_token_weight():
    p = make_plan(2, [delta("fresh", 2, 10), delta("old", 0, 10), delta("future", 3, 10)], DeltaSyncConfig(max_staleness=1, staleness_decay=.5))
    assert [x.artifact.artifact_id for x in p.accepted] == ["fresh"]
    assert {x[0] for x in p.rejected} == {"old", "future"}
def test_nesterov_formula_and_resume():
    out, v = aggregate_vectors([10., 10.], [([2., 4.], 1)], lr=.5, momentum=.9)
    resumed, _ = aggregate_vectors(out, [([1., 1.], 1)], lr=.5, momentum=.9, velocity=v)
    uninterrupted, _ = aggregate_vectors(out, [([1., 1.], 1)], lr=.5, momentum=.9, velocity=v)
    assert resumed == uninterrupted and out == [8.1, 6.2]
def test_int8_codec_roundtrip(tmp_path: Path):
    values = [(-3.0 + i*.013) for i in range(1000)]; p=tmp_path/"d.bin"; c=Int8BlockwiseCodec(64); c.encode(values,p); restored=c.decode(p)
    assert p.stat().st_size < 0.35 * len(values) * 4
    assert max(abs(a-b) for a,b in zip(values,restored)) < .04
