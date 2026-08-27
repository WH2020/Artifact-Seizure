from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SEIZURE_DIR = ROOT / "Seizure_Detection"
if str(SEIZURE_DIR) not in sys.path:
    sys.path.insert(0, str(SEIZURE_DIR))

from benchmark_tusz_convnext1d_transformer_v1 import (  # noqa: E402
    run_synthetic_resource_benchmark,
)
from optimized_pipeline.convnext1d_transformer_end_to_end import (  # noqa: E402
    ConvNeXtTransformer1DConfig,
)


def test_synthetic_resource_benchmark_reports_measured_gates():
    config = ConvNeXtTransformer1DConfig(
        history_seconds=30,
        conv_width=8,
        conv_depths=(1,),
        conv_kernel_size=3,
        d_model=16,
        num_heads=4,
        num_layers=1,
        ffn_dim=32,
    )
    result = run_synthetic_resource_benchmark(
        config=config,
        inference_batch_size=1,
        training_batch_size=1,
        inference_iterations=1,
        torch_threads=1,
        seed=43,
    )
    assert result["schema_version"] == "cnn_transformer_resource_benchmark_v1"
    assert result["model_family"] == "causal_cnn_tiny_transformer"
    assert result["candidate_policy"] == "none_full_timeline_dense_scan"
    assert result["parameter_count"] <= 120_000
    assert result["inference"]["decisions_per_second"] > 0
    assert result["training"]["optimizer_steps"] == 1
    assert result["resource"]["sampled_peak_rss_delta_bytes"] >= 0
    assert result["resource"]["mandatory_limit_bytes"] == 512 * 1024 * 1024
    assert result["resource"]["preferred_limit_bytes"] == 480 * 1024 * 1024
    assert isinstance(result["resource"]["mandatory_passed"], bool)
    assert isinstance(result["resource"]["preferred_passed"], bool)
