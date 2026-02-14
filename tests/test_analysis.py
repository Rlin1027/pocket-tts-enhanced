"""
Test suite for pocket_tts_enhanced.analysis module.
"""

import pytest
from pocket_tts_enhanced.analysis import (
    ModelConfig,
    ParameterCounter,
    FLOPsEstimator,
    MemoryEstimator,
    LatencyProfiler,
    ArchitectureAnalyzer,
)


class TestModelConfig:
    """Test ModelConfig dataclass and presets."""

    def test_small_preset(self):
        config = ModelConfig.small()
        assert config.model_name == "small"
        assert config.dim == 512
        assert config.ldim == 128
        assert config.num_heads == 8
        assert config.num_layers == 12

    def test_medium_preset(self):
        config = ModelConfig.medium()
        assert config.model_name == "medium"
        assert config.dim == 768
        assert config.ldim == 256
        assert config.num_heads == 12
        assert config.num_layers == 18

    def test_large_preset(self):
        config = ModelConfig.large()
        assert config.model_name == "large"
        assert config.dim == 1024
        assert config.ldim == 512
        assert config.num_heads == 16
        assert config.num_layers == 24

    def test_seanet_hop_length(self):
        config = ModelConfig.small()
        expected = 8 * 6 * 5 * 4  # Product of ratios
        assert config.seanet_hop_length == expected

    def test_compression_ratio(self):
        config = ModelConfig.small()
        expected = 24000 / 12.5
        assert config.compression_ratio == expected

    def test_custom_config(self):
        config = ModelConfig(
            model_name="custom",
            dim=256,
            ldim=64,
            num_heads=4,
            num_layers=6,
            flow_mlp_hidden=512,
            seanet_channels=32,
            seanet_ratios=[4, 4, 4],
            mimi_transformer_layers=2,
            mimi_d_model=128,
        )
        assert config.seanet_hop_length == 64


class TestParameterCounter:
    """Test parameter counting logic."""

    def test_transformer_params_positive(self):
        config = ModelConfig.small()
        counter = ParameterCounter(config)
        params = counter.count_transformer_params()

        assert params["qkv_projections"] > 0
        assert params["output_projections"] > 0
        assert params["ffn"] > 0
        assert params["layer_norms"] > 0
        assert params["total"] > 0

    def test_transformer_params_sum(self):
        config = ModelConfig.small()
        counter = ParameterCounter(config)
        params = counter.count_transformer_params()

        expected_total = (
            params["qkv_projections"]
            + params["output_projections"]
            + params["ffn"]
            + params["layer_norms"]
        )
        assert params["total"] == expected_total

    def test_flow_net_params_positive(self):
        config = ModelConfig.small()
        counter = ParameterCounter(config)
        params = counter.count_flow_net_params()

        assert params["input_projection"] > 0
        assert params["hidden_projection"] > 0
        assert params["adaptive_ln"] > 0
        assert params["total"] > 0

    def test_mimi_params_positive(self):
        config = ModelConfig.small()
        counter = ParameterCounter(config)
        params = counter.count_mimi_params()

        assert params["seanet_encoder"] > 0
        assert params["seanet_decoder"] > 0
        assert params["mimi_encoder_transformer"] > 0
        assert params["mimi_decoder_transformer"] > 0
        assert params["quantizer"] > 0
        assert params["total"] > 0

    def test_conditioner_params_positive(self):
        config = ModelConfig.small()
        counter = ParameterCounter(config)
        params = counter.count_conditioner_params()

        assert params["embedding_table"] > 0
        assert params["projection"] > 0
        assert params["total"] > 0

    def test_total_params_sum(self):
        config = ModelConfig.small()
        counter = ParameterCounter(config)
        total = counter.total_params()

        assert total["transformer"] > 0
        assert total["flow_net"] > 0
        assert total["mimi"] > 0
        assert total["conditioner"] > 0

        expected_total = (
            total["transformer"] + total["flow_net"] + total["mimi"] + total["conditioner"]
        )
        assert total["total"] == expected_total

    def test_format_report_contains_model_name(self):
        config = ModelConfig.small()
        counter = ParameterCounter(config)
        report = counter.format_report()

        assert "small" in report
        assert "TOTAL" in report

    def test_larger_config_has_more_params(self):
        small_counter = ParameterCounter(ModelConfig.small())
        large_counter = ParameterCounter(ModelConfig.large())

        small_total = small_counter.total_params()["total"]
        large_total = large_counter.total_params()["total"]

        assert large_total > small_total


class TestFLOPsEstimator:
    """Test FLOPs estimation logic."""

    def test_transformer_flops_positive(self):
        config = ModelConfig.small()
        estimator = FLOPsEstimator(config)
        flops = estimator.estimate_transformer_flops(seq_len=100)

        assert flops["attention_per_layer"] > 0
        assert flops["ffn_per_layer"] > 0
        assert flops["total_per_layer"] > 0
        assert flops["total"] > 0

    def test_transformer_flops_scale_with_seq_len(self):
        config = ModelConfig.small()
        estimator = FLOPsEstimator(config)

        flops_50 = estimator.estimate_transformer_flops(seq_len=50)
        flops_100 = estimator.estimate_transformer_flops(seq_len=100)

        assert flops_100["total"] > flops_50["total"]

    def test_flow_net_flops_positive(self):
        config = ModelConfig.small()
        estimator = FLOPsEstimator(config)
        flops = estimator.estimate_flow_net_flops()

        assert flops > 0

    def test_mimi_decode_flops_positive(self):
        config = ModelConfig.small()
        estimator = FLOPsEstimator(config)
        flops = estimator.estimate_mimi_decode_flops(audio_seconds=5.0)

        assert flops > 0

    def test_mimi_decode_scales_with_duration(self):
        config = ModelConfig.small()
        estimator = FLOPsEstimator(config)

        flops_5s = estimator.estimate_mimi_decode_flops(audio_seconds=5.0)
        flops_10s = estimator.estimate_mimi_decode_flops(audio_seconds=10.0)

        assert flops_10s > flops_5s

    def test_generation_flops_all_components(self):
        config = ModelConfig.small()
        estimator = FLOPsEstimator(config)
        flops = estimator.estimate_generation_flops(text_tokens=50, audio_seconds=5.0)

        assert flops["prefill"] > 0
        assert flops["generation"] > 0
        assert flops["decode"] > 0
        assert flops["total"] > 0

    def test_format_report_contains_totals(self):
        config = ModelConfig.small()
        estimator = FLOPsEstimator(config)
        report = estimator.format_report(text_tokens=50, audio_seconds=5.0)

        assert "TOTAL" in report
        assert "GFLOPs" in report


class TestMemoryEstimator:
    """Test memory estimation logic."""

    def test_model_memory_positive(self):
        config = ModelConfig.small()
        estimator = MemoryEstimator(config)
        memory = estimator.estimate_model_memory()

        assert memory["flow_lm"] > 0
        assert memory["mimi"] > 0
        assert memory["total"] > 0

    def test_model_memory_sum(self):
        config = ModelConfig.small()
        estimator = MemoryEstimator(config)
        memory = estimator.estimate_model_memory()

        expected_total = memory["flow_lm"] + memory["mimi"]
        assert memory["total"] == expected_total

    def test_kv_cache_memory_positive(self):
        config = ModelConfig.small()
        estimator = MemoryEstimator(config)
        kv_cache = estimator.estimate_kv_cache_memory(seq_len=100)

        assert kv_cache > 0

    def test_kv_cache_scales_with_seq_len(self):
        config = ModelConfig.small()
        estimator = MemoryEstimator(config)

        kv_50 = estimator.estimate_kv_cache_memory(seq_len=50)
        kv_100 = estimator.estimate_kv_cache_memory(seq_len=100)

        assert kv_100 > kv_50

    def test_activation_memory_positive(self):
        config = ModelConfig.small()
        estimator = MemoryEstimator(config)
        activations = estimator.estimate_activation_memory(batch_size=1, seq_len=100)

        assert activations > 0

    def test_total_memory_all_components(self):
        config = ModelConfig.small()
        estimator = MemoryEstimator(config)
        memory = estimator.estimate_total_memory(batch_size=1, seq_len=100)

        assert memory["model"] > 0
        assert memory["kv_cache"] > 0
        assert memory["activations"] > 0
        assert memory["total"] > 0

    def test_fits_in_memory_true(self):
        config = ModelConfig.small()
        estimator = MemoryEstimator(config)

        # Large budget should fit
        fits = estimator.fits_in_memory(memory_budget_gb=100.0, batch_size=1, seq_len=100)
        assert fits is True

    def test_fits_in_memory_false(self):
        config = ModelConfig.small()
        estimator = MemoryEstimator(config)

        # Tiny budget should not fit
        fits = estimator.fits_in_memory(memory_budget_gb=0.001, batch_size=1, seq_len=100)
        assert fits is False

    def test_max_sequence_length_reasonable(self):
        config = ModelConfig.small()
        estimator = MemoryEstimator(config)

        max_len = estimator.max_sequence_length(memory_budget_gb=10.0)

        assert max_len > 0
        assert max_len < 100000  # Should be finite

    def test_dtype_affects_memory(self):
        config = ModelConfig.small()
        estimator_fp32 = MemoryEstimator(config, dtype_bytes=4)
        estimator_fp16 = MemoryEstimator(config, dtype_bytes=2)

        memory_fp32 = estimator_fp32.estimate_model_memory()["total"]
        memory_fp16 = estimator_fp16.estimate_model_memory()["total"]

        assert memory_fp32 > memory_fp16


class TestLatencyProfiler:
    """Test latency profiling logic."""

    def test_prefill_time_positive(self):
        config = ModelConfig.small()
        profiler = LatencyProfiler(config, device_tflops=1.0)
        time = profiler.estimate_prefill_time(text_tokens=50)

        assert time > 0

    def test_per_step_time_positive(self):
        config = ModelConfig.small()
        profiler = LatencyProfiler(config, device_tflops=1.0)
        time = profiler.estimate_per_step_time()

        assert time > 0

    def test_mimi_decode_time_positive(self):
        config = ModelConfig.small()
        profiler = LatencyProfiler(config, device_tflops=1.0)
        time = profiler.estimate_mimi_decode_time(num_frames=100)

        assert time > 0

    def test_total_time_all_components(self):
        config = ModelConfig.small()
        profiler = LatencyProfiler(config, device_tflops=1.0)
        timing = profiler.estimate_total_time(text_tokens=50, audio_seconds=5.0)

        assert timing["prefill_time"] > 0
        assert timing["generation_time"] > 0
        assert timing["decode_time"] > 0
        assert timing["total_time"] > 0
        assert timing["rtf"] > 0

    def test_rtf_calculation(self):
        config = ModelConfig.small()
        profiler = LatencyProfiler(config, device_tflops=1.0)
        rtf = profiler.estimate_rtf(text_tokens=50, audio_seconds=5.0)

        assert rtf > 0

    def test_higher_tflops_reduces_time(self):
        config = ModelConfig.small()
        profiler_slow = LatencyProfiler(config, device_tflops=1.0)
        profiler_fast = LatencyProfiler(config, device_tflops=10.0)

        time_slow = profiler_slow.estimate_total_time(text_tokens=50, audio_seconds=5.0)["total_time"]
        time_fast = profiler_fast.estimate_total_time(text_tokens=50, audio_seconds=5.0)["total_time"]

        assert time_fast < time_slow

    def test_min_tflops_for_realtime_positive(self):
        config = ModelConfig.small()
        profiler = LatencyProfiler(config, device_tflops=1.0)
        min_tflops = profiler.find_min_tflops_for_realtime(text_tokens=50, audio_seconds=5.0)

        assert min_tflops > 0

    def test_min_tflops_achieves_realtime(self):
        config = ModelConfig.small()
        profiler = LatencyProfiler(config, device_tflops=1.0)
        min_tflops = profiler.find_min_tflops_for_realtime(text_tokens=50, audio_seconds=5.0)

        # Create profiler with min TFLOPs and verify RTF <= 1.0
        test_profiler = LatencyProfiler(config, device_tflops=min_tflops)
        rtf = test_profiler.estimate_rtf(text_tokens=50, audio_seconds=5.0)

        assert rtf <= 1.01  # Allow small tolerance for binary search


class TestArchitectureAnalyzer:
    """Test comprehensive architecture analysis."""

    def test_full_analysis_has_all_keys(self):
        config = ModelConfig.small()
        analyzer = ArchitectureAnalyzer(config)
        analysis = analyzer.full_analysis()

        assert "config" in analysis
        assert "parameters" in analysis
        assert "flops" in analysis
        assert "memory_bytes" in analysis
        assert "memory_gb" in analysis
        assert "timing" in analysis
        assert "min_tflops_for_realtime" in analysis

    def test_full_analysis_all_values_positive(self):
        config = ModelConfig.small()
        analyzer = ArchitectureAnalyzer(config)
        analysis = analyzer.full_analysis()

        assert analysis["parameters"]["total"] > 0
        assert analysis["flops"]["total"] > 0
        assert analysis["memory_bytes"]["total"] > 0
        assert analysis["timing"]["total_time"] > 0
        assert analysis["min_tflops_for_realtime"] > 0

    def test_compare_configs_returns_list(self):
        configs = [ModelConfig.small(), ModelConfig.medium()]
        analyzer = ArchitectureAnalyzer(configs[0])
        results = analyzer.compare_configs(configs)

        assert isinstance(results, list)
        assert len(results) == 2

    def test_compare_configs_medium_bigger_than_small(self):
        configs = [ModelConfig.small(), ModelConfig.medium()]
        analyzer = ArchitectureAnalyzer(configs[0])
        results = analyzer.compare_configs(configs)

        small_params = results[0]["parameters"]["total"]
        medium_params = results[1]["parameters"]["total"]

        assert medium_params > small_params

    def test_format_comparison_contains_model_names(self):
        configs = [ModelConfig.small(), ModelConfig.medium(), ModelConfig.large()]
        analyzer = ArchitectureAnalyzer(configs[0])
        comparison = analyzer.format_comparison(configs)

        assert "small" in comparison
        assert "medium" in comparison
        assert "large" in comparison

    def test_memory_gb_conversion(self):
        config = ModelConfig.small()
        analyzer = ArchitectureAnalyzer(config)
        analysis = analyzer.full_analysis()

        bytes_total = analysis["memory_bytes"]["total"]
        gb_total = analysis["memory_gb"]["total"]

        assert abs(bytes_total / 1e9 - gb_total) < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
