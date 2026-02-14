"""
Tests for synthesis analysis module.
"""

import pytest
from pocket_tts_enhanced.synthesis import (
    SynthesisConfig,
    TextChunkAnalyzer,
    GenerationAnalyzer,
    StreamingAnalyzer,
    VoiceConditioningAnalyzer,
    SynthesisPipeline
)


class TestSynthesisConfig:
    """Test SynthesisConfig class."""

    def test_default_config(self):
        """Test default configuration."""
        config = SynthesisConfig.default()
        assert config.temperature == 0.9
        assert config.lsd_decode_steps == 3
        assert config.noise_clamp == 3.0
        assert config.eos_threshold == -3.0
        assert config.max_tokens_per_chunk == 220
        assert config.sample_rate == 24000
        assert config.frame_rate == 12.5

    def test_high_quality_config(self):
        """Test high-quality configuration."""
        config = SynthesisConfig.high_quality()
        assert config.temperature == 0.7
        assert config.lsd_decode_steps == 5

    def test_fast_config(self):
        """Test fast configuration."""
        config = SynthesisConfig.fast()
        assert config.temperature == 1.1
        assert config.lsd_decode_steps == 1

    def test_samples_per_frame(self):
        """Test samples_per_frame calculation."""
        config = SynthesisConfig.default()
        expected = int(24000 / 12.5)
        assert config.samples_per_frame == expected
        assert config.samples_per_frame == 1920

    def test_custom_config(self):
        """Test custom configuration."""
        config = SynthesisConfig(
            temperature=0.8,
            lsd_decode_steps=4,
            sample_rate=16000
        )
        assert config.temperature == 0.8
        assert config.lsd_decode_steps == 4
        assert config.sample_rate == 16000


class TestTextChunkAnalyzer:
    """Test TextChunkAnalyzer class."""

    def test_estimate_token_count(self):
        """Test token count estimation."""
        config = SynthesisConfig.default()
        analyzer = TextChunkAnalyzer(config)

        assert analyzer.estimate_token_count("") == 1
        assert analyzer.estimate_token_count("test") == 1
        assert analyzer.estimate_token_count("this is a test") == 3
        assert analyzer.estimate_token_count("a" * 100) == 25

    def test_split_text_single_sentence(self):
        """Test splitting single sentence."""
        config = SynthesisConfig.default()
        analyzer = TextChunkAnalyzer(config)

        text = "This is a test."
        chunks = analyzer.split_text(text)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_split_text_multiple_sentences(self):
        """Test splitting multiple sentences."""
        config = SynthesisConfig.default()
        analyzer = TextChunkAnalyzer(config)

        text = "First sentence. Second sentence! Third sentence?"
        chunks = analyzer.split_text(text)
        assert len(chunks) >= 1
        assert all(chunk.strip() for chunk in chunks)

    def test_split_text_respects_max_tokens(self):
        """Test that splitting respects max_tokens_per_chunk."""
        config = SynthesisConfig(max_tokens_per_chunk=10)
        analyzer = TextChunkAnalyzer(config)

        # Create text with many sentences
        text = ". ".join([f"Sentence {i}" for i in range(20)])
        chunks = analyzer.split_text(text)

        for chunk in chunks:
            tokens = analyzer.estimate_token_count(chunk)
            assert tokens <= config.max_tokens_per_chunk * 1.5  # Allow some overflow

    def test_split_text_empty(self):
        """Test splitting empty text."""
        config = SynthesisConfig.default()
        analyzer = TextChunkAnalyzer(config)

        chunks = analyzer.split_text("")
        assert chunks == []

    def test_analyze_chunks(self):
        """Test chunk analysis."""
        config = SynthesisConfig.default()
        analyzer = TextChunkAnalyzer(config)

        text = "This is a test. Another sentence here."
        analysis = analyzer.analyze_chunks(text)

        assert 'num_chunks' in analysis
        assert 'tokens_per_chunk' in analysis
        assert 'total_tokens' in analysis
        assert 'avg_tokens_per_chunk' in analysis
        assert 'max_chunk_tokens' in analysis
        assert 'min_chunk_tokens' in analysis

        assert analysis['num_chunks'] > 0
        assert analysis['total_tokens'] > 0
        assert len(analysis['tokens_per_chunk']) == analysis['num_chunks']

    def test_estimate_audio_duration(self):
        """Test audio duration estimation."""
        config = SynthesisConfig.default()
        analyzer = TextChunkAnalyzer(config)

        text = "Short text."
        duration = analyzer.estimate_audio_duration(text)
        assert duration > 0

        longer_text = "This is a much longer text. " * 10
        longer_duration = analyzer.estimate_audio_duration(longer_text)
        assert longer_duration > duration

    def test_compare_chunk_sizes(self):
        """Test chunk size comparison."""
        config = SynthesisConfig.default()
        analyzer = TextChunkAnalyzer(config)

        text = "Test sentence. " * 20
        max_tokens_list = [50, 100, 200]
        results = analyzer.compare_chunk_sizes(text, max_tokens_list)

        assert len(results) == len(max_tokens_list)
        for i, result in enumerate(results):
            assert result['max_tokens_setting'] == max_tokens_list[i]
            assert 'num_chunks' in result
            assert 'total_tokens' in result


class TestGenerationAnalyzer:
    """Test GenerationAnalyzer class."""

    def test_estimate_max_gen_len(self):
        """Test maximum generation length estimation."""
        config = SynthesisConfig.default()
        analyzer = GenerationAnalyzer(config)

        # Small token count
        frames = analyzer.estimate_max_gen_len(10)
        assert frames > 0

        # Larger token count should give more frames
        more_frames = analyzer.estimate_max_gen_len(100)
        assert more_frames > frames

    def test_estimate_generation_steps(self):
        """Test generation steps estimation."""
        config = SynthesisConfig.default()
        analyzer = GenerationAnalyzer(config)

        text = "This is a test sentence."
        steps = analyzer.estimate_generation_steps(text)

        assert 'num_chunks' in steps
        assert 'steps_per_chunk' in steps
        assert 'total_steps' in steps
        assert 'avg_steps_per_chunk' in steps
        assert 'max_steps' in steps
        assert 'min_steps' in steps

        assert steps['total_steps'] > 0
        assert len(steps['steps_per_chunk']) == steps['num_chunks']

    def test_analyze_eos_sensitivity(self):
        """Test EOS threshold sensitivity analysis."""
        config = SynthesisConfig.default()
        analyzer = GenerationAnalyzer(config)

        text = "Test sentence for EOS analysis."
        thresholds = [-5.0, -3.0, -1.0, 0.0]
        results = analyzer.analyze_eos_sensitivity(text, thresholds)

        assert len(results) == len(thresholds)
        for result in results:
            assert 'threshold' in result
            assert 'max_frames' in result
            assert 'effective_frames' in result
            assert 'reduction_ratio' in result
            assert result['effective_frames'] <= result['max_frames']

    def test_analyze_temperature_impact(self):
        """Test temperature impact analysis."""
        config = SynthesisConfig.default()
        analyzer = GenerationAnalyzer(config)

        temperatures = [0.5, 0.7, 0.9, 1.1, 1.5]
        results = analyzer.analyze_temperature_impact(temperatures)

        assert len(results) == len(temperatures)
        for result in results:
            assert 'temperature' in result
            assert 'effective_noise_std' in result
            assert 'quality' in result
            assert 'diversity' in result
            assert result['effective_noise_std'] > 0

    def test_analyze_lsd_steps(self):
        """Test LSD steps analysis."""
        config = SynthesisConfig.default()
        analyzer = GenerationAnalyzer(config)

        steps_list = [1, 3, 5, 10]
        results = analyzer.analyze_lsd_steps(steps_list)

        assert len(results) == len(steps_list)
        for result in results:
            assert 'lsd_steps' in result
            assert 'quality_factor' in result
            assert 'relative_cost' in result
            assert 'cost_per_quality' in result
            assert result['quality_factor'] > 0

    def test_noise_distribution_stats_with_clamp(self):
        """Test noise distribution stats with clamp."""
        config = SynthesisConfig.default()
        analyzer = GenerationAnalyzer(config)

        stats = analyzer.noise_distribution_stats(0.9, 3.0)
        assert stats['temperature'] == 0.9
        assert stats['noise_clamp'] == 3.0
        assert stats['expected_std'] > 0
        assert stats['truncation_ratio'] >= 0

    def test_noise_distribution_stats_unbounded(self):
        """Test noise distribution stats without clamp."""
        config = SynthesisConfig.default()
        analyzer = GenerationAnalyzer(config)

        stats = analyzer.noise_distribution_stats(0.9, None)
        assert stats['temperature'] == 0.9
        assert stats['noise_clamp'] is None
        assert stats['effective_range'] == 'unbounded'
        assert stats['truncation_ratio'] == 0.0


class TestStreamingAnalyzer:
    """Test StreamingAnalyzer class."""

    def test_estimate_chunk_duration(self):
        """Test chunk duration estimation."""
        config = SynthesisConfig.default()
        analyzer = StreamingAnalyzer(config)

        duration = analyzer.estimate_chunk_duration()
        assert duration > 0
        # Should be samples_per_frame / sample_rate
        expected = config.samples_per_frame / config.sample_rate
        assert abs(duration - expected) < 0.001

    def test_estimate_buffer_requirements(self):
        """Test buffer requirements estimation."""
        config = SynthesisConfig.default()
        analyzer = StreamingAnalyzer(config)

        result = analyzer.estimate_buffer_requirements(100.0)
        assert result['target_latency_ms'] == 100.0
        assert result['min_buffer_frames'] > 0
        assert result['buffer_memory_bytes'] > 0
        assert result['chunk_duration_ms'] > 0

    def test_estimate_streaming_latency(self):
        """Test streaming latency estimation."""
        config = SynthesisConfig.default()
        analyzer = StreamingAnalyzer(config)

        result = analyzer.estimate_streaming_latency(100, 50.0, 25.0)
        assert result['num_frames'] > 0
        assert result['first_chunk_latency_ms'] > 0
        assert result['avg_chunk_interval_ms'] > 0
        assert 0 <= result['pipeline_efficiency'] <= 1

    def test_compare_streaming_vs_batch(self):
        """Test streaming vs batch comparison."""
        config = SynthesisConfig.default()
        analyzer = StreamingAnalyzer(config)

        result = analyzer.compare_streaming_vs_batch(100, 50.0)
        assert result['num_frames'] > 0
        assert result['streaming_first_audio_ms'] > 0
        assert result['batch_total_ms'] > 0
        assert result['latency_improvement_ratio'] > 0

    def test_optimal_chunk_size(self):
        """Test optimal chunk size recommendation."""
        config = SynthesisConfig.default()
        analyzer = StreamingAnalyzer(config)

        text = "This is a test sentence for chunk size optimization."
        result = analyzer.optimal_chunk_size(text, 200.0)

        assert result['target_latency_ms'] == 200.0
        assert result['recommended_max_tokens'] >= 50
        assert result['recommended_max_tokens'] <= 500
        assert result['num_chunks'] > 0


class TestVoiceConditioningAnalyzer:
    """Test VoiceConditioningAnalyzer class."""

    def test_estimate_conditioning_cost(self):
        """Test conditioning cost estimation."""
        config = SynthesisConfig.default()
        analyzer = VoiceConditioningAnalyzer(config)

        result = analyzer.estimate_conditioning_cost(10.0)
        assert result['audio_seconds'] == 10.0
        assert result['num_frames'] > 0
        assert result['encoding_flops_estimate'] > 0
        assert result['kv_cache_overhead_bytes'] > 0
        assert result['memory_for_conditioning_bytes'] > 0

    def test_analyze_prompt_length_impact(self):
        """Test prompt length impact analysis."""
        config = SynthesisConfig.default()
        analyzer = VoiceConditioningAnalyzer(config)

        durations = [2.0, 5.0, 10.0, 20.0, 40.0]
        results = analyzer.analyze_prompt_length_impact(durations)

        assert len(results) == len(durations)
        for result in results:
            assert 'duration_seconds' in result
            assert 'num_frames' in result
            assert 'quality_note' in result
            assert 'encoding_flops' in result
            assert 'memory_bytes' in result

    def test_compare_voice_sources(self):
        """Test voice source comparison."""
        config = SynthesisConfig.default()
        analyzer = VoiceConditioningAnalyzer(config)

        results = analyzer.compare_voice_sources()
        assert len(results) == 3

        source_types = [r['source_type'] for r in results]
        assert 'predefined_voices' in source_types
        assert 'custom_audio' in source_types
        assert 'safetensors_cache' in source_types

    def test_estimate_cache_savings(self):
        """Test cache savings estimation."""
        config = SynthesisConfig.default()
        analyzer = VoiceConditioningAnalyzer(config)

        result = analyzer.estimate_cache_savings(5, 10.0)
        assert result['num_voices'] == 5
        assert result['avg_prompt_seconds'] == 10.0
        assert result['safetensors_size'] > 0
        assert result['audio_processing_time_saved_ms'] > 0
        assert result['cache_memory_total'] > 0


class TestSynthesisPipeline:
    """Test SynthesisPipeline class."""

    def test_initialization(self):
        """Test pipeline initialization."""
        config = SynthesisConfig.default()
        pipeline = SynthesisPipeline(config)

        assert pipeline.config == config
        assert isinstance(pipeline.text_analyzer, TextChunkAnalyzer)
        assert isinstance(pipeline.gen_analyzer, GenerationAnalyzer)
        assert isinstance(pipeline.stream_analyzer, StreamingAnalyzer)
        assert isinstance(pipeline.voice_analyzer, VoiceConditioningAnalyzer)

    def test_full_analysis(self):
        """Test full analysis pipeline."""
        config = SynthesisConfig.default()
        pipeline = SynthesisPipeline(config)

        text = "This is a test sentence for full analysis."
        result = pipeline.full_analysis(text)

        assert 'config' in result
        assert 'text_analysis' in result
        assert 'estimated_audio_duration_seconds' in result
        assert 'generation_steps' in result
        assert 'streaming_latency' in result
        assert 'streaming_vs_batch' in result
        assert 'voice_conditioning_cost' in result

    def test_recommend_config_quality(self):
        """Test config recommendation for quality priority."""
        config = SynthesisConfig.default()
        pipeline = SynthesisPipeline(config)

        text = "Test text for quality recommendation."
        result = pipeline.recommend_config(text, priority="quality")

        assert result['priority'] == "quality"
        assert result['config'].temperature == 0.7
        assert result['config'].lsd_decode_steps == 5
        assert 'rationale' in result
        assert 'chunk_note' in result

    def test_recommend_config_speed(self):
        """Test config recommendation for speed priority."""
        config = SynthesisConfig.default()
        pipeline = SynthesisPipeline(config)

        text = "Test text for speed recommendation."
        result = pipeline.recommend_config(text, priority="speed")

        assert result['priority'] == "speed"
        assert result['config'].temperature == 1.1
        assert result['config'].lsd_decode_steps == 1

    def test_recommend_config_balanced(self):
        """Test config recommendation for balanced priority."""
        config = SynthesisConfig.default()
        pipeline = SynthesisPipeline(config)

        text = "Test text for balanced recommendation."
        result = pipeline.recommend_config(text, priority="balanced")

        assert result['priority'] == "balanced"
        assert result['config'].temperature == 0.9
        assert result['config'].lsd_decode_steps == 3

    def test_recommend_config_adapts_to_text_length(self):
        """Test that config recommendation adapts to text length."""
        config = SynthesisConfig.default()
        pipeline = SynthesisPipeline(config)

        short_text = "Short."
        short_result = pipeline.recommend_config(short_text)

        long_text = "This is a very long text. " * 100
        long_result = pipeline.recommend_config(long_text)

        # Longer text should get smaller chunks
        assert long_result['config'].max_tokens_per_chunk <= short_result['config'].max_tokens_per_chunk

    def test_format_report(self):
        """Test report formatting."""
        config = SynthesisConfig.default()
        pipeline = SynthesisPipeline(config)

        text = "This is a test sentence for report generation."
        report = pipeline.format_report(text)

        assert isinstance(report, str)
        assert len(report) > 0
        assert "Synthesis Analysis Report" in report
        assert "Configuration:" in report
        assert "Text Analysis:" in report
        assert "Generation Steps:" in report
        assert "Streaming Latency:" in report

    def test_full_analysis_with_custom_params(self):
        """Test full analysis with custom parameters."""
        config = SynthesisConfig.default()
        pipeline = SynthesisPipeline(config)

        text = "Custom parameter test."
        result = pipeline.full_analysis(
            text,
            voice_duration=15.0,
            device_step_ms=30.0
        )

        assert result['voice_conditioning_cost']['audio_seconds'] == 15.0
