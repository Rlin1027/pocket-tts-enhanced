"""
Synthesis analysis module for pocket-tts-enhanced.

Provides utilities for analyzing text-to-speech synthesis parameters, generation
costs, streaming latency, and voice conditioning overhead.
"""

from dataclasses import dataclass
import math
import re
from typing import Optional


@dataclass
class SynthesisConfig:
    """Configuration for TTS synthesis analysis."""

    temperature: float = 0.9
    lsd_decode_steps: int = 3
    noise_clamp: float = 3.0
    eos_threshold: float = -3.0
    max_tokens_per_chunk: int = 220
    sample_rate: int = 24000
    frame_rate: float = 12.5
    tokens_per_second_estimate: float = 3.0
    gen_seconds_padding: float = 2.0

    @property
    def samples_per_frame(self) -> int:
        """Calculate samples per frame."""
        return int(self.sample_rate / self.frame_rate)

    @classmethod
    def default(cls) -> 'SynthesisConfig':
        """Create default configuration."""
        return cls()

    @classmethod
    def high_quality(cls) -> 'SynthesisConfig':
        """Create high-quality configuration (lower temp, more LSD steps)."""
        return cls(temperature=0.7, lsd_decode_steps=5)

    @classmethod
    def fast(cls) -> 'SynthesisConfig':
        """Create fast configuration (higher temp, fewer LSD steps)."""
        return cls(temperature=1.1, lsd_decode_steps=1)


class TextChunkAnalyzer:
    """Analyze text chunking for TTS synthesis."""

    def __init__(self, config: SynthesisConfig):
        self.config = config

    def estimate_token_count(self, text: str) -> int:
        """
        Rough estimate of token count (~1 token per 4 chars for English).

        Args:
            text: Input text

        Returns:
            Estimated token count
        """
        return max(1, len(text) // 4)

    def split_text(self, text: str) -> list[str]:
        """
        Split text by sentence boundaries respecting max_tokens_per_chunk.

        Args:
            text: Input text

        Returns:
            List of text chunks
        """
        # Split by sentence boundaries
        sentence_pattern = r'([.!?]\.\.\.?|[.!?])\s+'
        sentences = re.split(sentence_pattern, text)

        # Recombine sentences with their punctuation
        cleaned = []
        i = 0
        while i < len(sentences):
            if sentences[i].strip():
                if i + 1 < len(sentences) and re.match(r'[.!?]', sentences[i + 1]):
                    cleaned.append(sentences[i] + sentences[i + 1])
                    i += 2
                else:
                    cleaned.append(sentences[i])
                    i += 1
            else:
                i += 1

        if not cleaned:
            return [text] if text.strip() else []

        # Group sentences into chunks
        chunks = []
        current_chunk = []
        current_tokens = 0

        for sentence in cleaned:
            sentence_tokens = self.estimate_token_count(sentence)

            if current_tokens + sentence_tokens > self.config.max_tokens_per_chunk and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_tokens = sentence_tokens
            else:
                current_chunk.append(sentence)
                current_tokens += sentence_tokens

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks if chunks else [text]

    def analyze_chunks(self, text: str) -> dict:
        """
        Analyze chunking statistics.

        Args:
            text: Input text

        Returns:
            Dictionary with chunking analysis
        """
        chunks = self.split_text(text)
        tokens_per_chunk = [self.estimate_token_count(chunk) for chunk in chunks]

        return {
            'num_chunks': len(chunks),
            'tokens_per_chunk': tokens_per_chunk,
            'total_tokens': sum(tokens_per_chunk),
            'avg_tokens_per_chunk': sum(tokens_per_chunk) / len(tokens_per_chunk) if tokens_per_chunk else 0,
            'max_chunk_tokens': max(tokens_per_chunk) if tokens_per_chunk else 0,
            'min_chunk_tokens': min(tokens_per_chunk) if tokens_per_chunk else 0
        }

    def estimate_audio_duration(self, text: str) -> float:
        """
        Estimate total audio duration in seconds.

        Args:
            text: Input text

        Returns:
            Estimated duration in seconds
        """
        chunks = self.split_text(text)
        total_seconds = 0.0

        for chunk in chunks:
            tokens = self.estimate_token_count(chunk)
            chunk_seconds = tokens / self.config.tokens_per_second_estimate + self.config.gen_seconds_padding
            total_seconds += chunk_seconds

        return total_seconds

    def compare_chunk_sizes(self, text: str, max_tokens_list: list[int]) -> list[dict]:
        """
        Compare chunking analysis for different max_tokens settings.

        Args:
            text: Input text
            max_tokens_list: List of max_tokens values to test

        Returns:
            List of analysis dictionaries
        """
        results = []
        original_max = self.config.max_tokens_per_chunk

        for max_tokens in max_tokens_list:
            self.config.max_tokens_per_chunk = max_tokens
            analysis = self.analyze_chunks(text)
            analysis['max_tokens_setting'] = max_tokens
            results.append(analysis)

        self.config.max_tokens_per_chunk = original_max
        return results


class GenerationAnalyzer:
    """Analyze generation parameters and costs."""

    def __init__(self, config: SynthesisConfig):
        self.config = config

    def estimate_max_gen_len(self, token_count: int) -> int:
        """
        Estimate maximum generation length in frames.

        Args:
            token_count: Number of tokens

        Returns:
            Maximum generation frames
        """
        return math.ceil(
            (token_count / self.config.tokens_per_second_estimate + self.config.gen_seconds_padding)
            * self.config.frame_rate
        )

    def estimate_generation_steps(self, text: str) -> dict:
        """
        Estimate generation steps per chunk.

        Args:
            text: Input text

        Returns:
            Dictionary with step estimates
        """
        analyzer = TextChunkAnalyzer(self.config)
        chunks = analyzer.split_text(text)

        steps_per_chunk = []
        for chunk in chunks:
            tokens = analyzer.estimate_token_count(chunk)
            frames = self.estimate_max_gen_len(tokens)
            steps_per_chunk.append(frames)

        return {
            'num_chunks': len(chunks),
            'steps_per_chunk': steps_per_chunk,
            'total_steps': sum(steps_per_chunk),
            'avg_steps_per_chunk': sum(steps_per_chunk) / len(steps_per_chunk) if steps_per_chunk else 0,
            'max_steps': max(steps_per_chunk) if steps_per_chunk else 0,
            'min_steps': min(steps_per_chunk) if steps_per_chunk else 0
        }

    def analyze_eos_sensitivity(self, text: str, thresholds: list[float]) -> list[dict]:
        """
        Analyze effective generation length for different EOS thresholds.

        Args:
            text: Input text
            thresholds: List of EOS threshold values

        Returns:
            List of analysis dictionaries
        """
        analyzer = TextChunkAnalyzer(self.config)
        total_tokens = analyzer.estimate_token_count(text)
        max_frames = self.estimate_max_gen_len(total_tokens)

        results = []
        for threshold in thresholds:
            # Lower threshold = easier to trigger EOS = fewer frames
            # Heuristic: effective_ratio = sigmoid-like based on threshold
            if threshold >= 0:
                effective_ratio = 0.5
            else:
                effective_ratio = min(1.0, 0.5 + abs(threshold) * 0.1)

            effective_frames = int(max_frames * effective_ratio)

            results.append({
                'threshold': threshold,
                'max_frames': max_frames,
                'effective_frames': effective_frames,
                'reduction_ratio': effective_frames / max_frames if max_frames > 0 else 0,
                'note': 'Lower threshold = earlier EOS = fewer frames'
            })

        return results

    def analyze_temperature_impact(self, temperatures: list[float]) -> list[dict]:
        """
        Analyze diversity vs quality tradeoff for different temperatures.

        Args:
            temperatures: List of temperature values

        Returns:
            List of analysis dictionaries
        """
        results = []
        for temp in temperatures:
            effective_std = math.sqrt(temp)

            if temp < 0.5:
                quality = 'very_high'
                diversity = 'very_low'
            elif temp < 0.8:
                quality = 'high'
                diversity = 'low'
            elif temp < 1.0:
                quality = 'good'
                diversity = 'moderate'
            elif temp < 1.2:
                quality = 'moderate'
                diversity = 'high'
            else:
                quality = 'low'
                diversity = 'very_high'

            results.append({
                'temperature': temp,
                'effective_noise_std': effective_std,
                'quality': quality,
                'diversity': diversity
            })

        return results

    def analyze_lsd_steps(self, steps_list: list[int]) -> list[dict]:
        """
        Analyze quality vs computation cost for different LSD step counts.

        Args:
            steps_list: List of LSD step counts

        Returns:
            List of analysis dictionaries
        """
        results = []
        for steps in steps_list:
            # Quality factor increases with steps (diminishing returns)
            quality_factor = min(1.0, 0.5 + 0.1 * steps)
            # Computation cost is linear
            relative_cost = steps

            results.append({
                'lsd_steps': steps,
                'quality_factor': quality_factor,
                'relative_cost': relative_cost,
                'cost_per_quality': relative_cost / quality_factor if quality_factor > 0 else float('inf')
            })

        return results

    def noise_distribution_stats(self, temp: float, noise_clamp: Optional[float]) -> dict:
        """
        Analyze noise distribution statistics.

        Args:
            temp: Temperature
            noise_clamp: Noise clamp value (or None for unbounded)

        Returns:
            Dictionary with noise statistics
        """
        expected_std = math.sqrt(temp)

        if noise_clamp is None:
            effective_range = 'unbounded'
            truncation_ratio = 0.0
        else:
            effective_range = f'[{-noise_clamp:.1f}, {noise_clamp:.1f}]'
            # Approximate truncation ratio (values beyond clamp)
            # For normal distribution, ~99.7% within 3 sigma
            sigma_ratio = noise_clamp / expected_std if expected_std > 0 else float('inf')
            if sigma_ratio >= 3:
                truncation_ratio = 0.003
            elif sigma_ratio >= 2:
                truncation_ratio = 0.05
            else:
                truncation_ratio = 0.2

        return {
            'temperature': temp,
            'expected_std': expected_std,
            'noise_clamp': noise_clamp,
            'effective_range': effective_range,
            'truncation_ratio': truncation_ratio
        }


class StreamingAnalyzer:
    """Analyze streaming synthesis latency and buffer requirements."""

    def __init__(self, config: SynthesisConfig):
        self.config = config

    def estimate_chunk_duration(self) -> float:
        """
        Estimate duration of one audio frame in seconds.

        Returns:
            Frame duration in seconds
        """
        return self.config.samples_per_frame / self.config.sample_rate

    def estimate_buffer_requirements(self, target_latency_ms: float) -> dict:
        """
        Estimate buffer requirements for target latency.

        Args:
            target_latency_ms: Target latency in milliseconds

        Returns:
            Dictionary with buffer requirements
        """
        chunk_duration_ms = self.estimate_chunk_duration() * 1000
        min_buffer_frames = math.ceil(target_latency_ms / chunk_duration_ms)

        # Assume 2 bytes per sample (int16)
        bytes_per_frame = self.config.samples_per_frame * 2
        buffer_memory_bytes = bytes_per_frame * min_buffer_frames

        prebuffer_time_ms = min_buffer_frames * chunk_duration_ms

        return {
            'target_latency_ms': target_latency_ms,
            'chunk_duration_ms': chunk_duration_ms,
            'min_buffer_frames': min_buffer_frames,
            'buffer_memory_bytes': buffer_memory_bytes,
            'prebuffer_time_ms': prebuffer_time_ms
        }

    def estimate_streaming_latency(
        self,
        text_tokens: int,
        generation_step_ms: float,
        decode_step_ms: float
    ) -> dict:
        """
        Estimate streaming latency components.

        Args:
            text_tokens: Number of text tokens
            generation_step_ms: Time per generation step in milliseconds
            decode_step_ms: Time per decode step in milliseconds

        Returns:
            Dictionary with latency estimates
        """
        num_frames = GenerationAnalyzer(self.config).estimate_max_gen_len(text_tokens)

        # First chunk latency: 1 generation step + 1 decode step
        first_chunk_latency = generation_step_ms + decode_step_ms

        # Average chunk interval (overlapped generation and decode)
        avg_chunk_interval = max(generation_step_ms, decode_step_ms)

        # Pipeline efficiency: how much overlap we achieve
        if generation_step_ms > 0 and decode_step_ms > 0:
            pipeline_efficiency = min(generation_step_ms, decode_step_ms) / max(generation_step_ms, decode_step_ms)
        else:
            pipeline_efficiency = 0.0

        return {
            'num_frames': num_frames,
            'first_chunk_latency_ms': first_chunk_latency,
            'avg_chunk_interval_ms': avg_chunk_interval,
            'pipeline_efficiency': pipeline_efficiency,
            'total_streaming_time_ms': first_chunk_latency + (num_frames - 1) * avg_chunk_interval
        }

    def compare_streaming_vs_batch(
        self,
        text_tokens: int,
        generation_step_ms: float
    ) -> dict:
        """
        Compare streaming vs batch processing latency.

        Args:
            text_tokens: Number of text tokens
            generation_step_ms: Time per generation step in milliseconds

        Returns:
            Dictionary with comparison
        """
        num_frames = GenerationAnalyzer(self.config).estimate_max_gen_len(text_tokens)

        # Streaming: first audio after 1 gen step + 1 decode step
        # Assume decode is ~0.5x generation time
        decode_step_ms = generation_step_ms * 0.5
        streaming_first_audio_ms = generation_step_ms + decode_step_ms

        # Batch: all generation + all decode
        batch_total_ms = num_frames * (generation_step_ms + decode_step_ms)

        latency_improvement_ratio = batch_total_ms / streaming_first_audio_ms if streaming_first_audio_ms > 0 else 0

        return {
            'num_frames': num_frames,
            'streaming_first_audio_ms': streaming_first_audio_ms,
            'batch_total_ms': batch_total_ms,
            'latency_improvement_ratio': latency_improvement_ratio
        }

    def optimal_chunk_size(self, text: str, target_latency_ms: float) -> dict:
        """
        Recommend optimal max_tokens_per_chunk for target latency.

        Args:
            text: Input text
            target_latency_ms: Target latency in milliseconds

        Returns:
            Dictionary with recommendation
        """
        # Target latency in seconds
        target_latency_s = target_latency_ms / 1000.0

        # Estimate tokens that can be generated in target time
        # Assume generation is dominant (frame_rate frames per second)
        frames_in_target = target_latency_s * self.config.frame_rate

        # Convert frames to tokens
        tokens_in_target = int(
            (frames_in_target / self.config.frame_rate - self.config.gen_seconds_padding)
            * self.config.tokens_per_second_estimate
        )

        recommended_max_tokens = max(50, min(500, tokens_in_target))

        # Analyze with recommended setting
        original_max = self.config.max_tokens_per_chunk
        self.config.max_tokens_per_chunk = recommended_max_tokens

        analyzer = TextChunkAnalyzer(self.config)
        analysis = analyzer.analyze_chunks(text)

        self.config.max_tokens_per_chunk = original_max

        return {
            'target_latency_ms': target_latency_ms,
            'recommended_max_tokens': recommended_max_tokens,
            'num_chunks': analysis['num_chunks'],
            'avg_tokens_per_chunk': analysis['avg_tokens_per_chunk']
        }


class VoiceConditioningAnalyzer:
    """Analyze voice conditioning costs and cache optimization."""

    def __init__(self, config: SynthesisConfig):
        self.config = config

    def estimate_conditioning_cost(self, audio_seconds: float) -> dict:
        """
        Estimate computational cost of voice conditioning.

        Args:
            audio_seconds: Duration of conditioning audio in seconds

        Returns:
            Dictionary with cost estimates
        """
        num_frames = int(audio_seconds * self.config.frame_rate)

        # Rough FLOPS estimate for Mimi encoding
        # Assume ~100M FLOPs per frame (encoder + speaker projection)
        encoding_flops_estimate = num_frames * 100_000_000

        # KV cache overhead (transformer attention cache)
        # Assume ~1KB per frame for conditioning
        kv_cache_overhead_bytes = num_frames * 1024

        # Memory for conditioning embeddings
        # Assume 512-dim embedding per frame, 4 bytes per float
        memory_for_conditioning_bytes = num_frames * 512 * 4

        return {
            'audio_seconds': audio_seconds,
            'num_frames': num_frames,
            'encoding_flops_estimate': encoding_flops_estimate,
            'kv_cache_overhead_bytes': kv_cache_overhead_bytes,
            'memory_for_conditioning_bytes': memory_for_conditioning_bytes
        }

    def analyze_prompt_length_impact(self, durations: list[float]) -> list[dict]:
        """
        Analyze impact of different prompt lengths.

        Args:
            durations: List of prompt durations in seconds

        Returns:
            List of analysis dictionaries
        """
        results = []
        for duration in durations:
            cost = self.estimate_conditioning_cost(duration)

            if duration < 3.0:
                quality_note = 'too_short_insufficient_speaker_info'
            elif duration <= 5.0:
                quality_note = 'minimal_adequate'
            elif duration <= 15.0:
                quality_note = 'optimal_range'
            elif duration <= 30.0:
                quality_note = 'good_but_diminishing_returns'
            else:
                quality_note = 'excessive_marginal_quality_gain'

            results.append({
                'duration_seconds': duration,
                'num_frames': cost['num_frames'],
                'quality_note': quality_note,
                'encoding_flops': cost['encoding_flops_estimate'],
                'memory_bytes': cost['memory_for_conditioning_bytes']
            })

        return results

    def compare_voice_sources(self) -> list[dict]:
        """
        Compare different voice source types.

        Returns:
            List of comparison dictionaries
        """
        return [
            {
                'source_type': 'predefined_voices',
                'speed': 'fastest',
                'flexibility': 'low',
                'quality': 'consistent',
                'note': 'Pre-cached embeddings, instant loading'
            },
            {
                'source_type': 'custom_audio',
                'speed': 'slow',
                'flexibility': 'highest',
                'quality': 'variable',
                'note': 'Requires real-time Mimi encoding on each use'
            },
            {
                'source_type': 'safetensors_cache',
                'speed': 'fast',
                'flexibility': 'medium',
                'quality': 'consistent',
                'note': 'One-time encoding cost, then fast reuse'
            }
        ]

    def estimate_cache_savings(self, num_voices: int, avg_prompt_seconds: float) -> dict:
        """
        Estimate savings from caching voice prompts.

        Args:
            num_voices: Number of voices to cache
            avg_prompt_seconds: Average prompt duration in seconds

        Returns:
            Dictionary with cache savings
        """
        cost_per_voice = self.estimate_conditioning_cost(avg_prompt_seconds)

        # Each voice embedding: num_frames * 512 dims * 4 bytes
        embedding_size_bytes = cost_per_voice['num_frames'] * 512 * 4

        # Safetensors overhead ~10%
        safetensors_size = int(embedding_size_bytes * 1.1 * num_voices)

        # Time saved: encoding time per voice
        # Assume ~10ms per frame for encoding
        encoding_time_per_voice_ms = cost_per_voice['num_frames'] * 10
        audio_processing_time_saved = encoding_time_per_voice_ms * num_voices

        cache_memory_total = safetensors_size

        return {
            'num_voices': num_voices,
            'avg_prompt_seconds': avg_prompt_seconds,
            'safetensors_size': safetensors_size,
            'audio_processing_time_saved_ms': audio_processing_time_saved,
            'cache_memory_total': cache_memory_total
        }


class SynthesisPipeline:
    """Unified synthesis analysis pipeline."""

    def __init__(self, config: SynthesisConfig):
        self.config = config
        self.text_analyzer = TextChunkAnalyzer(config)
        self.gen_analyzer = GenerationAnalyzer(config)
        self.stream_analyzer = StreamingAnalyzer(config)
        self.voice_analyzer = VoiceConditioningAnalyzer(config)

    def full_analysis(
        self,
        text: str,
        voice_duration: float = 10.0,
        device_step_ms: float = 50.0
    ) -> dict:
        """
        Perform combined analysis of all synthesis aspects.

        Args:
            text: Input text
            voice_duration: Voice prompt duration in seconds
            device_step_ms: Device computation time per step in milliseconds

        Returns:
            Dictionary with complete analysis
        """
        chunk_analysis = self.text_analyzer.analyze_chunks(text)
        audio_duration = self.text_analyzer.estimate_audio_duration(text)
        gen_steps = self.gen_analyzer.estimate_generation_steps(text)

        total_tokens = chunk_analysis['total_tokens']
        streaming_latency = self.stream_analyzer.estimate_streaming_latency(
            total_tokens, device_step_ms, device_step_ms * 0.5
        )
        streaming_vs_batch = self.stream_analyzer.compare_streaming_vs_batch(
            total_tokens, device_step_ms
        )

        voice_cost = self.voice_analyzer.estimate_conditioning_cost(voice_duration)

        return {
            'config': {
                'temperature': self.config.temperature,
                'lsd_decode_steps': self.config.lsd_decode_steps,
                'max_tokens_per_chunk': self.config.max_tokens_per_chunk
            },
            'text_analysis': chunk_analysis,
            'estimated_audio_duration_seconds': audio_duration,
            'generation_steps': gen_steps,
            'streaming_latency': streaming_latency,
            'streaming_vs_batch': streaming_vs_batch,
            'voice_conditioning_cost': voice_cost
        }

    def recommend_config(self, text: str, priority: str = "balanced") -> dict:
        """
        Recommend optimal configuration based on priority.

        Args:
            text: Input text
            priority: Priority mode ("quality", "speed", "balanced")

        Returns:
            Dictionary with recommended config and rationale
        """
        if priority == "quality":
            config = SynthesisConfig.high_quality()
            rationale = "Lower temperature (0.7) for stability, more LSD steps (5) for quality"
        elif priority == "speed":
            config = SynthesisConfig.fast()
            rationale = "Higher temperature (1.1) for faster sampling, fewer LSD steps (1)"
        else:
            config = SynthesisConfig.default()
            rationale = "Balanced temperature (0.9) and LSD steps (3) for good quality/speed"

        # Adjust chunk size based on text length
        analyzer = TextChunkAnalyzer(config)
        total_tokens = analyzer.estimate_token_count(text)

        if total_tokens < 100:
            config.max_tokens_per_chunk = 220
            chunk_note = "Small text: standard chunk size"
        elif total_tokens < 500:
            config.max_tokens_per_chunk = 180
            chunk_note = "Medium text: slightly smaller chunks for better streaming"
        else:
            config.max_tokens_per_chunk = 150
            chunk_note = "Large text: smaller chunks for lower latency"

        return {
            'priority': priority,
            'config': config,
            'rationale': rationale,
            'chunk_note': chunk_note
        }

    def format_report(self, text: str) -> str:
        """
        Generate human-readable analysis report.

        Args:
            text: Input text

        Returns:
            Formatted report string
        """
        analysis = self.full_analysis(text)

        report_lines = [
            "=== Synthesis Analysis Report ===",
            "",
            f"Configuration:",
            f"  Temperature: {analysis['config']['temperature']}",
            f"  LSD Steps: {analysis['config']['lsd_decode_steps']}",
            f"  Max Tokens/Chunk: {analysis['config']['max_tokens_per_chunk']}",
            "",
            f"Text Analysis:",
            f"  Total Tokens: {analysis['text_analysis']['total_tokens']}",
            f"  Number of Chunks: {analysis['text_analysis']['num_chunks']}",
            f"  Avg Tokens/Chunk: {analysis['text_analysis']['avg_tokens_per_chunk']:.1f}",
            f"  Estimated Duration: {analysis['estimated_audio_duration_seconds']:.1f}s",
            "",
            f"Generation Steps:",
            f"  Total Steps: {analysis['generation_steps']['total_steps']}",
            f"  Avg Steps/Chunk: {analysis['generation_steps']['avg_steps_per_chunk']:.1f}",
            "",
            f"Streaming Latency:",
            f"  First Audio: {analysis['streaming_latency']['first_chunk_latency_ms']:.1f}ms",
            f"  Chunk Interval: {analysis['streaming_latency']['avg_chunk_interval_ms']:.1f}ms",
            f"  vs Batch: {analysis['streaming_vs_batch']['latency_improvement_ratio']:.1f}x faster",
            "",
            f"Voice Conditioning:",
            f"  Frames: {analysis['voice_conditioning_cost']['num_frames']}",
            f"  Memory: {analysis['voice_conditioning_cost']['memory_for_conditioning_bytes'] / 1024:.1f} KB",
            ""
        ]

        return '\n'.join(report_lines)
