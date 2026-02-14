"""
Benchmark module for Pocket-TTS Enhanced.

Provides performance estimation, memory planning, and hardware comparison tools
for Pocket-TTS models across different CPU/GPU platforms.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class HardwareProfile:
    """Hardware specification profile for performance estimation."""

    name: str
    compute_tflops: float
    memory_bandwidth_gb_s: float
    memory_gb: float
    num_cores: int
    is_gpu: bool = False

    @classmethod
    def apple_m1(cls) -> 'HardwareProfile':
        return cls("Apple M1", 3.2, 68.25, 8.0, 8, False)

    @classmethod
    def apple_m2(cls) -> 'HardwareProfile':
        return cls("Apple M2", 3.6, 100.0, 8.0, 8, False)

    @classmethod
    def apple_m3(cls) -> 'HardwareProfile':
        return cls("Apple M3", 4.1, 100.0, 8.0, 8, False)

    @classmethod
    def apple_m4(cls) -> 'HardwareProfile':
        return cls("Apple M4", 4.6, 120.0, 16.0, 10, False)

    @classmethod
    def intel_i7_13700(cls) -> 'HardwareProfile':
        return cls("Intel i7-13700", 1.2, 89.6, 32.0, 16, False)

    @classmethod
    def amd_ryzen_9_7950x(cls) -> 'HardwareProfile':
        return cls("AMD Ryzen 9 7950X", 1.5, 83.2, 32.0, 16, False)

    @classmethod
    def raspberry_pi_5(cls) -> 'HardwareProfile':
        return cls("Raspberry Pi 5", 0.1, 34.0, 4.0, 4, False)

    @classmethod
    def nvidia_rtx_4090(cls) -> 'HardwareProfile':
        return cls("NVIDIA RTX 4090", 82.6, 1008.0, 24.0, 16384, True)


class PerformanceEstimator:
    """Estimates performance metrics for Pocket-TTS on different hardware."""

    def __init__(self, model_params: int, num_layers: int, d_model: int,
                 ldim: int, frame_rate: float = 12.5):
        self.model_params = model_params
        self.num_layers = num_layers
        self.d_model = d_model
        self.ldim = ldim
        self.frame_rate = frame_rate

    def estimate_prefill_throughput(self, hardware: HardwareProfile) -> float:
        """Estimate tokens/second for text prompt processing."""
        # Prefill is typically compute-bound
        # Estimate: ~2 * model_params FLOPs per token
        flops_per_token = 2 * self.model_params

        # Available compute (TFLOPS -> FLOPS)
        available_flops = hardware.compute_tflops * 1e12

        # Efficiency factor (CPU ~10-20%, GPU ~40-60%)
        efficiency = 0.5 if hardware.is_gpu else 0.15

        tokens_per_sec = (available_flops * efficiency) / flops_per_token
        return tokens_per_sec

    def estimate_generation_throughput(self, hardware: HardwareProfile) -> float:
        """Estimate latent frames/second for autoregressive generation."""
        # Generation is autoregressive, bounded by single-step latency
        # Each step: FlowLM forward pass + flow network
        # Estimate: ~1.5 * model_params FLOPs per frame
        flops_per_frame = 1.5 * self.model_params

        available_flops = hardware.compute_tflops * 1e12
        efficiency = 0.4 if hardware.is_gpu else 0.12

        frames_per_sec = (available_flops * efficiency) / flops_per_frame
        return frames_per_sec

    def estimate_decode_throughput(self, hardware: HardwareProfile) -> float:
        """Estimate audio frames/second for Mimi decoding."""
        # Mimi decoder: SEANet + transformer
        # Typically lighter than FlowLM, but still significant
        # Estimate: ~0.3 * model_params FLOPs per audio frame
        decoder_params = int(self.model_params * 0.15)  # Decoder ~15% of total
        flops_per_frame = 2 * decoder_params

        available_flops = hardware.compute_tflops * 1e12
        efficiency = 0.45 if hardware.is_gpu else 0.18

        frames_per_sec = (available_flops * efficiency) / flops_per_frame
        return frames_per_sec

    def estimate_rtf(self, hardware: HardwareProfile, text_tokens: int = 50) -> float:
        """
        Estimate Real-Time Factor (RTF).

        RTF = audio_duration / wall_time
        RTF > 1.0 means faster than real-time
        """
        # Pipeline stages (some can overlap with threading)
        prefill_tps = self.estimate_prefill_throughput(hardware)
        gen_fps = self.estimate_generation_throughput(hardware)
        decode_fps = self.estimate_decode_throughput(hardware)

        # Prefill time
        prefill_time = text_tokens / prefill_tps

        # Estimate generated latent frames (~1.5x text tokens typical)
        latent_frames = int(text_tokens * 1.5)

        # Generation time (autoregressive)
        generation_time = latent_frames / gen_fps

        # Audio frames = latent_frames (1:1 ratio after flow)
        audio_frames = latent_frames

        # Decode time (can overlap with generation via threading)
        decode_time = audio_frames / decode_fps

        # Total wall time (with ~60% overlap between gen and decode)
        overlap_factor = 0.6
        wall_time = prefill_time + generation_time + (decode_time * (1 - overlap_factor))

        # Audio duration (frames / frame_rate)
        audio_duration = audio_frames / self.frame_rate

        rtf = audio_duration / wall_time if wall_time > 0 else 0.0
        return rtf

    def is_realtime(self, hardware: HardwareProfile, text_tokens: int = 50) -> bool:
        """Check if model can run faster than real-time."""
        return self.estimate_rtf(hardware, text_tokens) >= 1.0

    def bottleneck_analysis(self, hardware: HardwareProfile) -> dict:
        """Identify performance bottlenecks."""
        prefill_tps = self.estimate_prefill_throughput(hardware)
        gen_fps = self.estimate_generation_throughput(hardware)
        decode_fps = self.estimate_decode_throughput(hardware)

        # Determine slowest stage
        stages = {
            'prefill': prefill_tps,
            'generation': gen_fps,
            'decode': decode_fps
        }
        bottleneck_stage = min(stages, key=stages.get)

        # Check if compute-bound or memory-bound
        # Rough heuristic: compute_intensity = FLOPs / bytes_accessed
        bytes_per_param = 4  # FP32
        model_bytes = self.model_params * bytes_per_param

        # Arithmetic intensity (FLOPs per byte)
        flops_per_token = 2 * self.model_params
        bytes_accessed = model_bytes + (self.d_model * 4)  # Model + activations
        arithmetic_intensity = flops_per_token / bytes_accessed

        # Ridge point: TFLOPS / memory_bandwidth
        ridge_point = hardware.compute_tflops * 1000 / hardware.memory_bandwidth_gb_s

        is_compute_bound = arithmetic_intensity > ridge_point

        return {
            'bottleneck_stage': bottleneck_stage,
            'compute_bound': is_compute_bound,
            'memory_bound': not is_compute_bound,
            'prefill_throughput': prefill_tps,
            'generation_throughput': gen_fps,
            'decode_throughput': decode_fps,
            'arithmetic_intensity': arithmetic_intensity,
            'ridge_point': ridge_point
        }


class ThroughputBenchmark:
    """Benchmark throughput across different scenarios."""

    def __init__(self, model_params: int, num_layers: int, d_model: int, ldim: int):
        self.model_params = model_params
        self.num_layers = num_layers
        self.d_model = d_model
        self.ldim = ldim
        self.estimator = PerformanceEstimator(model_params, num_layers, d_model, ldim)

    def sweep_text_lengths(self, hardware: HardwareProfile,
                          token_counts: list[int]) -> list[dict]:
        """Benchmark RTF across different text lengths."""
        results = []
        for tokens in token_counts:
            rtf = self.estimator.estimate_rtf(hardware, tokens)

            # Estimate timings
            latent_frames = int(tokens * 1.5)
            audio_duration = latent_frames / self.estimator.frame_rate
            total_time = audio_duration / rtf if rtf > 0 else float('inf')

            results.append({
                'text_tokens': tokens,
                'rtf': rtf,
                'total_time_sec': total_time,
                'audio_duration_sec': audio_duration,
                'is_realtime': rtf >= 1.0
            })
        return results

    def sweep_hardware(self, hardwares: list[HardwareProfile],
                      text_tokens: int = 50) -> list[dict]:
        """Benchmark across different hardware platforms."""
        results = []
        for hw in hardwares:
            rtf = self.estimator.estimate_rtf(hw, text_tokens)
            bottleneck = self.estimator.bottleneck_analysis(hw)

            results.append({
                'hardware': hw.name,
                'rtf': rtf,
                'is_realtime': rtf >= 1.0,
                'bottleneck': bottleneck['bottleneck_stage'],
                'compute_bound': bottleneck['compute_bound']
            })
        return results

    def find_min_hardware_for_realtime(self, text_tokens: int = 50) -> dict:
        """Find minimum hardware requirements for real-time inference."""
        # Binary search for minimum TFLOPS
        min_tflops = 0.1
        max_tflops = 10.0
        target_rtf = 1.0

        # Test with reasonable memory bandwidth (100 GB/s baseline)
        base_bandwidth = 100.0

        for _ in range(20):  # Binary search iterations
            mid_tflops = (min_tflops + max_tflops) / 2
            test_hw = HardwareProfile("Test", mid_tflops, base_bandwidth, 16.0, 8, False)
            rtf = self.estimator.estimate_rtf(test_hw, text_tokens)

            if rtf >= target_rtf:
                max_tflops = mid_tflops
            else:
                min_tflops = mid_tflops

        required_tflops = (min_tflops + max_tflops) / 2

        # Estimate required memory bandwidth
        # Based on memory-bound analysis
        bytes_per_param = 4
        model_bytes = self.model_params * bytes_per_param
        latent_frames = int(text_tokens * 1.5)
        audio_duration = latent_frames / self.estimator.frame_rate

        # Need to transfer model weights + activations per second
        required_bandwidth = (model_bytes / 1e9) / audio_duration * 1.2  # 20% margin

        return {
            'min_tflops': required_tflops,
            'min_memory_bandwidth_gb_s': max(required_bandwidth, 50.0),
            'text_tokens': text_tokens,
            'target_rtf': target_rtf
        }

    def format_hardware_comparison(self, hardwares: list[HardwareProfile]) -> str:
        """Format hardware comparison as ASCII table."""
        results = self.sweep_hardware(hardwares)

        # Build table
        lines = []
        lines.append("=" * 80)
        lines.append(f"{'Hardware':<25} {'RTF':>8} {'Realtime':>10} {'Bottleneck':>15}")
        lines.append("-" * 80)

        for r in results:
            realtime = "Yes" if r['is_realtime'] else "No"
            lines.append(f"{r['hardware']:<25} {r['rtf']:>8.2f} {realtime:>10} {r['bottleneck']:>15}")

        lines.append("=" * 80)
        return "\n".join(lines)


class MemoryBudgetPlanner:
    """Plan memory requirements for deployment."""

    def __init__(self, model_params: int, num_layers: int, d_model: int,
                 num_heads: int, ldim: int):
        self.model_params = model_params
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.ldim = ldim

    def estimate_model_memory(self, dtype_bytes: int = 4) -> dict:
        """Estimate model weight memory."""
        model_bytes = self.model_params * dtype_bytes

        return {
            'model_bytes': model_bytes,
            'in_mb': model_bytes / (1024 ** 2),
            'in_gb': model_bytes / (1024 ** 3)
        }

    def estimate_runtime_memory(self, seq_len: int, dtype_bytes: int = 4) -> dict:
        """Estimate runtime memory (KV cache, activations, buffers)."""
        # KV cache: num_layers * 2 (K, V) * seq_len * d_model
        kv_cache_bytes = self.num_layers * 2 * seq_len * self.d_model * dtype_bytes

        # Activations: rough estimate ~3x d_model per layer
        activations_bytes = self.num_layers * 3 * self.d_model * seq_len * dtype_bytes

        # Audio buffer: assume up to 30 sec audio at 24kHz
        audio_buffer_bytes = 30 * 24000 * 4  # FP32 samples

        total_runtime = kv_cache_bytes + activations_bytes + audio_buffer_bytes

        return {
            'kv_cache': kv_cache_bytes,
            'activations': activations_bytes,
            'audio_buffer': audio_buffer_bytes,
            'total': total_runtime,
            'in_mb': total_runtime / (1024 ** 2),
            'in_gb': total_runtime / (1024 ** 3)
        }

    def estimate_total_memory(self, seq_len: int, dtype_bytes: int = 4) -> dict:
        """Estimate total memory usage."""
        model_mem = self.estimate_model_memory(dtype_bytes)
        runtime_mem = self.estimate_runtime_memory(seq_len, dtype_bytes)

        total_bytes = model_mem['model_bytes'] + runtime_mem['total']

        return {
            'model_mb': model_mem['in_mb'],
            'runtime_mb': runtime_mem['in_mb'],
            'total_mb': total_bytes / (1024 ** 2),
            'total_gb': total_bytes / (1024 ** 3)
        }

    def fits_device(self, hardware: HardwareProfile, seq_len: int) -> bool:
        """Check if model fits in device memory."""
        total_mem = self.estimate_total_memory(seq_len)

        # Use 80% of available memory as safety margin
        available_gb = hardware.memory_gb * 0.8

        return total_mem['total_gb'] <= available_gb

    def max_sequence_length(self, hardware: HardwareProfile) -> int:
        """Find maximum sequence length that fits in memory."""
        # Binary search for max seq_len
        min_len = 10
        max_len = 10000

        available_gb = hardware.memory_gb * 0.8
        result = min_len

        for _ in range(20):
            mid_len = (min_len + max_len) // 2
            total_mem = self.estimate_total_memory(mid_len)

            if total_mem['total_gb'] <= available_gb:
                result = mid_len
                min_len = mid_len + 1
            else:
                max_len = mid_len - 1

        return result

    def quantization_savings(self, from_bytes: int = 4, to_bytes: int = 2) -> dict:
        """Estimate memory savings from quantization."""
        original_mem = self.estimate_model_memory(from_bytes)
        quantized_mem = self.estimate_model_memory(to_bytes)

        savings = original_mem['in_mb'] - quantized_mem['in_mb']
        savings_pct = (savings / original_mem['in_mb']) * 100

        return {
            'original_mb': original_mem['in_mb'],
            'quantized_mb': quantized_mem['in_mb'],
            'savings_mb': savings,
            'savings_pct': savings_pct
        }


class ScalingAnalyzer:
    """Analyze model scaling behavior."""

    def __init__(self, base_params: int, base_d_model: int,
                 base_layers: int, base_ldim: int):
        self.base_params = base_params
        self.base_d_model = base_d_model
        self.base_layers = base_layers
        self.base_ldim = base_ldim

    def scale_model(self, factor: float) -> dict:
        """Scale model size by factor."""
        # Scale d_model and layers proportionally
        new_d_model = int(self.base_d_model * (factor ** 0.5))
        new_layers = int(self.base_layers * (factor ** 0.5))
        new_ldim = int(self.base_ldim * (factor ** 0.5))

        # Estimate new param count
        # Transformer params ~ num_layers * (4 * d_model^2)
        new_params = int(self.base_params * factor)

        # RTF scales roughly inversely with params (linear approximation)
        rtf_factor = 1.0 / factor

        return {
            'scale_factor': factor,
            'new_params': new_params,
            'new_d_model': new_d_model,
            'new_layers': new_layers,
            'new_ldim': new_ldim,
            'estimated_rtf_factor': rtf_factor
        }

    def scaling_curve(self, factors: list[float],
                     hardware: HardwareProfile) -> list[dict]:
        """Generate scaling curve for different model sizes."""
        results = []

        for factor in factors:
            scaled = self.scale_model(factor)

            # Estimate RTF for scaled model
            estimator = PerformanceEstimator(
                scaled['new_params'],
                scaled['new_layers'],
                scaled['new_d_model'],
                scaled['new_ldim']
            )
            rtf = estimator.estimate_rtf(hardware)

            results.append({
                'scale_factor': factor,
                'params': scaled['new_params'],
                'd_model': scaled['new_d_model'],
                'layers': scaled['new_layers'],
                'estimated_rtf': rtf
            })

        return results

    def find_optimal_size(self, hardware: HardwareProfile,
                         target_rtf: float = 1.0) -> dict:
        """Find largest model that achieves target RTF."""
        # Binary search for optimal scale factor
        min_factor = 0.1
        max_factor = 5.0

        for _ in range(20):
            mid_factor = (min_factor + max_factor) / 2
            scaled = self.scale_model(mid_factor)

            estimator = PerformanceEstimator(
                scaled['new_params'],
                scaled['new_layers'],
                scaled['new_d_model'],
                scaled['new_ldim']
            )
            rtf = estimator.estimate_rtf(hardware)

            if rtf >= target_rtf:
                min_factor = mid_factor
            else:
                max_factor = mid_factor

        optimal_factor = (min_factor + max_factor) / 2
        optimal_scaled = self.scale_model(optimal_factor)

        estimator = PerformanceEstimator(
            optimal_scaled['new_params'],
            optimal_scaled['new_layers'],
            optimal_scaled['new_d_model'],
            optimal_scaled['new_ldim']
        )
        final_rtf = estimator.estimate_rtf(hardware)

        return {
            'optimal_scale_factor': optimal_factor,
            'optimal_params': optimal_scaled['new_params'],
            'optimal_d_model': optimal_scaled['new_d_model'],
            'optimal_layers': optimal_scaled['new_layers'],
            'achieved_rtf': final_rtf
        }

    def compare_dtypes(self, hardware: HardwareProfile,
                      dtypes: list[dict]) -> list[dict]:
        """Compare different data types (FP32, FP16, INT8)."""
        results = []

        planner = MemoryBudgetPlanner(
            self.base_params,
            self.base_layers,
            self.base_d_model,
            8,  # num_heads (estimate)
            self.base_ldim
        )

        for dtype_info in dtypes:
            dtype_name = dtype_info['name']
            dtype_bytes = dtype_info['bytes']

            # Memory estimate
            mem = planner.estimate_model_memory(dtype_bytes)

            # RTF estimate (quantization gives small speedup)
            speedup = 4.0 / dtype_bytes  # Rough approximation
            estimator = PerformanceEstimator(
                self.base_params,
                self.base_layers,
                self.base_d_model,
                self.base_ldim
            )
            base_rtf = estimator.estimate_rtf(hardware)
            adjusted_rtf = base_rtf * (speedup ** 0.5)  # Square root scaling

            results.append({
                'dtype': dtype_name,
                'bytes': dtype_bytes,
                'memory_mb': mem['in_mb'],
                'memory_gb': mem['in_gb'],
                'estimated_rtf': adjusted_rtf,
                'speedup_vs_fp32': speedup ** 0.5
            })

        return results


class BenchmarkSuite:
    """Comprehensive benchmark suite for Pocket-TTS."""

    def __init__(self, model_params: int = 100_000_000, num_layers: int = 12,
                 d_model: int = 512, num_heads: int = 8, ldim: int = 128,
                 frame_rate: float = 12.5):
        self.model_params = model_params
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.ldim = ldim
        self.frame_rate = frame_rate

        self.estimator = PerformanceEstimator(
            model_params, num_layers, d_model, ldim, frame_rate
        )
        self.throughput = ThroughputBenchmark(
            model_params, num_layers, d_model, ldim
        )
        self.memory = MemoryBudgetPlanner(
            model_params, num_layers, d_model, num_heads, ldim
        )
        self.scaling = ScalingAnalyzer(
            model_params, d_model, num_layers, ldim
        )

    def full_benchmark(self, hardware: HardwareProfile) -> dict:
        """Run comprehensive benchmark on hardware."""
        rtf = self.estimator.estimate_rtf(hardware)
        bottleneck = self.estimator.bottleneck_analysis(hardware)
        memory = self.memory.estimate_total_memory(seq_len=200)
        fits = self.memory.fits_device(hardware, seq_len=200)
        max_seq = self.memory.max_sequence_length(hardware)

        return {
            'hardware': hardware.name,
            'rtf': rtf,
            'is_realtime': rtf >= 1.0,
            'bottleneck': bottleneck['bottleneck_stage'],
            'compute_bound': bottleneck['compute_bound'],
            'memory_total_gb': memory['total_gb'],
            'fits_in_memory': fits,
            'max_sequence_length': max_seq,
            'prefill_tps': bottleneck['prefill_throughput'],
            'generation_fps': bottleneck['generation_throughput'],
            'decode_fps': bottleneck['decode_throughput']
        }

    def compare_hardware(self, hardwares: Optional[list[HardwareProfile]] = None) -> list[dict]:
        """Compare across multiple hardware platforms."""
        if hardwares is None:
            hardwares = [
                HardwareProfile.apple_m1(),
                HardwareProfile.apple_m2(),
                HardwareProfile.apple_m3(),
                HardwareProfile.apple_m4(),
                HardwareProfile.intel_i7_13700(),
                HardwareProfile.amd_ryzen_9_7950x(),
                HardwareProfile.raspberry_pi_5(),
                HardwareProfile.nvidia_rtx_4090()
            ]

        return [self.full_benchmark(hw) for hw in hardwares]

    def deployment_recommendation(self, hardware: HardwareProfile) -> dict:
        """Generate deployment recommendations."""
        benchmark = self.full_benchmark(hardware)

        can_run = benchmark['fits_in_memory']
        needs_quantization = False
        recommendations = []

        if not can_run:
            recommendations.append("Model does not fit in device memory")
            recommendations.append("Consider using INT8 or FP16 quantization")
            needs_quantization = True
        elif benchmark['rtf'] < 0.5:
            recommendations.append("Performance significantly below real-time")
            recommendations.append("Consider using a smaller model variant")
            recommendations.append("Enable quantization for speed boost")
            needs_quantization = True
        elif benchmark['rtf'] < 1.0:
            recommendations.append("Performance below real-time")
            recommendations.append("Consider FP16 quantization for speedup")
            needs_quantization = True
        else:
            recommendations.append("Hardware is suitable for real-time inference")
            if benchmark['rtf'] > 2.0:
                recommendations.append("Consider running with higher quality settings")

        if benchmark['compute_bound']:
            recommendations.append("Bottleneck: Compute (consider faster CPU/GPU)")
        else:
            recommendations.append("Bottleneck: Memory bandwidth (consider higher bandwidth)")

        return {
            'can_run': can_run,
            'needs_quantization': needs_quantization,
            'expected_rtf': benchmark['rtf'],
            'is_realtime': benchmark['is_realtime'],
            'recommendations': recommendations,
            'bottleneck': benchmark['bottleneck']
        }

    def format_report(self, hardware: HardwareProfile) -> str:
        """Format full benchmark report."""
        benchmark = self.full_benchmark(hardware)
        recommendation = self.deployment_recommendation(hardware)

        lines = []
        lines.append("=" * 80)
        lines.append(f"Pocket-TTS Benchmark Report: {hardware.name}")
        lines.append("=" * 80)
        lines.append("")

        lines.append("Hardware Specifications:")
        lines.append(f"  Compute: {hardware.compute_tflops:.1f} TFLOPS")
        lines.append(f"  Memory Bandwidth: {hardware.memory_bandwidth_gb_s:.1f} GB/s")
        lines.append(f"  Memory: {hardware.memory_gb:.1f} GB")
        lines.append(f"  Cores: {hardware.num_cores}")
        lines.append(f"  Type: {'GPU' if hardware.is_gpu else 'CPU'}")
        lines.append("")

        lines.append("Performance Metrics:")
        lines.append(f"  Real-Time Factor (RTF): {benchmark['rtf']:.2f}")
        lines.append(f"  Real-time capable: {'Yes' if benchmark['is_realtime'] else 'No'}")
        lines.append(f"  Prefill throughput: {benchmark['prefill_tps']:.1f} tokens/sec")
        lines.append(f"  Generation throughput: {benchmark['generation_fps']:.1f} frames/sec")
        lines.append(f"  Decode throughput: {benchmark['decode_fps']:.1f} frames/sec")
        lines.append(f"  Bottleneck stage: {benchmark['bottleneck']}")
        lines.append(f"  Compute-bound: {'Yes' if benchmark['compute_bound'] else 'No'}")
        lines.append("")

        lines.append("Memory Usage:")
        lines.append(f"  Total memory required: {benchmark['memory_total_gb']:.2f} GB")
        lines.append(f"  Fits in device memory: {'Yes' if benchmark['fits_in_memory'] else 'No'}")
        lines.append(f"  Max sequence length: {benchmark['max_sequence_length']} tokens")
        lines.append("")

        lines.append("Deployment Recommendations:")
        for rec in recommendation['recommendations']:
            lines.append(f"  - {rec}")
        lines.append("")

        lines.append("=" * 80)

        return "\n".join(lines)
