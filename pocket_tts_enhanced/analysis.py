"""
Analysis module for Pocket-TTS architecture.

Provides tools for profiling model parameters, FLOPs, memory usage, and latency.
All pure Python with zero external dependencies.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for Pocket-TTS model architecture."""

    model_name: str
    dim: int  # Transformer d_model
    ldim: int  # Latent dimension
    num_heads: int
    num_layers: int
    flow_mlp_hidden: int
    seanet_channels: int
    seanet_ratios: list[int]
    mimi_transformer_layers: int
    mimi_d_model: int
    sample_rate: int = 24000
    frame_rate: float = 12.5
    vocab_size: int = 32000

    @classmethod
    def small(cls) -> 'ModelConfig':
        """Small model preset: ~50M parameters."""
        return cls(
            model_name="small",
            dim=512,
            ldim=128,
            num_heads=8,
            num_layers=12,
            flow_mlp_hidden=1024,
            seanet_channels=64,
            seanet_ratios=[8, 6, 5, 4],
            mimi_transformer_layers=4,
            mimi_d_model=256,
        )

    @classmethod
    def medium(cls) -> 'ModelConfig':
        """Medium model preset: ~150M parameters."""
        return cls(
            model_name="medium",
            dim=768,
            ldim=256,
            num_heads=12,
            num_layers=18,
            flow_mlp_hidden=2048,
            seanet_channels=96,
            seanet_ratios=[8, 6, 5, 4],
            mimi_transformer_layers=6,
            mimi_d_model=384,
        )

    @classmethod
    def large(cls) -> 'ModelConfig':
        """Large model preset: ~400M parameters."""
        return cls(
            model_name="large",
            dim=1024,
            ldim=512,
            num_heads=16,
            num_layers=24,
            flow_mlp_hidden=4096,
            seanet_channels=128,
            seanet_ratios=[8, 6, 5, 4],
            mimi_transformer_layers=8,
            mimi_d_model=512,
        )

    @property
    def seanet_hop_length(self) -> int:
        """SEANet compression ratio (product of all ratios)."""
        result = 1
        for ratio in self.seanet_ratios:
            result *= ratio
        return result

    @property
    def compression_ratio(self) -> float:
        """Audio compression ratio (samples per frame)."""
        return self.sample_rate / self.frame_rate


class ParameterCounter:
    """Count parameters in Pocket-TTS model components."""

    def __init__(self, config: ModelConfig):
        self.config = config

    def count_transformer_params(self) -> dict:
        """Count StreamingTransformer parameters."""
        dim = self.config.dim
        num_layers = self.config.num_layers

        # Per layer: QKV projections + output proj + 2 FFN layers + 2 layer norms
        qkv_per_layer = 3 * dim * dim
        out_proj_per_layer = dim * dim
        ffn_per_layer = 2 * dim * (4 * dim)  # Up projection + down projection
        ln_per_layer = 2 * dim  # 2 layer norms per layer

        params_per_layer = qkv_per_layer + out_proj_per_layer + ffn_per_layer + ln_per_layer
        total = params_per_layer * num_layers

        return {
            "qkv_projections": qkv_per_layer * num_layers,
            "output_projections": out_proj_per_layer * num_layers,
            "ffn": ffn_per_layer * num_layers,
            "layer_norms": ln_per_layer * num_layers,
            "total": total,
        }

    def count_flow_net_params(self) -> dict:
        """Count SimpleMLPAdaLN (flow network) parameters."""
        dim = self.config.dim
        ldim = self.config.ldim
        hidden = self.config.flow_mlp_hidden

        # MLP: input_proj (dim -> hidden) + hidden_proj (hidden -> ldim) + adaptive LN
        input_proj = dim * hidden
        hidden_proj = hidden * ldim
        adaptive_ln = 2 * ldim  # Scale and shift parameters

        total = input_proj + hidden_proj + adaptive_ln

        return {
            "input_projection": input_proj,
            "hidden_projection": hidden_proj,
            "adaptive_ln": adaptive_ln,
            "total": total,
        }

    def count_mimi_params(self) -> dict:
        """Count Mimi codec parameters (SEANet + transformers)."""
        channels = self.config.seanet_channels
        ratios = self.config.seanet_ratios
        mimi_layers = self.config.mimi_transformer_layers
        mimi_dim = self.config.mimi_d_model
        ldim = self.config.ldim

        # SEANet encoder: progressive channel expansion
        encoder_params = 0
        in_ch = 1  # Mono audio
        for ratio in ratios:
            out_ch = channels
            # Conv layer: kernel_size=7, stride=ratio
            encoder_params += in_ch * out_ch * 7
            in_ch = out_ch
            channels = min(channels * 2, 512)

        # SEANet decoder: symmetric to encoder
        decoder_params = encoder_params

        # Mimi encoder transformer
        mimi_enc_params = 0
        for _ in range(mimi_layers):
            # QKV + out + FFN + LN
            mimi_enc_params += 4 * mimi_dim * mimi_dim + 2 * mimi_dim * (4 * mimi_dim) + 2 * mimi_dim

        # Mimi decoder transformer
        mimi_dec_params = mimi_enc_params

        # Quantizer (DummyQuantizer has minimal params)
        quantizer_params = ldim * 256  # Codebook approximation

        total = encoder_params + decoder_params + mimi_enc_params + mimi_dec_params + quantizer_params

        return {
            "seanet_encoder": encoder_params,
            "seanet_decoder": decoder_params,
            "mimi_encoder_transformer": mimi_enc_params,
            "mimi_decoder_transformer": mimi_dec_params,
            "quantizer": quantizer_params,
            "total": total,
        }

    def count_conditioner_params(self) -> dict:
        """Count LUTConditioner (text embedding) parameters."""
        vocab_size = self.config.vocab_size
        dim = self.config.dim

        # Embedding table + projection layer
        embedding_table = vocab_size * dim
        projection = dim * dim

        total = embedding_table + projection

        return {
            "embedding_table": embedding_table,
            "projection": projection,
            "total": total,
        }

    def total_params(self) -> dict:
        """Total parameter count across all components."""
        transformer = self.count_transformer_params()
        flow_net = self.count_flow_net_params()
        mimi = self.count_mimi_params()
        conditioner = self.count_conditioner_params()

        total = transformer["total"] + flow_net["total"] + mimi["total"] + conditioner["total"]

        return {
            "transformer": transformer["total"],
            "flow_net": flow_net["total"],
            "mimi": mimi["total"],
            "conditioner": conditioner["total"],
            "total": total,
        }

    def format_report(self) -> str:
        """Generate formatted parameter count report."""
        params = self.total_params()

        lines = [
            f"Parameter Count Report - {self.config.model_name}",
            "=" * 50,
            f"Transformer:     {params['transformer']:>15,} params",
            f"Flow Network:    {params['flow_net']:>15,} params",
            f"Mimi Codec:      {params['mimi']:>15,} params",
            f"Conditioner:     {params['conditioner']:>15,} params",
            "-" * 50,
            f"TOTAL:           {params['total']:>15,} params",
            f"                 {params['total'] / 1e6:>15.2f}M params",
        ]

        return "\n".join(lines)


class FLOPsEstimator:
    """Estimate FLOPs for Pocket-TTS operations."""

    def __init__(self, config: ModelConfig):
        self.config = config

    def estimate_transformer_flops(self, seq_len: int) -> dict:
        """Estimate transformer FLOPs for given sequence length."""
        dim = self.config.dim
        num_layers = self.config.num_layers

        # Attention FLOPs per layer: QKV (3 matmuls) + attention scores + output
        qkv_flops = 3 * seq_len * dim * dim
        attention_scores = 2 * seq_len * seq_len * dim
        output_proj = seq_len * dim * dim
        attention_flops_per_layer = qkv_flops + attention_scores + output_proj

        # FFN FLOPs per layer: up projection + down projection
        ffn_flops_per_layer = 2 * seq_len * dim * (4 * dim)

        total_per_layer = attention_flops_per_layer + ffn_flops_per_layer
        total_flops = total_per_layer * num_layers

        return {
            "attention_per_layer": attention_flops_per_layer,
            "ffn_per_layer": ffn_flops_per_layer,
            "total_per_layer": total_per_layer,
            "total": total_flops,
        }

    def estimate_flow_net_flops(self) -> int:
        """Estimate flow network FLOPs per generation step."""
        dim = self.config.dim
        ldim = self.config.ldim
        hidden = self.config.flow_mlp_hidden

        # MLP forward pass: 2 matmuls + adaptive LN
        input_proj_flops = dim * hidden
        hidden_proj_flops = hidden * ldim
        ln_flops = 2 * ldim  # Scale and shift

        return input_proj_flops + hidden_proj_flops + ln_flops

    def estimate_mimi_decode_flops(self, audio_seconds: float) -> int:
        """Estimate Mimi decode FLOPs for given audio duration."""
        frame_rate = self.config.frame_rate
        num_frames = int(audio_seconds * frame_rate)

        channels = self.config.seanet_channels
        ratios = self.config.seanet_ratios
        mimi_dim = self.config.mimi_d_model
        mimi_layers = self.config.mimi_transformer_layers

        # Mimi decoder transformer FLOPs
        transformer_flops_per_frame = 0
        for _ in range(mimi_layers):
            # Simplified: attention + FFN
            transformer_flops_per_frame += 4 * mimi_dim * mimi_dim + 8 * mimi_dim * mimi_dim

        # SEANet decoder FLOPs (conv operations)
        decoder_flops_per_frame = 0
        ch = channels
        for ratio in ratios:
            # Transposed conv
            decoder_flops_per_frame += ch * ch * 7 * ratio
            ch = ch // 2

        total_flops = num_frames * (transformer_flops_per_frame + decoder_flops_per_frame)

        return total_flops

    def estimate_generation_flops(self, text_tokens: int, audio_seconds: float) -> dict:
        """Estimate total generation FLOPs."""
        # Text prompting (prefill)
        prefill_flops = self.estimate_transformer_flops(text_tokens)["total"]

        # Autoregressive generation (estimate steps based on audio duration)
        frame_rate = self.config.frame_rate
        num_steps = int(audio_seconds * frame_rate)

        # Per step: transformer forward + flow network
        transformer_per_step = self.estimate_transformer_flops(1)["total"]
        flow_per_step = self.estimate_flow_net_flops()
        generation_flops = num_steps * (transformer_per_step + flow_per_step)

        # Mimi decoding
        decode_flops = self.estimate_mimi_decode_flops(audio_seconds)

        total = prefill_flops + generation_flops + decode_flops

        return {
            "prefill": prefill_flops,
            "generation": generation_flops,
            "decode": decode_flops,
            "total": total,
        }

    def format_report(self, text_tokens: int, audio_seconds: float) -> str:
        """Generate formatted FLOPs report."""
        flops = self.estimate_generation_flops(text_tokens, audio_seconds)

        lines = [
            f"FLOPs Estimate - {self.config.model_name}",
            f"Text: {text_tokens} tokens, Audio: {audio_seconds}s",
            "=" * 50,
            f"Prefill:         {flops['prefill']:>15,} FLOPs",
            f"Generation:      {flops['generation']:>15,} FLOPs",
            f"Decode:          {flops['decode']:>15,} FLOPs",
            "-" * 50,
            f"TOTAL:           {flops['total']:>15,} FLOPs",
            f"                 {flops['total'] / 1e9:>15.2f} GFLOPs",
        ]

        return "\n".join(lines)


class MemoryEstimator:
    """Estimate memory usage for Pocket-TTS models."""

    def __init__(self, config: ModelConfig, dtype_bytes: int = 4):
        self.config = config
        self.dtype_bytes = dtype_bytes  # 4 for float32, 2 for float16

    def estimate_model_memory(self) -> dict:
        """Estimate model parameter memory."""
        counter = ParameterCounter(self.config)
        params = counter.total_params()

        flow_lm_memory = (params["transformer"] + params["flow_net"] + params["conditioner"]) * self.dtype_bytes
        mimi_memory = params["mimi"] * self.dtype_bytes
        total_memory = params["total"] * self.dtype_bytes

        return {
            "flow_lm": flow_lm_memory,
            "mimi": mimi_memory,
            "total": total_memory,
        }

    def estimate_kv_cache_memory(self, seq_len: int) -> int:
        """Estimate KV cache memory."""
        dim = self.config.dim
        num_layers = self.config.num_layers
        num_heads = self.config.num_heads

        # KV cache: 2 (K and V) * num_layers * seq_len * dim
        kv_cache_elements = 2 * num_layers * seq_len * dim

        return kv_cache_elements * self.dtype_bytes

    def estimate_activation_memory(self, batch_size: int, seq_len: int) -> int:
        """Estimate activation memory during forward pass."""
        dim = self.config.dim
        num_layers = self.config.num_layers

        # Simplified: attention outputs + FFN intermediates per layer
        attention_activations = batch_size * seq_len * dim
        ffn_activations = batch_size * seq_len * (4 * dim)

        activations_per_layer = attention_activations + ffn_activations
        total_activations = activations_per_layer * num_layers

        return total_activations * self.dtype_bytes

    def estimate_total_memory(self, batch_size: int, seq_len: int) -> dict:
        """Estimate total memory usage."""
        model_memory = self.estimate_model_memory()
        kv_cache = self.estimate_kv_cache_memory(seq_len)
        activations = self.estimate_activation_memory(batch_size, seq_len)

        total = model_memory["total"] + kv_cache + activations

        return {
            "model": model_memory["total"],
            "kv_cache": kv_cache,
            "activations": activations,
            "total": total,
        }

    def fits_in_memory(self, memory_budget_gb: float, batch_size: int, seq_len: int) -> bool:
        """Check if model fits in given memory budget."""
        total_memory = self.estimate_total_memory(batch_size, seq_len)
        budget_bytes = memory_budget_gb * 1e9

        return total_memory["total"] <= budget_bytes

    def max_sequence_length(self, memory_budget_gb: float, batch_size: int = 1) -> int:
        """Find maximum sequence length for given memory budget."""
        budget_bytes = memory_budget_gb * 1e9
        model_memory = self.estimate_model_memory()["total"]

        # Binary search for max sequence length
        left, right = 1, 100000
        result = 1

        while left <= right:
            mid = (left + right) // 2
            total = self.estimate_total_memory(batch_size, mid)["total"]

            if total <= budget_bytes:
                result = mid
                left = mid + 1
            else:
                right = mid - 1

        return result


class LatencyProfiler:
    """Profile latency for Pocket-TTS generation."""

    def __init__(self, config: ModelConfig, device_tflops: float = 1.0):
        self.config = config
        self.device_tflops = device_tflops  # Device compute throughput in TFLOPs/s
        self.flops_estimator = FLOPsEstimator(config)

    def estimate_prefill_time(self, text_tokens: int) -> float:
        """Estimate prefill (text prompting) time in seconds."""
        prefill_flops = self.flops_estimator.estimate_transformer_flops(text_tokens)["total"]

        # Convert TFLOPs/s to FLOPs/s
        device_flops_per_sec = self.device_tflops * 1e12

        return prefill_flops / device_flops_per_sec

    def estimate_per_step_time(self) -> float:
        """Estimate time per autoregressive step in seconds."""
        transformer_flops = self.flops_estimator.estimate_transformer_flops(1)["total"]
        flow_flops = self.flops_estimator.estimate_flow_net_flops()

        total_flops = transformer_flops + flow_flops
        device_flops_per_sec = self.device_tflops * 1e12

        return total_flops / device_flops_per_sec

    def estimate_mimi_decode_time(self, num_frames: int) -> float:
        """Estimate Mimi decode time for given number of frames."""
        audio_seconds = num_frames / self.config.frame_rate
        decode_flops = self.flops_estimator.estimate_mimi_decode_flops(audio_seconds)

        device_flops_per_sec = self.device_tflops * 1e12

        return decode_flops / device_flops_per_sec

    def estimate_total_time(self, text_tokens: int, audio_seconds: float) -> dict:
        """Estimate total generation time breakdown."""
        prefill_time = self.estimate_prefill_time(text_tokens)

        num_steps = int(audio_seconds * self.config.frame_rate)
        per_step_time = self.estimate_per_step_time()
        generation_time = num_steps * per_step_time

        decode_time = self.estimate_mimi_decode_time(num_steps)

        # Decode happens in parallel, so total = max(generation, decode) + prefill
        parallel_time = max(generation_time, decode_time)
        total_time = prefill_time + parallel_time

        # Real-time factor
        rtf = total_time / audio_seconds if audio_seconds > 0 else 0

        return {
            "prefill_time": prefill_time,
            "generation_time": generation_time,
            "decode_time": decode_time,
            "total_time": total_time,
            "rtf": rtf,
        }

    def estimate_rtf(self, text_tokens: int, audio_seconds: float) -> float:
        """Estimate real-time factor (generation_time / audio_duration)."""
        timing = self.estimate_total_time(text_tokens, audio_seconds)
        return timing["rtf"]

    def find_min_tflops_for_realtime(self, text_tokens: int, audio_seconds: float) -> float:
        """Find minimum TFLOPs needed for real-time generation (RTF < 1.0)."""
        # Binary search for minimum TFLOPs
        left, right = 0.01, 100.0
        result = right

        for _ in range(50):  # Enough iterations for convergence
            mid = (left + right) / 2

            # Create temporary profiler with this TFLOPs
            temp_profiler = LatencyProfiler(self.config, mid)
            rtf = temp_profiler.estimate_rtf(text_tokens, audio_seconds)

            if rtf <= 1.0:
                result = mid
                right = mid
            else:
                left = mid

        return result


class ArchitectureAnalyzer:
    """Comprehensive architecture analysis combining all profilers."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.param_counter = ParameterCounter(config)
        self.flops_estimator = FLOPsEstimator(config)
        self.memory_estimator = MemoryEstimator(config)

    def full_analysis(
        self,
        text_tokens: int = 50,
        audio_seconds: float = 5.0,
        device_tflops: float = 1.0,
    ) -> dict:
        """Perform comprehensive analysis."""
        latency_profiler = LatencyProfiler(self.config, device_tflops)

        params = self.param_counter.total_params()
        flops = self.flops_estimator.estimate_generation_flops(text_tokens, audio_seconds)
        memory = self.memory_estimator.estimate_total_memory(batch_size=1, seq_len=text_tokens)
        timing = latency_profiler.estimate_total_time(text_tokens, audio_seconds)
        min_tflops = latency_profiler.find_min_tflops_for_realtime(text_tokens, audio_seconds)

        return {
            "config": {
                "model_name": self.config.model_name,
                "dim": self.config.dim,
                "ldim": self.config.ldim,
                "num_layers": self.config.num_layers,
            },
            "parameters": params,
            "flops": flops,
            "memory_bytes": memory,
            "memory_gb": {k: v / 1e9 for k, v in memory.items()},
            "timing": timing,
            "min_tflops_for_realtime": min_tflops,
        }

    def compare_configs(self, configs: list[ModelConfig]) -> list[dict]:
        """Compare multiple configurations side-by-side."""
        results = []

        for config in configs:
            analyzer = ArchitectureAnalyzer(config)
            analysis = analyzer.full_analysis()
            results.append(analysis)

        return results

    def format_comparison(self, configs: list[ModelConfig]) -> str:
        """Generate formatted comparison table."""
        results = self.compare_configs(configs)

        lines = [
            "Model Comparison",
            "=" * 80,
            f"{'Model':<12} {'Params (M)':<12} {'FLOPs (G)':<12} {'Memory (GB)':<12} {'RTF':<8} {'Min TFLOPs':<12}",
            "-" * 80,
        ]

        for result in results:
            name = result["config"]["model_name"]
            params_m = result["parameters"]["total"] / 1e6
            flops_g = result["flops"]["total"] / 1e9
            memory_gb = result["memory_gb"]["total"]
            rtf = result["timing"]["rtf"]
            min_tflops = result["min_tflops_for_realtime"]

            line = f"{name:<12} {params_m:<12.1f} {flops_g:<12.1f} {memory_gb:<12.2f} {rtf:<8.2f} {min_tflops:<12.2f}"
            lines.append(line)

        return "\n".join(lines)
