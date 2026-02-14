# Pocket TTS Enhanced

Enhanced version of [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (3.1k+ stars) — a lightweight CPU-friendly text-to-speech system with 100M parameters, ~200ms first-chunk latency, and 6x real-time on Apple M4.

This project adds **3 analysis modules** (18 classes, 141 tests) for architecture analysis, synthesis pipeline profiling, and hardware benchmarking — all with zero external dependencies beyond Python stdlib.

## Enhancement Modules

### 1. Architecture Analysis (`analysis.py`)

Deep analysis of Pocket TTS model architecture (FlowLM + Mimi codec).

- **ModelConfig** — Predefined configs (small/medium/large) matching Pocket TTS architecture
- **ParameterCounter** — Per-component parameter counting (transformer, flow net, conditioner, codec)
- **FLOPsEstimator** — FLOPs estimation for prefill, generation, and audio decoding stages
- **MemoryEstimator** — Memory footprint estimation (weights, activations, KV cache) across dtypes
- **LatencyProfiler** — Latency profiling with first-token and streaming estimates
- **ArchitectureAnalyzer** — Full architecture report combining all analyzers

```python
from pocket_tts_enhanced import ModelConfig, ArchitectureAnalyzer

config = ModelConfig.medium()
analyzer = ArchitectureAnalyzer(config)
report = analyzer.full_report(text_length=100)
print(f"Total params: {report['parameters']['total']:,}")
print(f"Total FLOPs: {report['flops']['total']:,.0f}")
print(f"Memory (fp16): {report['memory']['total_bytes'] / 1e6:.1f} MB")
```

### 2. Synthesis Pipeline Analysis (`synthesis.py`)

Profiling and analysis of the TTS synthesis pipeline.

- **SynthesisConfig** — Configuration matching Pocket TTS generation parameters
- **TextChunkAnalyzer** — Text chunking analysis with sentence splitting and token estimation
- **GenerationAnalyzer** — Autoregressive generation analysis (latent steps, EOS detection)
- **StreamingAnalyzer** — Streaming pipeline analysis (chunk timing, buffer sizing, queue depth)
- **VoiceConditioningAnalyzer** — Voice prompt analysis (encoding cost, cache efficiency)
- **SynthesisPipeline** — End-to-end pipeline profiling combining all analyzers

```python
from pocket_tts_enhanced import SynthesisConfig, SynthesisPipeline

config = SynthesisConfig()
pipeline = SynthesisPipeline(config)
result = pipeline.full_analysis("Hello world. This is a test of the synthesis pipeline.")
print(f"Estimated latency: {result['latency']['first_chunk_ms']:.0f}ms")
print(f"Chunks: {result['text_analysis']['num_chunks']}")
```

### 3. Hardware Benchmarking (`benchmark.py`)

Hardware-aware performance estimation and deployment planning.

- **HardwareProfile** — 8 hardware presets (Apple M1-M4, Intel i7, AMD Ryzen, Raspberry Pi 5, RTX 4090)
- **PerformanceEstimator** — Real-time factor (RTF) estimation and bottleneck analysis
- **ThroughputBenchmark** — Text length sweeps, hardware comparisons, minimum requirements
- **MemoryBudgetPlanner** — Memory budget planning with quantization savings analysis
- **ScalingAnalyzer** — Model scaling analysis, optimal sizing, dtype comparisons
- **BenchmarkSuite** — Full benchmark reports with deployment recommendations

```python
from pocket_tts_enhanced import HardwareProfile, BenchmarkSuite, ModelConfig

config = ModelConfig.medium()
hw = HardwareProfile.apple_m4()
suite = BenchmarkSuite(config, hw)

report = suite.full_benchmark(text_length=200)
print(f"RTF: {report['rtf']:.2f}x real-time")
print(f"Is real-time: {report['is_realtime']}")

rec = suite.deployment_recommendation()
print(f"Recommendation: {rec['recommendation']}")
```

## Installation

```bash
git clone https://github.com/Rlin1027/pocket-tts-enhanced.git
cd pocket-tts-enhanced
pip install -e .
```

## Testing

```bash
python3 -m pytest tests/ -v
```

141 tests covering all 18 classes across 3 modules.

## Project Structure

```
pocket-tts-enhanced/
  pocket_tts/              # Original Pocket TTS (untouched)
  pocket_tts_enhanced/     # Enhancement modules
    __init__.py            # 18 public exports
    analysis.py            # Architecture analysis (6 classes)
    synthesis.py           # Synthesis pipeline analysis (6 classes)
    benchmark.py           # Hardware benchmarking (6 classes)
  tests/
    test_analysis.py       # 45 tests
    test_synthesis.py      # 37 tests
    test_benchmark.py      # 59 tests
```

## Credits

- Original project: [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai Labs
- Architecture: FlowLM (StreamingTransformer + LSD flow decoding) + Mimi audio codec
- Paper: [arXiv:2509.06926](https://arxiv.org/abs/2509.06926)

## License

MIT License (same as original project)
