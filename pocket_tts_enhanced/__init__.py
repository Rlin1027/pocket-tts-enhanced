"""Enhanced analysis toolkit for Kyutai Pocket TTS."""

from pocket_tts_enhanced.analysis import (
    ArchitectureAnalyzer,
    FLOPsEstimator,
    LatencyProfiler,
    MemoryEstimator,
    ModelConfig,
    ParameterCounter,
)
from pocket_tts_enhanced.benchmark import (
    BenchmarkSuite,
    HardwareProfile,
    MemoryBudgetPlanner,
    PerformanceEstimator,
    ScalingAnalyzer,
    ThroughputBenchmark,
)
from pocket_tts_enhanced.synthesis import (
    GenerationAnalyzer,
    StreamingAnalyzer,
    SynthesisConfig,
    SynthesisPipeline,
    TextChunkAnalyzer,
    VoiceConditioningAnalyzer,
)

__all__ = [
    # analysis
    "ModelConfig",
    "ParameterCounter",
    "FLOPsEstimator",
    "MemoryEstimator",
    "LatencyProfiler",
    "ArchitectureAnalyzer",
    # benchmark
    "HardwareProfile",
    "PerformanceEstimator",
    "ThroughputBenchmark",
    "MemoryBudgetPlanner",
    "ScalingAnalyzer",
    "BenchmarkSuite",
    # synthesis
    "SynthesisConfig",
    "TextChunkAnalyzer",
    "GenerationAnalyzer",
    "StreamingAnalyzer",
    "VoiceConditioningAnalyzer",
    "SynthesisPipeline",
]
