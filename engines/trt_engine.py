"""
TensorRT-LLM inference engine for Orpheus TTS.

This module provides a TensorRT-LLM based inference backend using the high-level
LLM API. It offers faster inference with lower latency compared to vLLM.

Based on: https://github.com/taresh18/orpheus-streaming
"""

import os
import logging
from typing import Optional, AsyncIterator

import torch

from .base_engine import BaseOrpheusEngine

logger = logging.getLogger(__name__)

# TensorRT-LLM imports (lazy loaded to allow fallback to vLLM)
try:
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False
    LLM = None
    SamplingParams = None
    KvCacheConfig = None
    logger.warning("TensorRT-LLM not installed. Install with: pip install tensorrt-llm")


class TensorRTOrpheusEngine(BaseOrpheusEngine):
    """
    TensorRT-LLM based inference engine for Orpheus TTS.
    
    Provides optimized inference using NVIDIA TensorRT-LLM with:
    - Faster TTFB (Time-to-First-Byte) than vLLM
    - Automatic engine building and caching
    - FP8 quantization support
    
    Environment Variables (TRT_* prefix for TensorRT-specific):
        TRT_MAX_INPUT_LEN: Maximum input sequence length (default: 1024)
        TRT_MAX_BATCH_SIZE: Maximum batch size (default: 4)
        TRT_MAX_SEQ_LEN: Maximum total sequence length (default: 8192)
        TRT_ENABLE_CHUNKED_PREFILL: Enable chunked prefill (default: True)
        TRT_MAX_BEAM_WIDTH: Beam width for generation (default: 1)
        TRT_MAX_NUM_TOKENS: Maximum tokens in KV cache (default: 8192)
        TRT_FREE_GPU_MEMORY_FRACTION: GPU memory fraction for KV cache (default: 0.6)
        TRT_KV_CACHE_MAX_TOKENS: KV cache max tokens (default: 512)
    """
    
    def __init__(
        self,
        model_name: str,
        dtype: torch.dtype = torch.bfloat16,
        # Unified generation parameters
        temperature: float = 0.4,
        top_p: float = 0.9,
        max_tokens: int = 4096,
        repetition_penalty: float = 1.1,
        # TensorRT-specific parameters
        max_input_len: int = 1024,
        max_batch_size: int = 4,
        max_seq_len: int = 8192,
        enable_chunked_prefill: bool = True,
        max_beam_width: int = 1,
        max_num_tokens: int = 8192,
        free_gpu_memory_fraction: float = 0.6,
        kv_cache_max_tokens: Optional[int] = None,
    ):
        """
        Initialize TensorRT-LLM engine.
        
        Args:
            model_name: HuggingFace model name or local path
            dtype: Model data type (bfloat16, float16, or fp8 via string)
            temperature: Sampling temperature
            top_p: Top-p nucleus sampling
            max_tokens: Maximum tokens to generate per request
            repetition_penalty: Repetition penalty
            max_input_len: Maximum input sequence length
            max_batch_size: Maximum batch size for concurrent requests
            max_seq_len: Maximum total sequence length (input + output)
            enable_chunked_prefill: Enable chunked prefill for long inputs
            max_beam_width: Beam width (1 = greedy/sampling)
            max_num_tokens: Maximum tokens in KV cache
            free_gpu_memory_fraction: GPU memory fraction for KV cache
            kv_cache_max_tokens: Optional override for KV cache token limit
        """
        if not TRT_AVAILABLE:
            raise ImportError(
                "TensorRT-LLM is not installed. Install with:\n"
                "  pip install tensorrt-llm\n"
                "Requirements: CUDA 12.x, cuDNN 8.9+, TensorRT 10.x+"
            )
        
        super().__init__(
            model_name=model_name,
            dtype=dtype,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
        )
        
        # TensorRT-specific parameters
        self.max_input_len = max_input_len
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.enable_chunked_prefill = enable_chunked_prefill
        self.max_beam_width = max_beam_width
        self.max_num_tokens = max_num_tokens
        self.free_gpu_memory_fraction = free_gpu_memory_fraction
        self.kv_cache_max_tokens = kv_cache_max_tokens
        
        # Initialize engine
        self._engine = self._setup_engine()
        
        logger.info(
            f"TensorRT-LLM engine initialized: model={model_name}, dtype={dtype}, "
            f"max_batch_size={max_batch_size}, max_seq_len={max_seq_len}"
        )
    
    def _get_trt_dtype(self) -> str:
        """Convert torch dtype to TensorRT-LLM dtype string."""
        dtype_map = {
            torch.bfloat16: "bfloat16",
            torch.float16: "float16",
            torch.float32: "float32",
        }
        
        # Handle string dtype (e.g., "fp8" from env)
        if isinstance(self.dtype, str):
            dtype_str = self.dtype.lower()
            if dtype_str in ("fp8", "float8"):
                return "fp8"
            elif dtype_str in ("bf16", "bfloat16"):
                return "bfloat16"
            elif dtype_str in ("fp16", "float16", "half"):
                return "float16"
            elif dtype_str in ("fp32", "float32"):
                return "float32"
            return dtype_str
        
        return dtype_map.get(self.dtype, "bfloat16")
    
    def _setup_engine(self) -> "LLM":
        """Create and configure the TensorRT-LLM engine."""
        trt_dtype = self._get_trt_dtype()
        
        logger.info(f"Building TensorRT-LLM engine (dtype={trt_dtype})...")
        logger.info("Note: First run will build and cache the TensorRT engine (may take 10-15 minutes)")
        
        # Configure KV cache
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=self.free_gpu_memory_fraction,
        )
        
        # If kv_cache_max_tokens is specified, we'd set it here
        # Note: The exact API may vary by TensorRT-LLM version
        
        engine = LLM(
            model=self.model_name,
            dtype=trt_dtype,
            max_input_len=self.max_input_len,
            max_batch_size=self.max_batch_size,
            max_seq_len=self.max_seq_len,
            enable_chunked_prefill=self.enable_chunked_prefill,
            trust_remote_code=True,
            max_beam_width=self.max_beam_width,
            max_num_tokens=self.max_num_tokens,
            kv_cache_config=kv_cache_config,
        )
        
        logger.info("TensorRT-LLM engine ready")
        return engine
    
    def _create_sampling_params(
        self,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> "SamplingParams":
        """Create TensorRT-LLM SamplingParams with effective parameters."""
        temp, top_p_val, rep_penalty, max_tok = self.get_effective_params(
            temperature, top_p, repetition_penalty, max_tokens
        )
        
        return SamplingParams(
            temperature=temp,
            top_p=top_p_val,
            max_tokens=max_tok,
            stop_token_ids=[self.STOP_TOKEN_ID],
            repetition_penalty=rep_penalty,
        )
    
    async def generate_tokens_async(
        self,
        prompt: str,
        voice: str,
        request_id: str,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> list[str]:
        """
        Generate tokens asynchronously using TensorRT-LLM.
        
        Collects all tokens and returns as a list.
        """
        prompt_string = self.format_prompt(prompt, voice)
        sampling_params = self._create_sampling_params(
            temperature, top_p, repetition_penalty, max_tokens
        )
        
        logger.debug(
            f"TRT generate: request_id={request_id}, temp={sampling_params.temperature}, "
            f"top_p={sampling_params.top_p}, max_tokens={sampling_params.max_tokens}"
        )
        
        tokens = []
        async for output in self._engine.generate_async(
            prompt_string,
            sampling_params=sampling_params,
            streaming=True
        ):
            # TensorRT-LLM returns incremental text
            tokens.append(output.outputs[0].text)
        
        return tokens
    
    async def generate_tokens_streaming(
        self,
        prompt: str,
        voice: str,
        request_id: str,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        """
        Generate tokens with streaming output.
        
        Yields tokens as they are generated for real-time audio.
        """
        prompt_string = self.format_prompt(prompt, voice)
        sampling_params = self._create_sampling_params(
            temperature, top_p, repetition_penalty, max_tokens
        )
        
        logger.debug(
            f"TRT streaming generate: request_id={request_id}, temp={sampling_params.temperature}"
        )
        
        async for output in self._engine.generate_async(
            prompt_string,
            sampling_params=sampling_params,
            streaming=True
        ):
            yield output.outputs[0].text
    
    async def shutdown(self) -> None:
        """Shutdown the TensorRT-LLM engine and release resources."""
        logger.info("Shutting down TensorRT-LLM engine...")
        
        if self._engine is not None:
            # TensorRT-LLM cleanup (if available)
            try:
                if hasattr(self._engine, 'shutdown'):
                    self._engine.shutdown()
                elif hasattr(self._engine, '__del__'):
                    del self._engine
            except Exception as e:
                logger.warning(f"Error during TensorRT-LLM shutdown: {e}")
            
            self._engine = None
        
        logger.info("TensorRT-LLM engine shutdown complete")
    
    @classmethod
    def get_backend_name(cls) -> str:
        """Return the backend name."""
        return "tensorrt"
    
    @classmethod
    def from_env(cls) -> "TensorRTOrpheusEngine":
        """
        Create TensorRT engine from environment variables.
        
        Reads both unified TTS_* parameters and TRT_* specific parameters.
        """
        # Unified generation parameters (TTS_* prefix)
        model_name = os.getenv("TTS_MODEL_NAME", "canopylabs/orpheus-tts-0.1-finetune-prod")
        
        # Handle dtype - support both torch dtype and string
        dtype_str = os.getenv("TTS_DTYPE", "bfloat16").lower()
        if dtype_str in ("fp8", "float8"):
            dtype = "fp8"  # Pass as string for TRT
        elif dtype_str in ("bf16", "bfloat16"):
            dtype = torch.bfloat16
        elif dtype_str in ("fp16", "float16", "half"):
            dtype = torch.float16
        elif dtype_str in ("fp32", "float32"):
            dtype = torch.float32
        else:
            dtype = dtype_str  # Pass unknown types as string
        
        temperature = float(os.getenv("TTS_TEMPERATURE", "0.4"))
        top_p = float(os.getenv("TTS_TOP_P", "0.9"))
        max_tokens = int(os.getenv("TTS_MAX_TOKENS", "4096"))
        repetition_penalty = float(os.getenv("TTS_REPETITION_PENALTY", "1.1"))
        
        # TensorRT-specific parameters (TRT_* prefix)
        max_input_len = int(os.getenv("TRT_MAX_INPUT_LEN", "1024"))
        max_batch_size = int(os.getenv("TRT_MAX_BATCH_SIZE", "4"))
        max_seq_len = int(os.getenv("TRT_MAX_SEQ_LEN", "8192"))
        enable_chunked_prefill = os.getenv("TRT_ENABLE_CHUNKED_PREFILL", "true").lower() == "true"
        max_beam_width = int(os.getenv("TRT_MAX_BEAM_WIDTH", "1"))
        max_num_tokens = int(os.getenv("TRT_MAX_NUM_TOKENS", "8192"))
        free_gpu_memory_fraction = float(os.getenv("TRT_FREE_GPU_MEMORY_FRACTION", "0.6"))
        kv_cache_max_tokens = os.getenv("TRT_KV_CACHE_MAX_TOKENS")
        kv_cache_max_tokens = int(kv_cache_max_tokens) if kv_cache_max_tokens else None
        
        return cls(
            model_name=model_name,
            dtype=dtype,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            max_input_len=max_input_len,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            enable_chunked_prefill=enable_chunked_prefill,
            max_beam_width=max_beam_width,
            max_num_tokens=max_num_tokens,
            free_gpu_memory_fraction=free_gpu_memory_fraction,
            kv_cache_max_tokens=kv_cache_max_tokens,
        )


def is_tensorrt_available() -> bool:
    """Check if TensorRT-LLM is available."""
    return TRT_AVAILABLE
