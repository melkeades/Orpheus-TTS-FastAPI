"""
vLLM inference engine for Orpheus TTS.

This module provides a vLLM-based inference backend using AsyncLLMEngine.
It is the original backend for this project and provides broad compatibility.
"""

import os
import logging
from typing import Optional, AsyncIterator, Literal

import torch

from .base_engine import BaseOrpheusEngine

logger = logging.getLogger(__name__)

# vLLM imports
try:
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    AsyncEngineArgs = None
    AsyncLLMEngine = None
    SamplingParams = None
    logger.warning("vLLM not installed. Install with: pip install vllm")


class VLLMOrpheusEngine(BaseOrpheusEngine):
    """
    vLLM-based inference engine for Orpheus TTS.
    
    Uses vLLM's AsyncLLMEngine for efficient batched inference with:
    - Continuous batching
    - PagedAttention for memory efficiency
    - FP8 quantization support
    
    Environment Variables (VLLM_* prefix for vLLM-specific):
        VLLM_MAX_MODEL_LEN: Maximum sequence length (default: 8192)
        VLLM_TENSOR_PARALLEL_SIZE: Number of GPUs for tensor parallelism (default: 1)
        VLLM_GPU_MEMORY_UTILIZATION: GPU memory fraction (default: 0.9)
        VLLM_MAX_NUM_SEQS: Maximum concurrent sequences (default: 64)
        VLLM_ENABLE_CHUNKED_PREFILL: Enable chunked prefill (default: True)
        VLLM_ENABLE_PREFIX_CACHING: Enable prefix caching (default: True)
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
        # vLLM-specific parameters
        max_model_len: int = 8192,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_num_seqs: int = 64,
        enable_chunked_prefill: bool = True,
        enable_prefix_caching: bool = True,
    ):
        """
        Initialize vLLM engine.
        
        Args:
            model_name: HuggingFace model name or local path
            dtype: Model data type (bfloat16, float16, float32)
            temperature: Sampling temperature
            top_p: Top-p nucleus sampling
            max_tokens: Maximum tokens to generate per request
            repetition_penalty: Repetition penalty
            max_model_len: Maximum total sequence length
            tensor_parallel_size: Number of GPUs for parallelism
            gpu_memory_utilization: GPU memory fraction to use
            max_num_seqs: Maximum concurrent sequences
            enable_chunked_prefill: Enable chunked prefill
            enable_prefix_caching: Enable KV cache prefix sharing
        """
        if not VLLM_AVAILABLE:
            raise ImportError(
                "vLLM is not installed. Install with:\n"
                "  pip install vllm"
            )
        
        super().__init__(
            model_name=model_name,
            dtype=dtype,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
        )
        
        # vLLM-specific parameters
        self.max_model_len = max_model_len
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_num_seqs = max_num_seqs
        self.enable_chunked_prefill = enable_chunked_prefill
        self.enable_prefix_caching = enable_prefix_caching
        
        # Initialize engine
        self._engine = self._setup_engine()
        
        logger.info(
            f"vLLM engine initialized: model={model_name}, dtype={dtype}, "
            f"max_model_len={max_model_len}, gpu_mem={gpu_memory_utilization}"
        )
    
    def _get_vllm_dtype(self) -> Literal["auto", "half", "float16", "bfloat16", "float", "float32"]:
        """Convert torch dtype to vLLM dtype literal."""
        # Handle string dtype from env
        if isinstance(self.dtype, str):
            dtype_str = self.dtype.lower()
            if dtype_str in ("bf16", "bfloat16"):
                return "bfloat16"
            elif dtype_str in ("fp16", "float16", "half"):
                return "float16"
            elif dtype_str in ("fp32", "float32"):
                return "float32"
            elif dtype_str in ("fp8", "float8"):
                # FP8 models in vLLM typically use auto
                return "auto"
            return "bfloat16"
        
        # Handle torch dtype
        dtype_map = {
            torch.bfloat16: "bfloat16",
            torch.float16: "float16",
            torch.float32: "float32",
        }
        return dtype_map.get(self.dtype, "bfloat16")
    
    def _setup_engine(self) -> "AsyncLLMEngine":
        """Create and configure the vLLM AsyncLLMEngine."""
        vllm_dtype = self._get_vllm_dtype()
        
        logger.info(f"Building vLLM engine (dtype={vllm_dtype})...")
        
        engine_args = AsyncEngineArgs(
            enforce_eager=False,
            model=self.model_name,
            dtype=vllm_dtype,
            max_model_len=self.max_model_len,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            enable_chunked_prefill=self.enable_chunked_prefill,
            enable_prefix_caching=self.enable_prefix_caching,
            max_num_seqs=self.max_num_seqs,
        )
        
        engine = AsyncLLMEngine.from_engine_args(engine_args)
        
        logger.info("vLLM engine ready")
        return engine
    
    def _create_sampling_params(
        self,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> "SamplingParams":
        """Create vLLM SamplingParams with effective parameters."""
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
        Generate tokens asynchronously using vLLM.
        
        Collects all tokens and returns as a list.
        """
        prompt_string = self.format_prompt(prompt, voice)
        sampling_params = self._create_sampling_params(
            temperature, top_p, repetition_penalty, max_tokens
        )
        
        logger.debug(
            f"vLLM generate: request_id={request_id}, temp={sampling_params.temperature}, "
            f"top_p={sampling_params.top_p}, max_tokens={sampling_params.max_tokens}"
        )
        
        tokens = []
        async for result in self._engine.generate(
            prompt=prompt_string,
            sampling_params=sampling_params,
            request_id=request_id
        ):
            tokens.append(result.outputs[0].text)
        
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
        
        Yields tokens as they are generated.
        """
        prompt_string = self.format_prompt(prompt, voice)
        sampling_params = self._create_sampling_params(
            temperature, top_p, repetition_penalty, max_tokens
        )
        
        logger.debug(
            f"vLLM streaming generate: request_id={request_id}, temp={sampling_params.temperature}"
        )
        
        async for result in self._engine.generate(
            prompt=prompt_string,
            sampling_params=sampling_params,
            request_id=request_id
        ):
            yield result.outputs[0].text
    
    async def shutdown(self) -> None:
        """Shutdown the vLLM engine and release resources."""
        logger.info("Shutting down vLLM engine...")
        
        if self._engine is not None:
            try:
                # vLLM AsyncLLMEngine shutdown
                if hasattr(self._engine, 'shutdown'):
                    await self._engine.shutdown()
                elif hasattr(self._engine, 'abort_all_requests'):
                    await self._engine.abort_all_requests()
            except Exception as e:
                logger.warning(f"Error during vLLM shutdown: {e}")
            
            self._engine = None
        
        logger.info("vLLM engine shutdown complete")
    
    @classmethod
    def get_backend_name(cls) -> str:
        """Return the backend name."""
        return "vllm"
    
    @classmethod
    def from_env(cls) -> "VLLMOrpheusEngine":
        """
        Create vLLM engine from environment variables.
        
        Reads both unified TTS_* parameters and VLLM_* specific parameters.
        """
        # Unified generation parameters (TTS_* prefix)
        model_name = os.getenv("TTS_MODEL_NAME", "canopylabs/orpheus-tts-0.1-finetune-prod")
        
        # Handle dtype
        dtype_str = os.getenv("TTS_DTYPE", "bfloat16").lower()
        if dtype_str in ("bf16", "bfloat16"):
            dtype = torch.bfloat16
        elif dtype_str in ("fp16", "float16", "half"):
            dtype = torch.float16
        elif dtype_str in ("fp32", "float32"):
            dtype = torch.float32
        elif dtype_str in ("fp8", "float8"):
            dtype = "fp8"  # Pass as string for special handling
        else:
            dtype = torch.bfloat16
        
        temperature = float(os.getenv("TTS_TEMPERATURE", "0.4"))
        top_p = float(os.getenv("TTS_TOP_P", "0.9"))
        max_tokens = int(os.getenv("TTS_MAX_TOKENS", "4096"))
        repetition_penalty = float(os.getenv("TTS_REPETITION_PENALTY", "1.1"))
        
        # vLLM-specific parameters (VLLM_* prefix)
        # Also support legacy TTS_* names for backwards compatibility
        max_model_len = int(os.getenv("VLLM_MAX_MODEL_LEN", os.getenv("TTS_MAX_MODEL_LEN", "8192")))
        tensor_parallel_size = int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", os.getenv("TTS_TENSOR_PARALLEL_SIZE", "1")))
        gpu_memory_utilization = float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", os.getenv("TTS_GPU_MEMORY_UTILIZATION", "0.9")))
        max_num_seqs = int(os.getenv("VLLM_MAX_NUM_SEQS", os.getenv("TTS_MAX_NUM_SEQS", "64")))
        enable_chunked_prefill = os.getenv("VLLM_ENABLE_CHUNKED_PREFILL", "true").lower() == "true"
        enable_prefix_caching = os.getenv("VLLM_ENABLE_PREFIX_CACHING", "true").lower() == "true"
        
        return cls(
            model_name=model_name,
            dtype=dtype,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            max_model_len=max_model_len,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            enable_chunked_prefill=enable_chunked_prefill,
            enable_prefix_caching=enable_prefix_caching,
        )


def is_vllm_available() -> bool:
    """Check if vLLM is available."""
    return VLLM_AVAILABLE
