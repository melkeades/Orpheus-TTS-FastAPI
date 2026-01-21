"""
Engine factory for Orpheus TTS inference backends.

This module provides a unified interface for creating inference engines
based on the TTS_BACKEND environment variable.
"""

import os
import logging
from typing import Literal, Union

from .base_engine import BaseOrpheusEngine

logger = logging.getLogger(__name__)

# Type alias for backend names
BackendType = Literal["tensorrt", "vllm", "auto"]


def get_engine_type() -> str:
    """
    Get the configured engine type from environment.
    
    Returns the value of TTS_BACKEND env var, defaulting to "tensorrt".
    """
    return os.getenv("TTS_BACKEND", "tensorrt").lower()


def is_backend_available(backend: str) -> bool:
    """
    Check if a specific backend is available (installed).
    
    Args:
        backend: Backend name ("tensorrt" or "vllm")
        
    Returns:
        True if the backend is installed and available
    """
    if backend == "tensorrt":
        from .trt_engine import is_tensorrt_available
        return is_tensorrt_available()
    elif backend == "vllm":
        from .vllm_engine import is_vllm_available
        return is_vllm_available()
    return False


def create_engine(backend: BackendType = "auto") -> BaseOrpheusEngine:
    """
    Create an inference engine based on the specified backend.
    
    This is the main factory function for creating TTS inference engines.
    It reads configuration from environment variables and creates the
    appropriate engine instance.
    
    Args:
        backend: Which backend to use:
            - "tensorrt": Use TensorRT-LLM (fastest, requires TRT installation)
            - "vllm": Use vLLM (broad compatibility)
            - "auto": Use TTS_BACKEND env var (default: "tensorrt"), 
                      with automatic fallback to vLLM if TensorRT unavailable
    
    Returns:
        Configured engine instance (TensorRTOrpheusEngine or VLLMOrpheusEngine)
        
    Raises:
        ImportError: If the requested backend is not installed
        ValueError: If an unknown backend is specified
        
    Example:
        >>> engine = create_engine()  # Uses TTS_BACKEND env or auto-selects
        >>> engine = create_engine("vllm")  # Force vLLM backend
    """
    # Resolve "auto" to the configured or default backend
    if backend == "auto":
        backend = get_engine_type()
    
    backend = backend.lower()
    
    logger.info(f"Creating inference engine with backend: {backend}")
    
    if backend == "tensorrt":
        from .trt_engine import TensorRTOrpheusEngine, is_tensorrt_available
        
        if not is_tensorrt_available():
            # Check if vLLM is available as fallback
            from .vllm_engine import is_vllm_available
            
            if is_vllm_available():
                logger.warning(
                    "TensorRT-LLM not available, falling back to vLLM. "
                    "Install tensorrt-llm for better performance."
                )
                from .vllm_engine import VLLMOrpheusEngine
                return VLLMOrpheusEngine.from_env()
            else:
                raise ImportError(
                    "Neither TensorRT-LLM nor vLLM is available. "
                    "Please install one of them:\n"
                    "  pip install tensorrt-llm  # Recommended for NVIDIA GPUs\n"
                    "  pip install vllm          # Alternative backend"
                )
        
        return TensorRTOrpheusEngine.from_env()
    
    elif backend == "vllm":
        from .vllm_engine import VLLMOrpheusEngine, is_vllm_available
        
        if not is_vllm_available():
            raise ImportError(
                "vLLM is not available. Install with:\n"
                "  pip install vllm"
            )
        
        return VLLMOrpheusEngine.from_env()
    
    else:
        raise ValueError(
            f"Unknown backend: {backend}. "
            f"Supported backends: 'tensorrt', 'vllm', 'auto'"
        )


def get_available_backends() -> list[str]:
    """
    Get list of available (installed) backends.
    
    Returns:
        List of backend names that are installed and available
    """
    available = []
    
    if is_backend_available("tensorrt"):
        available.append("tensorrt")
    
    if is_backend_available("vllm"):
        available.append("vllm")
    
    return available


def get_default_backend() -> str:
    """
    Get the recommended default backend based on availability.
    
    Prefers TensorRT-LLM for performance, falls back to vLLM.
    
    Returns:
        Backend name string
    """
    if is_backend_available("tensorrt"):
        return "tensorrt"
    elif is_backend_available("vllm"):
        return "vllm"
    else:
        return "none"
