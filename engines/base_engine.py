"""
Abstract base class for Orpheus TTS inference engines.

This module provides a common interface for different inference backends
(TensorRT-LLM, vLLM) to ensure consistent API across implementations.
"""

import torch
import logging
from abc import ABC, abstractmethod
from typing import Optional, AsyncIterator
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


class BaseOrpheusEngine(ABC):
    """
    Abstract base class for Orpheus TTS inference engines.
    
    All engine implementations (TensorRT-LLM, vLLM) must implement this interface
    to provide consistent token generation capabilities.
    """
    
    # Orpheus-specific special tokens
    START_TOKEN_ID = 128259
    END_TOKEN_IDS = [128009, 128260, 128261, 128257]
    STOP_TOKEN_ID = 128258
    
    def __init__(
        self,
        model_name: str,
        dtype: torch.dtype = torch.bfloat16,
        # Unified generation parameters (TTS_* prefix in env)
        temperature: float = 0.4,
        top_p: float = 0.9,
        max_tokens: int = 4096,
        repetition_penalty: float = 1.1,
    ):
        """
        Initialize the base engine.
        
        Args:
            model_name: HuggingFace model name or local path
            dtype: Model data type (torch.bfloat16, torch.float16, torch.float32)
            temperature: Sampling temperature
            top_p: Top-p nucleus sampling threshold
            max_tokens: Maximum tokens to generate
            repetition_penalty: Penalty for repeated tokens
        """
        self.model_name = model_name
        self.dtype = dtype
        
        # Unified generation parameters
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.repetition_penalty = repetition_penalty
        
        # Load tokenizer (shared across all backends)
        self._tokenizer: Optional[AutoTokenizer] = None
        self._engine = None
    
    @property
    def tokenizer(self) -> AutoTokenizer:
        """Lazy-load tokenizer on first access."""
        if self._tokenizer is None:
            logger.info(f"Loading tokenizer from {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        return self._tokenizer
    
    # Alias for compatibility with orpheus_tts.OrpheusModel
    @property
    def tokeniser(self) -> AutoTokenizer:
        """Alias for tokenizer (British spelling for compatibility)."""
        return self.tokenizer
    
    @property
    def engine(self):
        """Return the underlying inference engine."""
        return self._engine
    
    def format_prompt(self, text: str, voice: str = "tara") -> str:
        """
        Format text prompt with voice and Orpheus special tokens.
        
        This is the standard Orpheus prompt format:
        [START_TOKEN] voice: text [END_TOKENS]
        
        Args:
            text: The text to synthesize
            voice: Voice name (tara, leah, jess, leo, dan, mia, zac, zoe)
            
        Returns:
            Formatted prompt string ready for tokenization
        """
        # Format: "voice: text"
        adapted_prompt = f"{voice}: {text}"
        
        # Tokenize the text
        prompt_tokens = self.tokenizer(adapted_prompt, return_tensors="pt")
        
        # Add Orpheus special tokens
        start_token = torch.tensor([[self.START_TOKEN_ID]], dtype=torch.int64)
        end_tokens = torch.tensor([self.END_TOKEN_IDS], dtype=torch.int64)
        
        # Concatenate: [START] + prompt_tokens + [END_TOKENS]
        all_input_ids = torch.cat([start_token, prompt_tokens.input_ids, end_tokens], dim=1)
        
        # Decode back to string for the engine
        prompt_string = self.tokenizer.decode(all_input_ids[0])
        
        return prompt_string
    
    @abstractmethod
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
        Generate tokens asynchronously for a given prompt.
        
        Args:
            prompt: Text to synthesize
            voice: Voice name
            request_id: Unique request identifier
            temperature: Override default temperature
            top_p: Override default top_p
            repetition_penalty: Override default repetition penalty
            max_tokens: Override default max tokens
            
        Returns:
            List of generated token strings
        """
        pass
    
    @abstractmethod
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
        
        Args:
            prompt: Text to synthesize
            voice: Voice name
            request_id: Unique request identifier
            temperature: Override default temperature
            top_p: Override default top_p
            repetition_penalty: Override default repetition penalty
            max_tokens: Override default max tokens
            
        Yields:
            Generated token strings as they become available
        """
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """
        Gracefully shutdown the inference engine.
        
        Implementations should release GPU memory and cleanup resources.
        """
        pass
    
    def get_effective_params(
        self,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> tuple[float, float, float, int]:
        """
        Get effective generation parameters, using provided values or defaults.
        
        Args:
            temperature: Optional temperature override
            top_p: Optional top_p override
            repetition_penalty: Optional repetition penalty override
            max_tokens: Optional max tokens override
            
        Returns:
            Tuple of (temperature, top_p, repetition_penalty, max_tokens)
        """
        return (
            temperature if temperature is not None else self.temperature,
            top_p if top_p is not None else self.top_p,
            repetition_penalty if repetition_penalty is not None else self.repetition_penalty,
            max_tokens if max_tokens is not None else self.max_tokens,
        )
    
    @classmethod
    def get_backend_name(cls) -> str:
        """Return the name of this backend (for logging/identification)."""
        return "base"
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name}, dtype={self.dtype})"
