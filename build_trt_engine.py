#!/usr/bin/env python3
"""
TensorRT-LLM Engine Pre-Build Script for Orpheus TTS

This script pre-builds the TensorRT-LLM engine for the Orpheus model,
which is cached for subsequent runs. This avoids the 10-15 minute
build time on first API request.

Usage:
    python build_trt_engine.py [--model MODEL_NAME] [--dtype DTYPE]

Example:
    # Build with defaults from .env
    python build_trt_engine.py
    
    # Build with specific model
    python build_trt_engine.py --model canopylabs/orpheus-tts-0.1-finetune-prod
    
    # Build with FP8 quantization
    python build_trt_engine.py --dtype fp8

The engine will be cached in the HuggingFace cache directory and reused
by the FastAPI server.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_tensorrt_available():
    """Check if TensorRT-LLM is installed."""
    try:
        import tensorrt_llm
        logger.info(f"✅ TensorRT-LLM version: {tensorrt_llm.__version__}")
        return True
    except ImportError:
        logger.error("❌ TensorRT-LLM is not installed!")
        logger.error("Install with: pip install tensorrt-llm")
        logger.error("Requirements: CUDA 12.x, cuDNN 8.9+, TensorRT 10.x+")
        return False


def check_cuda_available():
    """Check if CUDA is available."""
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            cuda_version = torch.version.cuda
            logger.info(f"✅ CUDA available: {device_name} (CUDA {cuda_version})")
            return True
        else:
            logger.error("❌ CUDA is not available!")
            return False
    except ImportError:
        logger.error("❌ PyTorch is not installed!")
        return False


def build_engine(model_name: str, dtype: str, max_seq_len: int, max_batch_size: int):
    """
    Build and cache the TensorRT-LLM engine.
    
    Args:
        model_name: HuggingFace model name or local path
        dtype: Data type (bfloat16, float16, fp8)
        max_seq_len: Maximum sequence length
        max_batch_size: Maximum batch size
    """
    logger.info("=" * 60)
    logger.info("Building TensorRT-LLM Engine for Orpheus TTS")
    logger.info("=" * 60)
    logger.info(f"Model: {model_name}")
    logger.info(f"Dtype: {dtype}")
    logger.info(f"Max Sequence Length: {max_seq_len}")
    logger.info(f"Max Batch Size: {max_batch_size}")
    logger.info("=" * 60)
    
    try:
        from tensorrt_llm import LLM
        from tensorrt_llm.llmapi import KvCacheConfig
        
        logger.info("⏳ Starting engine build (this may take 10-15 minutes)...")
        logger.info("   The engine will be cached for future use.")
        
        # Read additional config from environment
        max_input_len = int(os.getenv("TRT_MAX_INPUT_LEN", "1024"))
        enable_chunked_prefill = os.getenv("TRT_ENABLE_CHUNKED_PREFILL", "true").lower() == "true"
        max_beam_width = int(os.getenv("TRT_MAX_BEAM_WIDTH", "1"))
        max_num_tokens = int(os.getenv("TRT_MAX_NUM_TOKENS", "8192"))
        free_gpu_memory_fraction = float(os.getenv("TRT_FREE_GPU_MEMORY_FRACTION", "0.6"))
        
        # Configure KV cache
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=free_gpu_memory_fraction,
        )
        
        # Build the engine
        engine = LLM(
            model=model_name,
            dtype=dtype,
            max_input_len=max_input_len,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            enable_chunked_prefill=enable_chunked_prefill,
            trust_remote_code=True,
            max_beam_width=max_beam_width,
            max_num_tokens=max_num_tokens,
            kv_cache_config=kv_cache_config,
        )
        
        logger.info("✅ Engine build complete!")
        logger.info("   The engine is now cached and will load quickly on next startup.")
        
        # Run a quick test to verify
        logger.info("⏳ Running verification test...")
        
        from tensorrt_llm import SamplingParams
        from transformers import AutoTokenizer
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Format a simple test prompt
        test_text = "tara: Hello, this is a test."
        
        sampling_params = SamplingParams(
            temperature=0.4,
            top_p=0.9,
            max_tokens=50,
            stop_token_ids=[128258],
            repetition_penalty=1.1,
        )
        
        # Generate a few tokens to verify
        result = None
        async def test_generate():
            nonlocal result
            async for output in engine.generate_async(
                test_text,
                sampling_params=sampling_params,
                streaming=True
            ):
                result = output
                break  # Just get first output
        
        import asyncio
        asyncio.run(test_generate())
        
        if result:
            logger.info("✅ Verification passed! Engine is working correctly.")
        else:
            logger.warning("⚠️ Verification returned no output (may still work)")
        
        # Cleanup
        logger.info("🔄 Cleaning up...")
        del engine
        
        logger.info("=" * 60)
        logger.info("✅ TensorRT-LLM engine build complete!")
        logger.info("   You can now start the FastAPI server with:")
        logger.info("   uvicorn fastapi_app:app --host 0.0.0.0 --port 8880")
        logger.info("=" * 60)
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Engine build failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Pre-build TensorRT-LLM engine for Orpheus TTS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Build with defaults from .env
    python build_trt_engine.py
    
    # Build with specific model
    python build_trt_engine.py --model canopylabs/orpheus-tts-0.1-finetune-prod
    
    # Build with FP8 for fastest inference
    python build_trt_engine.py --dtype fp8
    
    # Build with custom settings
    python build_trt_engine.py --model my-model --dtype bfloat16 --max-seq-len 4096
"""
    )
    
    # Load defaults from .env
    from dotenv import load_dotenv
    load_dotenv()
    
    parser.add_argument(
        "--model", "-m",
        default=os.getenv("TTS_MODEL_NAME", "canopylabs/orpheus-tts-0.1-finetune-prod"),
        help="HuggingFace model name or local path"
    )
    parser.add_argument(
        "--dtype", "-d",
        default=os.getenv("TTS_DTYPE", "bfloat16"),
        choices=["bfloat16", "float16", "fp8"],
        help="Data type for model weights"
    )
    parser.add_argument(
        "--max-seq-len", "-s",
        type=int,
        default=int(os.getenv("TRT_MAX_SEQ_LEN", "8192")),
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--max-batch-size", "-b",
        type=int,
        default=int(os.getenv("TRT_MAX_BATCH_SIZE", "4")),
        help="Maximum batch size"
    )
    
    args = parser.parse_args()
    
    # Check prerequisites
    logger.info("Checking prerequisites...")
    
    if not check_cuda_available():
        sys.exit(1)
    
    if not check_tensorrt_available():
        sys.exit(1)
    
    # Build the engine
    success = build_engine(
        model_name=args.model,
        dtype=args.dtype,
        max_seq_len=args.max_seq_len,
        max_batch_size=args.max_batch_size
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
