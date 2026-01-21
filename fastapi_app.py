from typing import Optional, Literal
import time
import logging
import os
import uuid
import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.responses import FileResponse, StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import torch
import uvicorn

# Force V0 engine to avoid async issues
os.environ["VLLM_USE_V1"] = "0"

from dotenv import load_dotenv

# Import our new modules
from audio_decoder import initialize_snac_model, shutdown_snac_model, tokens_decoder
from audio_generator import (
    OrpheusModelExtended, 
    generate_speech_tokens_direct, 
    generate_speech_chunks,
    tokens_to_audio_file
)
from text_processor import split_text_into_sentences, create_batches

load_dotenv()

def get_dtype_from_string(dtype_str: str) -> torch.dtype:
    """Convert string to torch dtype"""
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "bf16": torch.bfloat16,  # alias
        "fp16": torch.float16,  # alias
        "fp8": torch.float8_e4m3fn,  # alias
        "fp32": torch.float32,  # alias
    }
    dtype_str = dtype_str.lower()
    if dtype_str not in dtype_map:
        logger.info(f"Unknown dtype '{dtype_str}', defaulting to bfloat16")
        return torch.bfloat16
    return dtype_map[dtype_str]

# Model Configuration
MODEL_NAME = os.getenv("TTS_MODEL_NAME", "canopylabs/orpheus-tts-0.1-finetune-prod")
DTYPE = get_dtype_from_string(os.getenv("TTS_DTYPE", "bfloat16"))
MAX_MODEL_LEN = int(os.getenv("TTS_MAX_MODEL_LEN", "8192"))
TENSOR_PARALLEL_SIZE = int(os.getenv("TTS_TENSOR_PARALLEL_SIZE", "1"))
GPU_MEMORY_UTILIZATION = float(os.getenv("TTS_GPU_MEMORY_UTILIZATION", "0.9"))
MAX_NUM_SEQS = int(os.getenv("TTS_MAX_NUM_SEQS", "32"))

# Performance Configuration  
MAX_WORKERS = int(os.getenv("TTS_MAX_WORKERS", "16"))

# SNAC Configuration
SNAC_DEVICE = os.getenv("SNAC_DEVICE", "cuda")

# Generation Parameters (defaults)
DEFAULT_TEMPERATURE = float(os.getenv("TTS_TEMPERATURE", "0.2"))
DEFAULT_TOP_P = float(os.getenv("TTS_TOP_P", "0.9"))
DEFAULT_REPETITION_PENALTY = float(os.getenv("TTS_REPETITION_PENALTY", "1.1"))
DEFAULT_MAX_TOKENS = int(os.getenv("TTS_MAX_TOKENS", "4096"))

# Logging Configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# Setup logging
logging.basicConfig(level=getattr(logging, LOG_LEVEL))
logger = logging.getLogger(__name__)

# Log configuration on startup
logger.info("🔧 Configuration loaded:")
logger.info(f"   Model: {MODEL_NAME}")
logger.info(f"   Dtype: {DTYPE}")
logger.info(f"   Max Model Length: {MAX_MODEL_LEN}")
logger.info(f"   Tensor Parallel Size: {TENSOR_PARALLEL_SIZE}")
logger.info(f"   GPU Memory Utilization: {GPU_MEMORY_UTILIZATION}")
logger.info(f"   Max Workers: {MAX_WORKERS}")
logger.info(f"   SNAC Device: {SNAC_DEVICE}")
logger.info(f"   Temperature: {DEFAULT_TEMPERATURE}")
logger.info(f"   Top P: {DEFAULT_TOP_P}")
logger.info(f"   Repetition Penalty: {DEFAULT_REPETITION_PENALTY}")
logger.info(f"   Max Tokens: {DEFAULT_MAX_TOKENS}")
logger.info(f"   Max Num Sequences: {MAX_NUM_SEQS}")

# Global engine variable
engine = None
executor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager for startup and shutdown events"""
    # Startup
    logger.info("🚀 Loading Orpheus TTS model...")
    global engine, executor

    # Load SNAC model for audio decoding
    initialize_snac_model(device=SNAC_DEVICE)

    # Load Orpheus TTS model
    engine = OrpheusModelExtended(
        model_name=MODEL_NAME,
        dtype=DTYPE,
        max_model_len=MAX_MODEL_LEN,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_num_seqs=MAX_NUM_SEQS
    )
    
    # Create thread pool executor for file I/O only (no more token decoding)
    executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    
    logger.info("✅ Model loaded successfully!")
    
    # Create outputs directory
    os.makedirs("outputs", exist_ok=True)
    logger.info("📁 Created outputs directory")
    
    # Create debug audio directory for edge case analysis
    os.makedirs("debug_audio_errors", exist_ok=True)
    logger.info("📁 Created debug_audio_errors directory for edge case logging")
    
    # Create success logging directory for debugging and parameter tuning
    os.makedirs("debug_audio_success", exist_ok=True)
    logger.info("📁 Created debug_audio_success directory for successful request logging")
    
    yield
    
    # Shutdown
    logger.info("🔄 Shutting down Orpheus TTS model...")
    if executor:
        executor.shutdown(wait=True)
    shutdown_snac_model()
    engine = None
    executor = None
    logger.info("✅ Shutdown complete!")

app = FastAPI(
    title="Orpheus TTS API",
    description="OpenAI-compatible Text-to-Speech API using Orpheus TTS",
    version="1.0.0",
    lifespan=lifespan
)

# Create static directory if it doesn't exist (needed before mount)
os.makedirs("static", exist_ok=True)

# Mount static files directory
app.mount("/static", StaticFiles(directory="static"), name="static")

# Add CORS middleware for web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure as needed for security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add timeout middleware for long-running requests
@app.middleware("http")
async def timeout_middleware(request: Request, call_next):
    """Middleware to handle long-running requests with extended timeout"""
    start_time = time.time()
    
    # Set extended timeout for TTS endpoints
    if request.url.path.startswith("/v1/audio/"):
        # For TTS endpoints, set a much longer timeout (10 minutes)
        timeout = 600.0
    else:
        # For other endpoints, use default timeout (30 seconds)
        timeout = 30.0
    
    try:
        # Process request with timeout
        response = await asyncio.wait_for(call_next(request), timeout=timeout)
        
        # Log request duration
        process_time = time.time() - start_time
        # logger.info(f"Request {request.method} {request.url.path} completed in {process_time:.2f}s")
        
        return response
    
    except asyncio.TimeoutError:
        logger.error(f"Request {request.method} {request.url.path} timed out after {timeout}s")
        raise HTTPException(
            status_code=504,
            detail={
                "error": "timeout_error",
                "message": f"Request timed out after {timeout} seconds",
                "type": "server_error",
            }
        )
    except Exception as e:
        process_time = time.time() - start_time
        logger.error(f"Request {request.method} {request.url.path} failed after {process_time:.2f}s: {e}")
        raise

# OpenAI-compatible request models
class SpeechRequest(BaseModel):
    model: Literal["orpheus"] = Field(default="orpheus", description="The TTS model to use")
    input: str = Field(..., description="The text to generate audio for", max_length=4096)
    voice: Literal["tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"] = Field(
        default="tara", 
        description="The voice to use for generation"
    )
    response_format: Literal["wav", "pcm"] = Field(
        default="wav", 
        description="The format of the audio output. Use 'pcm' for streaming."
    )
    speed: float = Field(default=1.0, ge=0.25, le=4.0, description="The speed of the generated audio")
    stream: bool = Field(default=False, description="If true, audio is streamed as raw PCM chunks")
    
    # Optional sampling parameters (will use environment defaults if not specified)
    temperature: Optional[float] = Field(
        default=None, 
        ge=0.0, 
        le=2.0, 
        description="Temperature for sampling (0.0 to 2.0). Uses environment default if not specified."
    )
    top_p: Optional[float] = Field(
        default=None, 
        ge=0.0, 
        le=1.0, 
        description="Top-p for nucleus sampling (0.0 to 1.0). Uses environment default if not specified."
    )
    repetition_penalty: Optional[float] = Field(
        default=None, 
        ge=0.5, 
        le=2.0, 
        description="Repetition penalty (0.5 to 2.0). Uses environment default if not specified."
    )
    max_tokens: Optional[int] = Field(
        default=None, 
        ge=100, 
        le=8192, 
        description="Maximum tokens to generate. Uses environment default if not specified."
    )

def cleanup_file(file_path: str) -> None:
    """Clean up a single file after serving"""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            # logger.info(f"Cleaned up file: {file_path}")
    except Exception as e:
        logger.info(f"Failed to cleanup file {file_path}: {e}")

async def stream_audio_generator(text: str, voice: str, temperature: Optional[float], 
                                  top_p: Optional[float], repetition_penalty: Optional[float], 
                                  max_tokens: Optional[int]):
    """
    Async generator that yields raw PCM audio chunks in real-time.
    Uses the vLLM engine to generate tokens and decodes them to audio on-the-fly.
    """
    import torch
    from vllm import SamplingParams
    from audio_decoder import turn_token_into_id, convert_to_audio, TokenParsingError, TokenFormatError
    
    # Format prompt
    adapted_prompt = f"{voice}: {text}"
    prompt_tokens = engine.tokeniser(adapted_prompt, return_tensors="pt")
    start_token = torch.tensor([[128259]], dtype=torch.int64)
    end_tokens = torch.tensor([[128009, 128260, 128261, 128257]], dtype=torch.int64)
    all_input_ids = torch.cat([start_token, prompt_tokens.input_ids, end_tokens], dim=1)
    prompt_string = engine.tokeniser.decode(all_input_ids[0])
    
    # Use provided parameters or fall back to defaults
    temp = temperature if temperature is not None else DEFAULT_TEMPERATURE
    top_p_val = top_p if top_p is not None else DEFAULT_TOP_P
    rep_penalty = repetition_penalty if repetition_penalty is not None else DEFAULT_REPETITION_PENALTY
    max_tok = max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS
    
    sampling_params = SamplingParams(
        temperature=temp,
        top_p=top_p_val,
        max_tokens=max_tok,
        stop_token_ids=[128258],
        repetition_penalty=rep_penalty,
    )
    
    request_id = f"stream-{uuid.uuid4().hex[:8]}"
    
    # Token buffer for audio decoding
    buffer = []
    count = 0
    
    # Generate and stream tokens
    async for result in engine.engine.generate(prompt=prompt_string, sampling_params=sampling_params, request_id=request_id):
        token_string = result.outputs[0].text
        
        try:
            token_id = turn_token_into_id(token_string, count)
            
            if token_id > 0:
                buffer.append(token_id)
                count += 1
                
                # Process buffer when we have enough tokens (every 7 tokens after initial 28)
                if count % 7 == 0 and count > 27:
                    buffer_to_proc = buffer[-28:]
                    try:
                        audio_samples = convert_to_audio(buffer_to_proc, count)
                        if audio_samples is not None:
                            yield audio_samples
                    except Exception as e:
                        logger.warning(f"Audio conversion error at count {count}: {e}")
                        continue
                        
        except (TokenParsingError, TokenFormatError):
            # Skip invalid tokens
            continue

@app.post("/v1/audio/speech")
async def create_speech(request: SpeechRequest, background_tasks: BackgroundTasks):
    """
    Create speech from text using OpenAI-compatible API.
    
    Generates audio from the input text using the Orpheus TTS model.
    Automatically chunks long text and combines audio at token level for seamless playback.
    Returns audio file in WAV format, or streams raw PCM if stream=True.
    
    Features:
    - Automatic text chunking for long inputs
    - Token-level audio combination for seamless playback
    - Fully async processing with no threading overhead
    - Intelligent retry logic for audio decoding errors
    - Detailed logging of chunk processing and retry statistics
    - Configurable retry attempts and delays
    - Real-time streaming support with stream=True
    """
    try:
        # logger.info(f"Got request: {request.input}")
        
        # Validate input
        if not request.input.strip():
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "validation_error",
                    "message": "Input text cannot be empty",
                    "type": "invalid_request_error",
                }
            )

        # Handle streaming mode
        if request.stream:
            # Return streaming response with raw PCM audio
            return StreamingResponse(
                stream_audio_generator(
                    request.input, 
                    request.voice,
                    request.temperature,
                    request.top_p,
                    request.repetition_penalty,
                    request.max_tokens
                ),
                media_type="audio/pcm",
                headers={
                    "Content-Type": "audio/pcm",
                    "X-Audio-Sample-Rate": "24000",
                    "X-Audio-Channels": "1",
                    "X-Audio-Bits-Per-Sample": "16",
                    "Transfer-Encoding": "chunked"
                }
            )

        # logger.info(f"Processing TTS request: {len(request.input)} chars, voice: {request.voice}")

        # Generate unique filename
        unique_id = uuid.uuid4()
        output_path = f"outputs/{request.voice}_{unique_id}.wav"
        
        # Generate speech
        start_time = time.time()
        try:
            if len(request.input) > 500:
                # Split the text into sentences
                sentences = split_text_into_sentences(request.input)
                # logger.info(f"Split text into {len(sentences)} segments")
                
                # Create batches by combining sentences up to max_batch_chars
                batches = create_batches(sentences, max_batch_chars=500)
                # logger.info(f"Created {len(batches)} batches for processing")
                
                # Generate tokens for all chunks and combine them
                combined_tokens, metadata = await generate_speech_chunks(
                    engine, batches, request.voice, 
                    request.temperature, request.top_p, 
                    request.repetition_penalty, request.max_tokens,
                    DEFAULT_TEMPERATURE, DEFAULT_TOP_P, DEFAULT_REPETITION_PENALTY, DEFAULT_MAX_TOKENS,
                    executor
                )

                # Convert combined tokens to audio file
                if executor is None:
                    raise HTTPException(status_code=500, detail="Executor not initialized")
                file_stats = await tokens_to_audio_file(combined_tokens, output_path, executor)

                # Log detailed results including retry statistics
                retry_stats = metadata.get("retry_stats", {})
                # logger.info(f"Chunked processing complete - Total attempts: {retry_stats.get('total_attempts', 0)}, "
                #            f"Total retries: {retry_stats.get('total_retries', 0)}, "
                #            f"Failed chunks: {retry_stats.get('failed_chunks', 0)}")
            else:
                # Single processing for shorter text using direct async access
                token_chunks, metadata = await generate_speech_tokens_direct(
                    engine, request.input, request.voice, 
                    request.temperature, request.top_p, 
                    request.repetition_penalty, request.max_tokens,
                    DEFAULT_TEMPERATURE, DEFAULT_TOP_P, DEFAULT_REPETITION_PENALTY, DEFAULT_MAX_TOKENS,
                    executor
                )
                
                # Convert tokens to audio file
                if executor is None:
                    raise HTTPException(status_code=500, detail="Executor not initialized")
                file_stats = await tokens_to_audio_file(token_chunks, output_path, executor)
                
                # Combine metadata
                result = {**metadata, **file_stats}
                
                # Log single processing results including retry information
                attempts = metadata.get("attempts", 1)
                retries = metadata.get("retries", 0)
                # logger.info(f"Single processing complete - Duration: {file_stats['duration_seconds']:.2f}s, "
                #            f"Attempts: {attempts}, Retries: {retries}")
                
        except Exception as e:
            logger.error(f"Error during TTS generation: {e}")
            raise HTTPException(
                status_code=500, 
                detail={
                    "error": "processing_error",
                    "message": f"TTS generation failed: {str(e)}",
                    "type": "server_error",
                }
            )
        
        end_time = time.time()
        generation_time = round(end_time - start_time, 2)
        
        # Verify the output file was created
        if not os.path.exists(output_path):
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "processing_error", 
                    "message": "Audio file generation failed",
                    "type": "server_error",
                }
            )
        
        # logger.info(f"TTS generation completed in {generation_time}s, returning file: {output_path}")
        
        # Schedule file cleanup after response is sent
        background_tasks.add_task(cleanup_file, output_path)
        
        # Return audio file
        return FileResponse(
            path=output_path,
            media_type="audio/wav",
            filename=f"{request.voice}_{unique_id}.wav",
            headers={
                "Content-Disposition": f"attachment; filename={request.voice}_{unique_id}.wav"
            }
        )
    
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except ValueError as e:
        # Handle validation errors
        logger.info(f"Validation error: {str(e)}")
        raise HTTPException(
            status_code=400,
            detail={
                "error": "validation_error",
                "message": str(e),
                "type": "invalid_request_error",
            }
        )
    except Exception as e:
        # Handle unexpected errors
        logger.error(f"Unexpected error in speech generation: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "internal_error",
                "message": "An unexpected error occurred",
                "type": "server_error",
            }
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": engine is not None,
        "timestamp": time.time()
    }

# HTML frontend for testing streaming TTS
TTS_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Orpheus TTS - Realtime Audio Streaming</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            color: #e4e4e4;
            padding: 20px;
        }
        .container {
            max-width: 800px;
            margin: 0 auto;
        }
        h1 {
            text-align: center;
            margin-bottom: 30px;
            color: #00d9ff;
            font-size: 2.5rem;
        }
        .card {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 30px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        label {
            display: block;
            margin-bottom: 8px;
            font-weight: 500;
            color: #a0a0a0;
        }
        textarea {
            width: 100%;
            height: 150px;
            padding: 15px;
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 8px;
            background: rgba(0, 0, 0, 0.3);
            color: #fff;
            font-size: 16px;
            resize: vertical;
            margin-bottom: 20px;
        }
        textarea:focus {
            outline: none;
            border-color: #00d9ff;
        }
        .controls {
            display: flex;
            gap: 20px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }
        .control-group {
            flex: 1;
            min-width: 150px;
        }
        select {
            width: 100%;
            padding: 12px;
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 8px;
            background: rgba(0, 0, 0, 0.3);
            color: #fff;
            font-size: 14px;
            cursor: pointer;
        }
        select:focus {
            outline: none;
            border-color: #00d9ff;
        }
        .btn {
            width: 100%;
            padding: 15px 30px;
            border: none;
            border-radius: 8px;
            font-size: 18px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
        }
        .btn-primary {
            background: linear-gradient(135deg, #00d9ff 0%, #00a8cc 100%);
            color: #000;
        }
        .btn-primary:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 10px 30px rgba(0, 217, 255, 0.3);
        }
        .btn-primary:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        .btn-stop {
            background: linear-gradient(135deg, #ff4757 0%, #c0392b 100%);
            color: #fff;
            margin-top: 10px;
        }
        .status {
            margin-top: 20px;
            padding: 15px;
            border-radius: 8px;
            background: rgba(0, 0, 0, 0.2);
            text-align: center;
        }
        .status.streaming {
            background: rgba(0, 217, 255, 0.1);
            border: 1px solid rgba(0, 217, 255, 0.3);
        }
        .status.error {
            background: rgba(255, 71, 87, 0.1);
            border: 1px solid rgba(255, 71, 87, 0.3);
        }
        .visualizer {
            margin-top: 20px;
            height: 60px;
            background: rgba(0, 0, 0, 0.3);
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 3px;
            overflow: hidden;
        }
        .bar {
            width: 4px;
            background: #00d9ff;
            border-radius: 2px;
            transition: height 0.1s ease;
        }
        .info {
            margin-top: 20px;
            font-size: 12px;
            color: #666;
            text-align: center;
        }
        .stats {
            display: flex;
            justify-content: space-around;
            margin-top: 15px;
            padding: 10px;
            background: rgba(0, 0, 0, 0.2);
            border-radius: 8px;
        }
        .stat {
            text-align: center;
        }
        .stat-value {
            font-size: 1.5rem;
            font-weight: bold;
            color: #00d9ff;
        }
        .stat-label {
            font-size: 0.8rem;
            color: #666;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎙️ Orpheus TTS</h1>
        <div class="card">
            <label for="text">Enter text to synthesize:</label>
            <textarea id="text" placeholder="Type or paste your text here... Try adding emotion tags like <laugh> or <sigh> for expressive speech!">Hello! Welcome to Orpheus Text to Speech. This is a demonstration of real-time audio streaming directly to your browser.</textarea>
            
            <div class="controls">
                <div class="control-group">
                    <label for="voice">Voice:</label>
                    <select id="voice">
                        <option value="tara">Tara (Female)</option>
                        <option value="leah">Leah (Female)</option>
                        <option value="jess">Jess (Female)</option>
                        <option value="mia">Mia (Female)</option>
                        <option value="zoe">Zoe (Female)</option>
                        <option value="leo">Leo (Male)</option>
                        <option value="dan">Dan (Male)</option>
                        <option value="zac">Zac (Male)</option>
                    </select>
                </div>
                <div class="control-group">
                    <label for="mode">Mode:</label>
                    <select id="mode">
                        <option value="stream">Streaming (Realtime)</option>
                        <option value="full">Full Audio (WAV)</option>
                    </select>
                </div>
            </div>
            
            <button id="generateBtn" class="btn btn-primary">🎵 Generate Speech</button>
            <button id="stopBtn" class="btn btn-stop" style="display: none;">⏹️ Stop</button>
            
            <div id="status" class="status" style="display: none;"></div>
            
            <div class="visualizer" id="visualizer" style="display: none;">
            </div>
            
            <div class="stats" id="stats" style="display: none;">
                <div class="stat">
                    <div class="stat-value" id="bytesReceived">0</div>
                    <div class="stat-label">KB Received</div>
                </div>
                <div class="stat">
                    <div class="stat-value" id="latency">-</div>
                    <div class="stat-label">First Byte (ms)</div>
                </div>
                <div class="stat">
                    <div class="stat-value" id="duration">0.0</div>
                    <div class="stat-label">Duration (s)</div>
                </div>
            </div>
            
            <div class="info">
                <p>Audio: 24kHz, 16-bit PCM, Mono | Model: Orpheus TTS</p>
            </div>
        </div>
    </div>

    <script>
        const SAMPLE_RATE = 24000;
        const CHANNELS = 1;
        const BYTES_PER_SAMPLE = 2; // 16-bit
        
        let audioContext = null;
        let isPlaying = false;
        let abortController = null;
        let scheduledTime = 0;
        let totalBytesReceived = 0;
        let startTime = 0;
        let firstByteTime = null;
        let analyser = null;
        let visualizerBars = [];
        let animationId = null;
        
        // Initialize visualizer bars
        function initVisualizer() {
            const visualizer = document.getElementById('visualizer');
            visualizer.innerHTML = '';
            visualizerBars = [];
            for (let i = 0; i < 64; i++) {
                const bar = document.createElement('div');
                bar.className = 'bar';
                bar.style.height = '4px';
                visualizer.appendChild(bar);
                visualizerBars.push(bar);
            }
        }
        
        function updateVisualizer() {
            if (!analyser || !isPlaying) return;
            
            const dataArray = new Uint8Array(analyser.frequencyBinCount);
            analyser.getByteFrequencyData(dataArray);
            
            const step = Math.floor(dataArray.length / visualizerBars.length);
            for (let i = 0; i < visualizerBars.length; i++) {
                const value = dataArray[i * step];
                const height = Math.max(4, (value / 255) * 56);
                visualizerBars[i].style.height = height + 'px';
            }
            
            animationId = requestAnimationFrame(updateVisualizer);
        }
        
        function updateStats() {
            document.getElementById('bytesReceived').textContent = (totalBytesReceived / 1024).toFixed(1);
            if (firstByteTime) {
                document.getElementById('latency').textContent = firstByteTime;
            }
            const duration = totalBytesReceived / (SAMPLE_RATE * BYTES_PER_SAMPLE);
            document.getElementById('duration').textContent = duration.toFixed(1);
        }
        
        function setStatus(message, type = '') {
            const status = document.getElementById('status');
            status.style.display = 'block';
            status.textContent = message;
            status.className = 'status ' + type;
        }
        
        async function generateSpeech() {
            const text = document.getElementById('text').value.trim();
            const voice = document.getElementById('voice').value;
            const mode = document.getElementById('mode').value;
            
            if (!text) {
                setStatus('Please enter some text', 'error');
                return;
            }
            
            // Reset state
            totalBytesReceived = 0;
            firstByteTime = null;
            startTime = performance.now();
            
            // Update UI
            document.getElementById('generateBtn').disabled = true;
            document.getElementById('stopBtn').style.display = 'block';
            document.getElementById('stats').style.display = 'flex';
            document.getElementById('visualizer').style.display = 'flex';
            initVisualizer();
            
            abortController = new AbortController();
            
            if (mode === 'stream') {
                await streamAudio(text, voice);
            } else {
                await playFullAudio(text, voice);
            }
        }
        
        async function streamAudio(text, voice) {
            try {
                setStatus('🔄 Connecting to TTS server...', 'streaming');
                
                // Create AudioContext
                audioContext = new (window.AudioContext || window.webkitAudioContext)({
                    sampleRate: SAMPLE_RATE
                });
                
                // Create analyser for visualization
                analyser = audioContext.createAnalyser();
                analyser.fftSize = 256;
                analyser.connect(audioContext.destination);
                
                scheduledTime = audioContext.currentTime;
                isPlaying = true;
                updateVisualizer();
                
                const response = await fetch('/v1/audio/speech', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model: 'orpheus',
                        input: text,
                        voice: voice,
                        response_format: 'pcm',
                        stream: true
                    }),
                    signal: abortController.signal
                });
                
                if (!response.ok) {
                    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
                }
                
                setStatus('🎵 Streaming audio...', 'streaming');
                
                const reader = response.body.getReader();
                let buffer = new Uint8Array(0);
                const CHUNK_SIZE = 4800; // 100ms of audio at 24kHz
                
                while (true) {
                    const { done, value } = await reader.read();
                    
                    if (done) break;
                    
                    if (!firstByteTime) {
                        firstByteTime = Math.round(performance.now() - startTime);
                    }
                    
                    totalBytesReceived += value.length;
                    updateStats();
                    
                    // Append to buffer
                    const newBuffer = new Uint8Array(buffer.length + value.length);
                    newBuffer.set(buffer);
                    newBuffer.set(value, buffer.length);
                    buffer = newBuffer;
                    
                    // Process complete chunks
                    while (buffer.length >= CHUNK_SIZE * BYTES_PER_SAMPLE) {
                        const chunkBytes = buffer.slice(0, CHUNK_SIZE * BYTES_PER_SAMPLE);
                        buffer = buffer.slice(CHUNK_SIZE * BYTES_PER_SAMPLE);
                        
                        // Convert to float32 audio
                        const int16Array = new Int16Array(chunkBytes.buffer, chunkBytes.byteOffset, chunkBytes.length / 2);
                        const float32Array = new Float32Array(int16Array.length);
                        for (let i = 0; i < int16Array.length; i++) {
                            float32Array[i] = int16Array[i] / 32768;
                        }
                        
                        // Create and schedule audio buffer
                        const audioBuffer = audioContext.createBuffer(CHANNELS, float32Array.length, SAMPLE_RATE);
                        audioBuffer.getChannelData(0).set(float32Array);
                        
                        const source = audioContext.createBufferSource();
                        source.buffer = audioBuffer;
                        source.connect(analyser);
                        
                        // Schedule playback
                        const playTime = Math.max(scheduledTime, audioContext.currentTime);
                        source.start(playTime);
                        scheduledTime = playTime + audioBuffer.duration;
                    }
                }
                
                // Process remaining buffer
                if (buffer.length >= BYTES_PER_SAMPLE) {
                    const int16Array = new Int16Array(buffer.buffer, buffer.byteOffset, Math.floor(buffer.length / 2));
                    const float32Array = new Float32Array(int16Array.length);
                    for (let i = 0; i < int16Array.length; i++) {
                        float32Array[i] = int16Array[i] / 32768;
                    }
                    
                    const audioBuffer = audioContext.createBuffer(CHANNELS, float32Array.length, SAMPLE_RATE);
                    audioBuffer.getChannelData(0).set(float32Array);
                    
                    const source = audioContext.createBufferSource();
                    source.buffer = audioBuffer;
                    source.connect(analyser);
                    source.start(Math.max(scheduledTime, audioContext.currentTime));
                }
                
                setStatus('✅ Streaming complete!', '');
                
            } catch (error) {
                if (error.name === 'AbortError') {
                    setStatus('⏹️ Stopped', '');
                } else {
                    setStatus('❌ Error: ' + error.message, 'error');
                    console.error(error);
                }
            } finally {
                cleanup();
            }
        }
        
        async function playFullAudio(text, voice) {
            try {
                setStatus('🔄 Generating audio...', 'streaming');
                
                const response = await fetch('/v1/audio/speech', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model: 'orpheus',
                        input: text,
                        voice: voice,
                        response_format: 'wav',
                        stream: false
                    }),
                    signal: abortController.signal
                });
                
                if (!response.ok) {
                    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
                }
                
                firstByteTime = Math.round(performance.now() - startTime);
                
                const blob = await response.blob();
                totalBytesReceived = blob.size;
                updateStats();
                
                const url = URL.createObjectURL(blob);
                const audio = new Audio(url);
                
                // Create audio context for visualization
                audioContext = new (window.AudioContext || window.webkitAudioContext)();
                const source = audioContext.createMediaElementSource(audio);
                analyser = audioContext.createAnalyser();
                analyser.fftSize = 256;
                source.connect(analyser);
                analyser.connect(audioContext.destination);
                
                isPlaying = true;
                updateVisualizer();
                
                audio.onended = () => {
                    setStatus('✅ Playback complete!', '');
                    cleanup();
                    URL.revokeObjectURL(url);
                };
                
                setStatus('🎵 Playing audio...', 'streaming');
                await audio.play();
                
            } catch (error) {
                if (error.name === 'AbortError') {
                    setStatus('⏹️ Stopped', '');
                } else {
                    setStatus('❌ Error: ' + error.message, 'error');
                    console.error(error);
                }
                cleanup();
            }
        }
        
        function stopPlayback() {
            if (abortController) {
                abortController.abort();
            }
            cleanup();
        }
        
        function cleanup() {
            isPlaying = false;
            if (animationId) {
                cancelAnimationFrame(animationId);
                animationId = null;
            }
            if (audioContext && audioContext.state !== 'closed') {
                audioContext.close();
            }
            audioContext = null;
            analyser = null;
            document.getElementById('generateBtn').disabled = false;
            document.getElementById('stopBtn').style.display = 'none';
        }
        
        // Event listeners
        document.getElementById('generateBtn').addEventListener('click', generateSpeech);
        document.getElementById('stopBtn').addEventListener('click', stopPlayback);
        
        // Initialize
        initVisualizer();
    </script>
</body>
</html>
"""

@app.get("/tts", response_class=HTMLResponse)
async def tts_frontend():
    """Serve the TTS frontend HTML page"""
    return TTS_HTML

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Orpheus TTS API",
        "version": "1.0.0",
        "description": "OpenAI-compatible Text-to-Speech API with real-time streaming",
        "endpoints": {
            "speech": "/v1/audio/speech",
            "speech_streaming": "/v1/audio/speech (with stream=true)",
            "tts_frontend": "/tts",
            "health": "/health"
        },
        "streaming": {
            "enabled": True,
            "format": "Raw PCM (16-bit, 24kHz, mono)",
            "usage": "POST /v1/audio/speech with stream=true in request body"
        }
    }

if __name__ == "__main__":
    uvicorn.run(
        "fastapi_app:app",
        host="0.0.0.0",
        port=8880,
        reload=False,
        log_level="info",
        timeout_keep_alive=600,  # Keep connection alive for 10 minutes
    ) 