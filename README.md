# Orpheus TTS FastAPI Server (Async)

A high-performance, production-ready FastAPI-based server that provides OpenAI-compatible Text-to-Speech (TTS) endpoints using the [Orpheus TTS](https://github.com/canopyai/Orpheus-TTS) model with advanced error detection and async parallel processing. 

**Now with dual backend support:** Choose between **TensorRT-LLM** (default, ~20% faster TTFB) or **vLLM** for inference. The server automatically falls back to vLLM if TensorRT-LLM is not available.

The server features sophisticated multi-stage error detection, adaptive retry logic, and comprehensive debugging tools to ensure reliable, high-quality audio generation. Supports async parallel chunk processing with intelligent text chunking that preserves dialogue and narrative flow.

## 🚀 Features

- **OpenAI-compatible API**: Drop-in replacement for OpenAI's TTS API
- **Dual Backend Support**: TensorRT-LLM (fastest) or vLLM (broad compatibility)
- **FP8 Quantization**: Support for FP8 quantized models with TensorRT-LLM
- **Async Parallel Processing**: Process multiple text chunks simultaneously for faster generation
- **Direct Engine Integration**: Uses TensorRT-LLM or vLLM's AsyncLLMEngine for optimal performance
- **Intelligent Text Chunking**: Preserves dialogue, attribution, and narrative flow
- **Complete Audio Files**: Returns complete WAV files optimized for quality
- **Advanced Error Detection**: Multi-stage analysis prevents audio artifacts and quality issues
- **Adaptive Retry Logic**: Up to 5 automatic retries with parameter adjustment
- **Token Repetition Detection**: Prevents infinite audio loops with pattern analysis
- **Audio Quality Analysis**: Detects silence, repetition, stretching, and monotonic audio
- **Duration Outlier Detection**: Identifies abnormally long audio generation
- **Debug & Success Logging**: Optional comprehensive logging for troubleshooting and tuning
- **SNAC Audio Decoding**: High-quality audio reconstruction from tokens

## 🔧 Architecture

### Modular Design
The server follows a modular architecture with specialized components:

- **`fastapi_app.py`**: Main FastAPI application with request handling, CORS, and timeout middleware
- **`audio_generator.py`**: Advanced audio generation with multi-stage error detection and retry logic
- **`audio_decoder.py`**: SNAC-based audio decoding with custom exception handling
- **`text_processor.py`**: Intelligent text chunking that preserves dialogue and narrative flow
- **`audio_analysis.py`**: Comprehensive audio quality analysis using spectrograms and cross-correlation
- **`engines/`**: Inference backend abstraction layer
  - `base_engine.py`: Abstract base class for inference engines
  - `trt_engine.py`: TensorRT-LLM backend implementation
  - `vllm_engine.py`: vLLM backend implementation
  - `engine_factory.py`: Factory for backend selection and creation

### Async Processing Pipeline
```
┌─────────────────────────────────────────────────┐
│ FastAPI Request Handler (Async)                 │
├─────────────────────────────────────────────────┤
│ Text Processing & Chunking (Intelligent)        │
├─────────────────────────────────────────────────┤
│ Backend Selection (TensorRT-LLM or vLLM)        │
├─────────────────────────────────────────────────┤
│ Parallel Token Generation (Async Engine)        │
├─────────────────────────────────────────────────┤
│ Multi-Stage Error Detection:                    │
│ • Token Repetition Detection                    │
│ • Token Count Ratio Analysis                    │
│ • Audio Duration Outlier Detection              │
│ • Audio Quality Analysis (Silence/Stretch/Mono) │
├─────────────────────────────────────────────────┤
│ Adaptive Retry Logic (5 attempts max)           │
├─────────────────────────────────────────────────┤
│ SNAC Audio Decoding                             │
├─────────────────────────────────────────────────┤
│ Audio File Generation (Async I/O)               │
├─────────────────────────────────────────────────┤
│ Debug/Success Logging (Optional)                │
└─────────────────────────────────────────────────┘
```

### Backend Comparison

| Feature | TensorRT-LLM | vLLM |
|---------|--------------|------|
| TTFB (Time-to-First-Byte) | <160ms | ~200ms |
| FP8 Support | ✅ Native | ✅ Via model |
| First-run Setup | Engine build (10-15 min) | Instant |
| Memory Efficiency | High | High |
| Compatibility | NVIDIA GPUs only | Broader |

### Key Improvements Over Sync Version
- **4x faster** for long texts (parallel chunk processing)
- **Non-blocking operations** throughout the pipeline
- **Better resource utilization** with optimized thread pools
- **GPU memory monitoring** and automatic optimization
- **Advanced error detection** with multi-stage analysis to prevent audio artifacts
- **Intelligent retry logic** with adaptive parameter adjustment
- **Comprehensive debugging** with audio quality analysis and metadata logging

## 📋 API Endpoints

### Core Endpoints

| Endpoint | Method | Description |
|----------|---------|-------------|
| `/v1/audio/speech` | POST | Generate speech from text (OpenAI-compatible) |
| `/health` | GET | Health check and model status |
| `/` | GET | API information and available endpoints |

### Interactive Documentation

- **Swagger UI**: `http://localhost:8880/docs`

## 🛠️ Installation

### Prerequisites

- CUDA-capable GPU (minimum 16GB VRAM recommended)
- CUDA 12.x (for TensorRT-LLM)
- Sufficient disk space for model downloads

### Option 1: TensorRT-LLM Backend (Recommended - Fastest)

TensorRT-LLM provides ~20% faster TTFB but requires additional setup.

1. Install system dependencies:
```bash
# Ubuntu/Debian
sudo apt-get install libopenmpi-dev
```

2. Install uv and create environment:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.10
source .venv/bin/activate
```

3. Install TensorRT-LLM (large package, ~2GB):
```bash
pip install tensorrt-llm
```

4. Install remaining dependencies:
```bash
uv pip install -r requirements-tensorrt.txt
```

5. Get access to the Orpheus model from [HuggingFace](https://huggingface.co/canopylabs/orpheus-3b-0.1-ft) and login:
```bash
huggingface-cli login
```

6. **Pre-build the TensorRT engine** (recommended, avoids 10-15 min wait on first request):
```bash
python build_trt_engine.py
```

### Option 2: vLLM Backend (Broad Compatibility)

vLLM works out of the box with minimal setup.

1. Install uv:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Create a virtual environment with Python 3.12:
```bash
uv venv --python 3.12
```

3. Activate the virtual environment:
```bash
source .venv/bin/activate
```

4. Install dependencies:
```bash
uv pip install -r requirements.txt
```

5. Get access to the Orpheus model from [HuggingFace](https://huggingface.co/canopylabs/orpheus-3b-0.1-ft) and login:
```bash
huggingface-cli login
```

6. Set backend to vLLM in `.env`:
```bash
TTS_BACKEND="vllm"
```

## 🔧 Configuration

### Environment Variables

The server supports extensive configuration through environment variables. Copy `.env.sample` to `.env` and modify as needed:

```bash
cp .env.sample .env
# Edit .env with your preferred settings
```

### Key Configuration Options

| Variable | Default | Description |
|----------|---------|-------------|
| `TTS_BACKEND` | `tensorrt` | Inference backend: `tensorrt` or `vllm` |
| `TTS_MODEL_NAME` | `canopylabs/orpheus-tts-0.1-finetune-prod` | Model name or path |
| `TTS_DTYPE` | `bfloat16` | Data type: `bfloat16`, `float16`, `fp8` |
| `TTS_TEMPERATURE` | `0.4` | Sampling temperature (0.0-2.0) |
| `TTS_TOP_P` | `0.9` | Top-p nucleus sampling |
| `TTS_REPETITION_PENALTY` | `1.1` | Repetition penalty |
| `TTS_MAX_TOKENS` | `4096` | Maximum tokens per request |

#### TensorRT-LLM Specific

| Variable | Default | Description |
|----------|---------|-------------|
| `TRT_MAX_BATCH_SIZE` | `4` | Maximum concurrent requests |
| `TRT_MAX_SEQ_LEN` | `8192` | Maximum sequence length |
| `TRT_FREE_GPU_MEMORY_FRACTION` | `0.6` | GPU memory for KV cache |

#### vLLM Specific

| Variable | Default | Description |
|----------|---------|-------------|
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.9` | GPU memory fraction |
| `VLLM_TENSOR_PARALLEL_SIZE` | `1` | Number of GPUs |
| `VLLM_MAX_NUM_SEQS` | `64` | Maximum concurrent sequences |

## 🎯 Usage

### Starting the Server

```bash
uvicorn fastapi_app:app --host 0.0.0.0 --port 8880
```

The server will start on `http://localhost:8880` by default.

### Making Requests

#### Using cURL

```bash
# Generate speech
curl -X POST "http://localhost:8880/v1/audio/speech" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "orpheus",
    "input": "Hello, this is a test of the Orpheus TTS API!",
    "voice": "tara",
    "response_format": "wav",
    "speed": 1.0
  }' \
  --output speech.wav
```

#### Using Python with requests

```python
import requests

response = requests.post(
    "http://localhost:8880/v1/audio/speech",
    json={
        "model": "orpheus",
        "input": "Hello, this is a test!",
        "voice": "tara",
        "response_format": "wav",
        "speed": 1.0
    }
)

with open("output.wav", "wb") as f:
    f.write(response.content)
```

#### Using OpenAI Client Library

```python
from openai import OpenAI

# Configure client to use local server
client = OpenAI(
    api_key="dummy-key",  # Not validated by local server
    base_url="http://localhost:8880"
)

response = client.audio.speech.create(
    model="orpheus",
    voice="tara",
    input="Hello, this is a test!"
)

with open("speech.wav", "wb") as f:
    f.write(response.content)
```

## 🎤 Voice Options

The API supports native Orpheus voice names:

### Available Voices
- `tara` (default) - neutral/balanced female
- `leah` - warm female voice
- `jess` - expressive female
- `leo` - deep male voice
- `dan` - male voice
- `mia` - young female voice
- `zac` - male voice
- `zoe` - female voice

## 🔧 API Reference

### POST /v1/audio/speech

Generate speech from text with automatic parallel processing and advanced error detection for long texts.

**Request Body:**
```json
{
  "model": "orpheus",         // Model to use
  "input": "Text to speak",   // Text to synthesize (auto-chunked if long)
  "voice": "tara",           // Voice name (see voice options above)
  "response_format": "wav",   // Audio format (currently only "wav")
  "speed": 1.0,              // Speech speed (0.25 to 4.0)

  // Optional: Override environment defaults for sampling
  "temperature": 0.2,         // Sampling temperature (0.0-2.0, optional)
  "top_p": 0.9,              // Top-p nucleus sampling (0.0-1.0, optional)
  "repetition_penalty": 1.1,  // Repetition penalty (0.5-2.0, optional)
  "max_tokens": 4096         // Maximum tokens to generate (100-8192, optional)
}
```

**Features:**
- **Automatic Text Chunking**: Long texts (>500 chars) are intelligently split preserving dialogue and narrative flow
- **Parallel Processing**: Multiple chunks processed simultaneously with individual retry logic
- **Multi-Stage Error Detection**: Advanced analysis prevents audio artifacts:
  - Token repetition detection (prevents infinite loops)
  - Token count ratio analysis (catches outlier generation)
  - Audio duration outlier detection (identifies abnormally slow generation)
  - Audio quality analysis (detects silence, repetition, stretching, monotonic audio)
- **Adaptive Retry Logic**: Up to 5 automatic retries with parameter adjustment for failed chunks
- **Seamless Audio**: Token-level combination creates single WAV file with natural flow
- **Debug Logging**: Optional comprehensive logging of generation process and error analysis
- **Configurable Parameters**: Override defaults per request with environment fallbacks

**Response:**
- Content-Type: `audio/wav`
- Body: Binary audio data

**Error Handling:**
The API implements sophisticated error detection and recovery:

- **Token-Level Errors**: Repetition patterns, count outliers, invalid ranges
- **Audio-Level Errors**: Duration outliers, quality issues (silence, repetition, stretching)
- **Adaptive Retries**: Automatic parameter adjustment (temperature, repetition_penalty) on retry attempts
- **Graceful Degradation**: Failed chunks are logged and skipped rather than failing entire request
- **Debug Output**: Failed generations saved to `debug_audio_errors/` for analysis

### GET /health

Health check endpoint with detailed system information.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": 1699896489.123
}
```

## 📄 License

This project follows the same license as the original Orpheus TTS repository.

## 🔗 Links

- [Original Orpheus TTS Repository](https://github.com/canopyai/Orpheus-TTS)
- [TensorRT-LLM Orpheus Streaming Reference](https://github.com/taresh18/orpheus-streaming)
- [OpenAI TTS API Documentation](https://platform.openai.com/docs/guides/text-to-speech)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [TensorRT-LLM Documentation](https://nvidia.github.io/TensorRT-LLM/)
- [vLLM Documentation](https://docs.vllm.ai/)

## 🔍 Troubleshooting

### Common Issues

1. **TensorRT-LLM Engine Build Fails**
   - Ensure CUDA 12.x is installed: `nvcc --version`
   - Check TensorRT installation: `python -c "import tensorrt_llm; print(tensorrt_llm.__version__)"`
   - Verify GPU memory (needs ~16GB for build)
   - Run `python build_trt_engine.py` to see detailed errors
   - Try with vLLM backend: `TTS_BACKEND="vllm"`

2. **Model Loading Fails**
   - Ensure sufficient GPU memory (min 14GB)
   - Check CUDA installation and compatibility
   - Verify internet connection for model downloads
   - Adjust `VLLM_GPU_MEMORY_UTILIZATION` or `TRT_FREE_GPU_MEMORY_FRACTION` if OOM errors occur

3. **Out of Memory Errors**
   - For vLLM: Reduce `VLLM_GPU_MEMORY_UTILIZATION` (try 0.8 or 0.7)
   - For TensorRT: Reduce `TRT_FREE_GPU_MEMORY_FRACTION` (try 0.5)
   - Decrease `TTS_MAX_MODEL_LEN` or `TRT_MAX_SEQ_LEN` (try 4096)
   - Switch to `TTS_DTYPE="float16"` for lower VRAM usage

4. **Token Repetition Errors**
   - Check debug logs in `debug_audio_errors/` for pattern analysis
   - Increase `TTS_REPETITION_PENALTY` (try 1.2-1.5)
   - Adjust `TTS_TEMPERATURE` (try 0.3-0.5 for more variety)
   - Reduce `TTS_MAX_TOKENS` if hitting generation limits
   - Enable debug logging to analyze token patterns

5. **Audio Duration Outliers**
   - Check `debug_audio_errors/` for duration analysis
   - Lower `TTS_TEMPERATURE` (try 0.1-0.2) for more consistent output
   - Increase `TTS_REPETITION_PENALTY` (try 1.3+) to prevent loops
   - Adjust `TTS_TOP_P` (try 0.7-0.8) for more focused generation
   - Review text for emotion tags that may extend duration

6. **Audio Quality Issues (Silence/Stretching/Repetition)**
   - Enable `ENABLE_DEBUG_SAVING=true` to save problematic audio
   - Check `debug_audio_errors/` for quality metrics
   - Adjust `TTS_TEMPERATURE` and `TTS_REPETITION_PENALTY`
   - Use audio analysis tool: `python audio_analysis.py <audio_file>`
   - Consider text preprocessing for emotion tags

7. **Slow Performance**
   - Use TensorRT-LLM backend: `TTS_BACKEND="tensorrt"`
   - Pre-build engine: `python build_trt_engine.py`
   - Increase `TTS_MAX_WORKERS` (try 16+)
   - Ensure GPU is being used (`nvidia-smi`)
   - Check if text is being chunked properly

8. **Engine Shutdown Errors (vLLM)**
   - Ensure using V0 engine: `VLLM_USE_V1="0"`
   - Don't overload with too many parallel requests
   - Monitor GPU memory usage
   - Check `VLLM_TENSOR_PARALLEL_SIZE` matches available GPUs

9. **Poor Audio Quality**
   - Try `TTS_DTYPE="float32"` for highest quality (vLLM)
   - Use FP8 model with TensorRT-LLM for best speed/quality
   - Adjust `TTS_TEMPERATURE` (lower = more consistent)
   - Tune `TTS_REPETITION_PENALTY` (higher = less repetitive)
   - Check `TTS_TOP_P` settings (0.8-0.95 range)

### Backend-Specific Notes

#### TensorRT-LLM
- First run builds and caches the engine (10-15 minutes)
- Use `python build_trt_engine.py` to pre-build
- FP8 models provide best performance
- Requires CUDA 12.x and compatible GPU

#### vLLM
- No pre-build required, works immediately
- Set `VLLM_USE_V1="0"` for stability
- Good fallback when TensorRT-LLM unavailable

### Debug Tools

The server includes comprehensive debugging tools:

- **Debug Audio Saving**: Failed generations saved to `debug_audio_errors/` with metadata
- **Success Logging**: Successful generations saved to `debug_audio_success/` for tuning
- **Audio Analysis**: Use `python audio_analysis.py <file.wav>` for quality analysis
- **Token Inspection**: Check `debug_audio_success/` for reproducibility data
- **Metadata Logging**: Full generation statistics and error analysis
- **Engine Pre-build**: Use `python build_trt_engine.py` to pre-build TensorRT engines

Enable debugging with environment variables:
```bash
ENABLE_DEBUG_SAVING=true
ENABLE_SUCCESS_LOGGING=true
LOG_LEVEL=DEBUG
```
