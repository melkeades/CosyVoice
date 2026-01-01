# Copyright (c) 2024 Alibaba Inc
# OpenAI-compatible TTS Streaming Server with CosyVoice2
#
# Usage:
#   python openai_tts_server.py --port 8080
#
# API:
#   POST /v1/audio/speech
#   Body: {"input": "text to synthesize", "voice": "default", "response_format": "pcm"}

import os
import sys
import argparse
import asyncio
import time
import struct
import io
import wave
from typing import Generator, AsyncGenerator
from concurrent.futures import ThreadPoolExecutor

# Register vLLM model BEFORE importing AutoModel
sys.path.append('third_party/Matcha-TTS')
from vllm import ModelRegistry
from cosyvoice.vllm.cosyvoice2 import CosyVoice2ForCausalLM
ModelRegistry.register_model("CosyVoice2ForCausalLM", CosyVoice2ForCausalLM)

import numpy as np
import torch
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Literal
import uvicorn

from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.file_utils import load_wav, logging
from cosyvoice.utils.common import set_all_random_seed

# Suppress matplotlib warnings
logging.getLogger('matplotlib').setLevel(logging.WARNING)


class TTSRequest(BaseModel):
    """OpenAI-compatible TTS request"""
    model: str = "cosyvoice2"
    input: str = Field(..., description="The text to synthesize")
    voice: str = Field(default="default", description="Voice ID (unused, uses cloned voice)")
    response_format: Literal["pcm", "wav", "mp3"] = Field(default="pcm", description="Audio format")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Speech speed")


class TTSServer:
    def __init__(self, model_dir: str, prompt_wav: str, prompt_text: str):
        self.model_dir = model_dir
        self.prompt_wav = prompt_wav
        self.prompt_text = prompt_text
        self.sample_rate = 22050
        self.cosyvoice = None
        self.prompt_speech_16k = None
        self.executor = ThreadPoolExecutor(max_workers=2)
        
    def load_model(self):
        """Load CosyVoice2 model with vLLM and TRT optimizations"""
        logging.info(f"Loading CosyVoice2 model from {self.model_dir}")
        logging.info("Enabling: vLLM=True, TRT=True, fp16=True")
        
        start_time = time.time()
        self.cosyvoice = AutoModel(
            model_dir=self.model_dir,
            load_jit=False,
            load_trt=True,
            load_vllm=True,
            fp16=True
        )
        self.sample_rate = self.cosyvoice.sample_rate
        
        # Pre-load prompt wav for voice cloning
        logging.info(f"Loading voice prompt from {self.prompt_wav}")
        self.prompt_speech_16k = load_wav(self.prompt_wav, 16000)
        
        load_time = time.time() - start_time
        logging.info(f"Model loaded in {load_time:.2f}s, sample_rate={self.sample_rate}")
        
    def generate_speech_stream(self, text: str, speed: float = 1.0) -> Generator[bytes, None, None]:
        """Generate speech audio chunks from text using zero-shot voice cloning"""
        if self.cosyvoice is None:
            raise RuntimeError("Model not loaded")
        
        start_time = time.time()
        first_chunk_time = None
        total_audio_duration = 0.0
        chunk_count = 0
        
        set_all_random_seed(int(time.time()) % 100000)
        
        try:
            for audio_chunk in self.cosyvoice.inference_zero_shot(
                tts_text=text,
                prompt_text=self.prompt_text,
                prompt_wav=self.prompt_wav,
                stream=True,
                speed=speed
            ):
                if audio_chunk is not None and 'tts_speech' in audio_chunk:
                    if first_chunk_time is None:
                        first_chunk_time = time.time() - start_time
                        logging.info(f"First chunk latency: {first_chunk_time:.3f}s")
                    
                    # Get audio data as numpy array
                    audio_data = audio_chunk['tts_speech'].numpy().flatten()
                    chunk_duration = len(audio_data) / self.sample_rate
                    total_audio_duration += chunk_duration
                    chunk_count += 1
                    
                    # Convert to 16-bit PCM bytes
                    audio_int16 = (audio_data * 32767).astype(np.int16)
                    yield audio_int16.tobytes()
                    
        except Exception as e:
            logging.error(f"Error during speech generation: {e}")
            raise
        
        total_time = time.time() - start_time
        rtf = total_time / total_audio_duration if total_audio_duration > 0 else float('inf')
        logging.info(f"Generated {chunk_count} chunks, {total_audio_duration:.2f}s audio in {total_time:.2f}s, RTF={rtf:.3f}")

    def generate_wav_stream(self, text: str, speed: float = 1.0) -> Generator[bytes, None, None]:
        """Generate WAV format with header followed by PCM data"""
        # For WAV streaming, we'll send a placeholder header first, then PCM data
        # The header will have max size placeholder - browsers handle this well
        
        # Create WAV header for streaming (unknown length)
        header = self._create_wav_header(0xFFFFFFFF)  # Max size placeholder
        yield header
        
        # Stream PCM data
        for pcm_chunk in self.generate_speech_stream(text, speed):
            yield pcm_chunk

    def _create_wav_header(self, data_size: int) -> bytes:
        """Create WAV file header"""
        channels = 1
        sample_width = 2  # 16-bit
        
        header = io.BytesIO()
        # RIFF header
        header.write(b'RIFF')
        # For streaming, use max value - 36 to avoid overflow when adding 36
        file_size = min(data_size + 36, 0xFFFFFFFF) if data_size < 0xFFFFFFFF else 0xFFFFFFFF
        header.write(struct.pack('<I', file_size))
        header.write(b'WAVE')
        
        # fmt chunk
        header.write(b'fmt ')
        header.write(struct.pack('<I', 16))  # Chunk size
        header.write(struct.pack('<H', 1))   # Audio format (PCM)
        header.write(struct.pack('<H', channels))
        header.write(struct.pack('<I', self.sample_rate))
        header.write(struct.pack('<I', self.sample_rate * channels * sample_width))  # Byte rate
        header.write(struct.pack('<H', channels * sample_width))  # Block align
        header.write(struct.pack('<H', sample_width * 8))  # Bits per sample
        
        # data chunk
        header.write(b'data')
        header.write(struct.pack('<I', min(data_size, 0xFFFFFFFF)))
        
        return header.getvalue()


# Global server instance
server: Optional[TTSServer] = None
app = FastAPI(title="CosyVoice2 TTS API", description="OpenAI-compatible TTS streaming API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global server
    if server is not None:
        server.load_model()


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the frontend HTML"""
    html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(html_path):
        return FileResponse(html_path, media_type="text/html")
    return HTMLResponse("<h1>CosyVoice2 TTS Server</h1><p>Frontend not found. Use /v1/audio/speech API.</p>")


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "ok", "model_loaded": server.cosyvoice is not None if server else False}


@app.post("/v1/audio/speech")
async def create_speech(request: TTSRequest):
    """OpenAI-compatible TTS endpoint with streaming support"""
    global server
    
    if server is None or server.cosyvoice is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.input or not request.input.strip():
        raise HTTPException(status_code=400, detail="Input text is required")
    
    text = request.input.strip()
    logging.info(f"TTS request: {len(text)} chars, format={request.response_format}, speed={request.speed}")
    
    # Determine content type and generator based on format
    if request.response_format == "wav":
        media_type = "audio/wav"
        generator = server.generate_wav_stream(text, request.speed)
    else:  # pcm
        media_type = "audio/pcm"
        generator = server.generate_speech_stream(text, request.speed)
    
    # Wrap sync generator for async streaming
    async def async_generator():
        loop = asyncio.get_event_loop()
        gen = generator
        try:
            while True:
                chunk = await loop.run_in_executor(server.executor, lambda: next(gen, None))
                if chunk is None:
                    break
                yield chunk
        except StopIteration:
            pass
    
    return StreamingResponse(
        async_generator(),
        media_type=media_type,
        headers={
            "X-Sample-Rate": str(server.sample_rate),
            "X-Channels": "1",
            "X-Sample-Width": "16",
            "Transfer-Encoding": "chunked",
        }
    )


@app.get("/v1/audio/speech")
async def create_speech_get(
    input: str,
    voice: str = "default",
    response_format: str = "wav",
    speed: float = 1.0
):
    """GET version for easy browser testing"""
    request = TTSRequest(input=input, voice=voice, response_format=response_format, speed=speed)
    return await create_speech(request)


def main():
    global server
    
    parser = argparse.ArgumentParser(description="CosyVoice2 OpenAI-compatible TTS Server")
    parser.add_argument('--port', type=int, default=8080, help='Server port')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host')
    parser.add_argument('--model_dir', type=str, default='iic/CosyVoice2-0.5B',
                        help='Model directory or ModelScope repo ID')
    parser.add_argument('--prompt_wav', type=str, default='/home/serj/tmp/example2.wav',
                        help='Voice prompt WAV file for cloning')
    parser.add_argument('--prompt_text', type=str, 
                        default="All right, so have you ever heard of a little thing named text to speech? Well, it allows you to convert text into speech. I know that's super cool, isn't it?",
                        help='Transcription of the prompt WAV')
    args = parser.parse_args()
    
    # Create static directory if needed
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    os.makedirs(static_dir, exist_ok=True)
    
    # Initialize server
    server = TTSServer(
        model_dir=args.model_dir,
        prompt_wav=args.prompt_wav,
        prompt_text=args.prompt_text
    )
    
    print(f"Starting CosyVoice2 TTS Server on http://{args.host}:{args.port}")
    print(f"Model: {args.model_dir}")
    print(f"Voice prompt: {args.prompt_wav}")
    print(f"Frontend: http://{args.host}:{args.port}/")
    print(f"API: http://{args.host}:{args.port}/v1/audio/speech")
    
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

