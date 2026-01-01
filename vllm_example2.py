import sys
sys.path.append('third_party/Matcha-TTS')
from vllm import ModelRegistry
from cosyvoice.vllm.cosyvoice2 import CosyVoice2ForCausalLM
ModelRegistry.register_model("CosyVoice2ForCausalLM", CosyVoice2ForCausalLM)

from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.common import set_all_random_seed
from tqdm import tqdm
import numpy as np
import soundfile as sf
from datetime import datetime
import os


def cosyvoice2_example():
    """ CosyVoice2 vllm usage - save audio stream to file
    """
    cosyvoice = AutoModel(model_dir='pretrained_models/CosyVoice2-0.5B', load_jit=False, load_trt=True, load_vllm=True, fp16=True)
    sample_rate = 22050  # Default sample rate for CosyVoice
    
    # Create output directory if it doesn't exist
    output_dir = 'output_audio'
    os.makedirs(output_dir, exist_ok=True)
    
    for i in tqdm(range(100)):
        set_all_random_seed(i)
        audio_chunks = []
        
        for _, audio_chunk in enumerate(cosyvoice.inference_zero_shot('收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福让我心中充满了甜蜜的快乐，笑容如花儿般绽放。', '希望你以后能够做的比我还好呦。', './asset/zero_shot_prompt.wav', stream=True)):
            if audio_chunk is not None:
                # Extract audio data
                if isinstance(audio_chunk, np.ndarray):
                    audio_data = audio_chunk.flatten()  # Flatten to 1D
                    audio_chunks.append(audio_data)
                elif isinstance(audio_chunk, dict) and 'tts_speech' in audio_chunk:
                    audio_data = audio_chunk['tts_speech'].flatten()  # Flatten to 1D
                    audio_chunks.append(audio_data)
        
        # Concatenate all chunks and save to file with timestamp
        if audio_chunks:
            full_audio = np.concatenate(audio_chunks)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
            filename = f'{output_dir}/cosyvoice2_{timestamp}_iter{i:03d}.wav'
            sf.write(filename, full_audio, sample_rate)
            print(f'Saved: {filename}')


def cosyvoice3_example():
    """ CosyVoice3 vllm usage - save audio stream to file
    """
    cosyvoice = AutoModel(model_dir='pretrained_models/Fun-CosyVoice3-0.5B', load_trt=True, load_vllm=True, fp16=False)
    sample_rate = 22050  # Default sample rate for CosyVoice
    
    # Create output directory if it doesn't exist
    output_dir = 'output_audio'
    os.makedirs(output_dir, exist_ok=True)
    
    for i in tqdm(range(100)):
        set_all_random_seed(i)
        audio_chunks = []
        
        for _, audio_chunk in enumerate(cosyvoice.inference_zero_shot('收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福让我心中充满了甜蜜的快乐，笑容如花儿般绽放。', 'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
                                                            './asset/zero_shot_prompt.wav', stream=True)):
            if audio_chunk is not None:
                # Extract audio data
                if isinstance(audio_chunk, np.ndarray):
                    audio_data = audio_chunk.flatten()  # Flatten to 1D
                    audio_chunks.append(audio_data)
                elif isinstance(audio_chunk, dict) and 'tts_speech' in audio_chunk:
                    audio_data = audio_chunk['tts_speech'].flatten()  # Flatten to 1D
                    audio_chunks.append(audio_data)
        
        # Concatenate all chunks and save to file with timestamp
        if audio_chunks:
            full_audio = np.concatenate(audio_chunks)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
            filename = f'{output_dir}/cosyvoice3_{timestamp}_iter{i:03d}.wav'
            sf.write(filename, full_audio, sample_rate)
            print(f'Saved: {filename}')


def main():
    # cosyvoice2_example()
    # 
    cosyvoice3_example()


if __name__ == '__main__':
    main()
