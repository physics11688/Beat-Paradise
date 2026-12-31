# Minimal stand-in for torchaudio: just what beat_this needs (MelSpectrogram), built on torch.stft + librosa mel filters.
import torch, librosa
from . import transforms
def load(path, channels_first=False):
    raise RuntimeError('use soundfile')
