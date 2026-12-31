import torch, librosa
class MelSpectrogram(torch.nn.Module):
    def __init__(self, sample_rate, n_fft, hop_length, f_min, f_max, n_mels, mel_scale, normalized, power, **kw):
        super().__init__()
        self.n_fft, self.hop, self.power = n_fft, hop_length, power
        self.register_buffer('window', torch.hann_window(n_fft))
        fb = librosa.filters.mel(sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=f_min, fmax=f_max, htk=mel_scale=='htk', norm=None)
        self.register_buffer('fb', torch.tensor(fb, dtype=torch.float32))
    def forward(self, x):
        s = torch.stft(x, self.n_fft, self.hop, window=self.window.to(x.dtype), center=True, pad_mode='reflect', return_complex=True).abs()
        s = s / self.window.pow(2).sum().sqrt()
        if self.power != 1: s = s ** self.power
        return self.fb.to(s.dtype) @ s
