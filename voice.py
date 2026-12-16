"""Single-channel speech enhancement. All internal waveforms are mono at 8 kHz."""
from pathlib import Path
import io, math
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
LOCAL = ROOT / 'data/local'
for folder in (RUN, LOCAL, ROOT/'data/public'):
    folder.mkdir(parents=True, exist_ok=True)
SR = 8000
torch.set_num_threads(3)
window = torch.hann_window(256)


def read(source):
    sr, a = wavfile.read(source)
    if not 4000 <= sr <= 192000 or not 0.08 <= len(a)/sr <= 180:
        raise ValueError('录音时长应在 0.08 到 180 秒之间')
    if a.dtype == np.uint8:
        a = (a.astype('f')-128)/128
    elif a.dtype.kind == 'i':
        a = a.astype('f') / float(2**(8*a.itemsize-1))
    a = a.astype('f')
    if a.ndim == 2:
        a = a.mean(1)
    if not np.isfinite(a).all() or abs(a).max() > 10:
        raise ValueError('无效音频')
    g = math.gcd(sr, SR)
    return torch.from_numpy(resample_poly(a-a.mean(), SR//g, sr//g).astype('f'))


def wav(a):
    buf = io.BytesIO()
    wavfile.write(buf, SR, (a.detach().cpu().numpy().clip(-1, 1)*32767).round().astype('<i2'))
    return buf.getvalue()


def spec(x):
    return torch.stft(x, 256, 64, window=window, return_complex=True)


def inverse(z, n):
    return torch.istft(z, 256, 64, window=window, length=n)


class CRN(nn.Module):
    """Shared spectral bottleneck, with optional multiscale branches and channel gate."""
    def __init__(self, multi=True, gate=True):
        super().__init__()
        self.multi = multi and gate
        self.enc = nn.Conv1d(129, 64, 1)
        self.branches = nn.ModuleList(nn.Conv1d(64, 32, k, padding=k//2)
                                      for k in ([3, 7] if multi else [5, 5]))
        self.gru = nn.GRU(64, 64, batch_first=True)
        if self.multi:
            self.gate = nn.Sequential(nn.Linear(64, 16), nn.SiLU(), nn.Linear(16, 64), nn.Sigmoid())
        self.dec = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 129), nn.Sigmoid())

    def forward(self, mag):
        x = torch.log(mag+1e-5)
        x = (x-x.mean((1, 2), keepdim=True))/2
        h = torch.nn.functional.silu(self.enc(x))
        h = torch.cat([layer(h) for layer in self.branches], 1).transpose(1, 2).tanh()
        y, _ = self.gru(h)
        if self.multi:
            y = y * self.gate(y.mean(1))[:, None, :]
        return self.dec(torch.cat((h, y), 2)).transpose(1, 2)


def model(name):
    net = CRN(name != 'base', name != 'scales')
    net.load_state_dict(torch.load(RUN/(name+'.pt'), map_location='cpu', weights_only=True))
    return net.eval()


def enhance(z, method):
    p = z.abs().square()
    if isinstance(method, str):
        noise = p.quantile(.2, dim=-1, keepdim=True)*3
        gain = (1-noise/(p+1e-9)).clamp(.03, 1)
        return z*(gain.sqrt() if method == 'sub' else gain)
    return z * method(z.abs())


@torch.inference_mode()
def process(a, method):
    if not isinstance(method, str) or method not in ('sub', 'wiener'):
        method = model(method) if isinstance(method, str) else method
    # Four-second blocks with context on both sides to limit boundary artifacts.
    pieces = []
    for i in range(0, len(a), SR*4):
        start = max(0, i-2048)
        x = a[start:i+SR*4+2048]
        y = inverse(enhance(spec(x[None]), method), len(x))[0]
        pieces.append(y[i-start:i-start+SR*4])
    return torch.cat(pieces)


def sisdr(clean, out):
    x, y = [a-a.mean(-1, keepdim=True) for a in (clean, out)]
    target = x*(x*y).sum(-1, True)/(x.square().sum(-1, True)+1e-10)
    return 10*torch.log10((target.square().sum(-1)+1e-10)/((y-target).square().sum(-1)+1e-10))

