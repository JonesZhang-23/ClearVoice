"""Train on four speakers. Select checkpoints on Lucas and reserve Jackson for final tests."""
import io, random, zipfile, json, time
from voice import ROOT, RUN, LOCAL, CRN, read, spec, inverse, enhance, sisdr, model, torch

def corpus():
    banks = [[], [], []]
    with zipfile.ZipFile(ROOT/'fsdd.zip') as z:
        for path in sorted(z.namelist()):
            if not path.endswith('.wav'):
                continue
            who = path.split('_')[-2]
            a = read(io.BytesIO(z.read(path)))
            banks[{'lucas':1, 'jackson':2}.get(who, 0)].append(a)
    assert list(map(len, banks)) == [2000, 500, 500]
    return banks

def rms(x):
    return x.square().mean(-1, True).sqrt().clamp_min(1e-6)

def batch(data, seed, snr=None, noises=None, size=8192):
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    b = len(data)
    clean = torch.zeros(b, size)
    for i, a in enumerate(data):
        start = rng.randint(0, max(0, size-len(a)))
        clean[i,start:start+min(len(a),size)] = a[:size]
    t = torch.arange(size)[None,:]/8000
    def rand(n=1):
        return torch.rand((b,n), generator=gen)
    white = torch.randn(b,size,generator=gen)
    # Vary spectral slope, fan harmonics and short bursts independently.
    freq = torch.arange(size//2+1).clamp_min(5)
    colored = torch.fft.irfft(torch.fft.rfft(white)*freq**(.35-rand()*1.25))
    noise = colored/rms(colored)
    f = (45+rand()*260)*6.283185
    noise += rand()*1.8*((t*f).sin()+.4*(t*f*2).sin())
    for _ in range(3):
        noise += white*rand()*4*torch.exp(-abs(t-rand())*(30+rand()*160))
    if noises:
        for i in range(b):
            a = rng.choice(noises)
            j = rng.randrange(len(a))
            noise[i] = a.repeat(size//len(a)+2)[j:j+size]
    clean = clean/rms(clean)
    level = -6+rand()*21 if snr is None else snr
    mix = clean+noise/rms(noise)*10**(-level/20)
    scale = .88/torch.maximum(mix.abs().amax(1,True),clean.abs().amax(1,True))
    return clean*scale, mix*scale

@torch.no_grad()
def validate(net, val):
    x, y = val
    return sisdr(x, inverse(enhance(spec(y), net), y.size(1))).mean().item()

def train(name, data, val, epochs, noises=None, initial=None, callback=None):
    torch.manual_seed(17)
    rng = random.Random(17)
    net = initial if initial is not None else CRN(name!='base', name!='scales')
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=.0003 if noises else .003)
    best = -1e6
    history = []
    for epoch in range(epochs):
        rng.shuffle(data)
        losses = []
        for j in range(0,len(data),32):
            x,y = batch(data[j:j+32], 100000+epoch*5000+j, noises=noises)
            target, z = spec(x).abs(), spec(y)
            pred = enhance(z,net).abs()
            loss = ((pred+.0001).sqrt()-(target+.0001).sqrt()).abs().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
            losses.append(loss.item())
        score = validate(net,val)
        if score > best:
            best = score
            path = RUN/(name+'.pt')
            torch.save(net.state_dict(), path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        row = dict(epoch=epoch+1, loss=sum(losses)/len(losses), val=score)
        history.append(row)
        (RUN/(name+'.json')).write_text(json.dumps(history))
        print(name, row, time.ctime(), flush=True)
        if callback:
            callback(row)
    return best

if __name__ == '__main__':
    a,b,_ = corpus()
    val = batch(b[::4], 888, 0)
    for name in ['base','scales','multi']:
        train(name, a.copy(), val, 14)



