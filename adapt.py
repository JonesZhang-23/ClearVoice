"""Local adaptation. Never update the public checkpoints."""
import random, json
from train import corpus, train, batch, validate, rms
from voice import read, model, LOCAL, RUN, SR, torch

def split_record(a):
    # Leave gaps so adjacent sections never share samples.
    n = len(a)
    if n < 12*SR:
        raise ValueError('请提供至少 12 秒的录音')
    parts = (a[:n*6//10-SR//4], a[n*6//10:n*8//10-SR//4], a[n*8//10:])
    if min(rms(p).item() for p in parts)<.0001:
        raise ValueError('录音中有整段静音，请重新采集')
    return parts

def adapt(callback):
    noise = split_record(read(LOCAL/'noise.wav'))
    sets = corpus()
    path = LOCAL/'speech.wav'
    if path.exists():
        for bank, part in zip(sets,split_record(read(path))):
            clips = [c for c in part.split(8192) if len(c)>3000 and rms(c).item()>.002]
            if not clips:
                raise ValueError('请在朗读录音的各段持续说话')
            bank.extend(random.Random(4).choices(clips,k=len(bank)))
    for bank in sets:
        random.Random(42).shuffle(bank)
    val = batch(sets[1][:96], 202, 0, [noise[1]])
    test = batch(sets[2][:128], 303, 0, [noise[2]])
    original = model('multi')
    before = validate(original,test)
    train('personal',sets[0][:512],val,5,[noise[0]],original,callback)
    after = validate(model('personal'),test)
    result = dict(before=before,after=after,with_voice=path.exists())
    (RUN/'adaptation.json').write_text(json.dumps(result))
    return result
