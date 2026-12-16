"""Paired comparison on held-out environmental recordings, plus ablation."""
import json, random
from train import batch, corpus
from voice import torch, model, read, ROOT, RUN, spec, enhance, inverse, sisdr, wav, process

@torch.inference_mode()
def test():
    data = corpus()[2]
    random.Random(44).shuffle(data)
    nets = {k:model(k) for k in ('base','scales','multi')}
    results = {}
    for kind,filename in [('synthetic',None),('keys','1-137-A-32.wav'),('rain','1-17367-A-10.wav'),
                          ('vacuum','1-100210-A-36.wav'),('clock','1-21934-A-38.wav')]:
        noises = [read(ROOT/'data/public'/filename)] if filename else None
        scores = {k:[] for k in ['raw','wiener',*nets]}
        for j in range(0,500,50):
            x,y = batch(data[j:j+50],78000+j,0,noises)
            z = spec(y)
            for name,net in {'raw':None,'wiener':'wiener',**nets}.items():
                a = inverse(enhance(z,net),8192) if net else y
                scores[name].extend(sisdr(x,a).tolist())
            if j==0 and kind=='keys':
                a = y[:5].flatten()
                b = process(a,nets['multi'])
                (RUN/'keyboard.wav').write_bytes(wav(torch.cat((a,torch.zeros(4000),b))))
        results[kind] = {k:sum(v)/len(v) for k,v in scores.items()}
        print(kind,results[kind])
    (RUN/'external.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    test()
