"""Evaluate equal-length mixtures, measure intelligibility over 5 consecutive examples."""
import json, time, csv, random
import numpy as np
from pystoi import stoi
from train import batch, corpus
from voice import RUN, model, spec, enhance, inverse, torch, sisdr, SR, wav, process


@torch.inference_mode()
def evaluate():
    data = corpus()[2]
    random.Random(44).shuffle(data)
    nets = {k:model(k) for k in ['base','multi']}
    methods = {'raw':None, 'sub':'sub', 'wiener':'wiener', **nets}
    rows = []
    scores = {}
    for snr in [-5, 0, 5, 10]:
        per_method = {k:[] for k in methods}
        for start in range(0,500,50):
            x,y = batch(data[start:start+50], 78000+start, snr)
            z = spec(y)
            for name, net in methods.items():
                o = y if net is None else inverse(enhance(z,net), x.size(1))
                v = sisdr(x,o)
                for j in range(0,50,5):
                    a = x[j:j+5].flatten().numpy()
                    b = o[j:j+5].flatten().numpy()
                    intelligibility = stoi(a,b,SR,extended=False)
                    per_method[name].append([v[j:j+5].mean().item(),intelligibility])
                    rows.append([snr,name,(start+j)//5,*per_method[name][-1]])
            if snr == 0 and start == 0:
                sample = y[:5].flatten()
                demo = process(sample,nets['multi'])
                for k,arr in [('clean',x[:5].flatten()),('input',sample),('output',demo),
                              ('compare',torch.cat([sample,torch.zeros(4000),demo]))]:
                    (RUN/(k+'.wav')).write_bytes(wav(arr))
        scores[snr] = {k:np.mean(v,0).tolist() for k,v in per_method.items()}
        print(snr, scores[snr],flush=True)
    with (RUN/'groups.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['snr','method','group','si_sdr','stoi'])
        w.writerows(rows)
    perf = {}
    for name,net in nets.items():
        ts = []
        for _ in range(11):
            start = time.perf_counter()
            process(sample,net)
            ts.append((time.perf_counter()-start)*SR/len(sample))
        perf[name] = dict(rtf=float(np.median(ts[1:])), params=sum(p.numel() for p in net.parameters()))
    (RUN/'results.json').write_text(json.dumps(dict(scores=scores,perf=perf),indent=2))

if __name__=='__main__':
    evaluate()
