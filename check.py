"""Run deterministically without touching any user recordings."""
import json, io, hashlib, sys
from pathlib import Path
from unittest.mock import patch
from voice import torch, read, wav, RUN, ROOT, process, model, inverse, spec
from train import corpus, batch
import adapt

def check():
    digest=hashlib.sha256((ROOT/'fsdd.zip').read_bytes()).hexdigest()
    assert digest=='63938a0ef8dee8870149d18fd455ff86e5edb1c7a783b87dd39f23a730cb6d53'
    a,b,c=corpus()
    x,y=batch(c[:6],548,0)
    assert torch.allclose(x.square().sum(1),(y-x).square().sum(1),rtol=.00001)
    assert torch.allclose(x,inverse(spec(x),8192),atol=.00001)
    for method in ['base','multi','scales','sub','wiener']:
        for v in [torch.zeros(800),y.flatten()]:
            out=process(v,method)
            assert out.size()==v.size() and out.isfinite().all()
    demo=read(RUN/'input.wav')
    assert len(demo)==40960
    assert len(read(io.BytesIO(wav(demo))))==len(demo)
    scores=json.loads((RUN/'results.json').read_text())['scores']
    ext=json.loads((RUN/'external.json').read_text())
    assert abs(ext['synthetic']['multi']-scores['0']['multi'][0])<.001
    assert len((RUN/'groups.csv').read_text().splitlines())==2001
    try:
        adapt.split_record(demo)
        raise AssertionError('short input should fail')
    except ValueError:
        pass
    print('PASS: corpus, SNR, STFT, inference, WAV, scores, recording constraints')
    if '--adapt' in sys.argv:
        import train,voice
        work=ROOT/'tools/fixture'
        work.mkdir(exist_ok=True)
        torch.manual_seed(77)
        (work/'noise.wav').write_bytes(wav(.05*torch.randn(8000*16)))
        (work/'speech.wav').write_bytes(wav(torch.cat(a[:40])))
        original=model('multi')
        def temporary_model(name):
            if name=='multi':
                return original
            with patch.object(voice,'RUN',work):
                return model(name)
        with patch.object(adapt,'LOCAL',work), patch.object(adapt,'RUN',work), patch.object(train,'RUN',work), patch.object(adapt,'model',temporary_model):
            result=adapt.adapt(lambda row:None)
            assert result['with_voice'] and torch.isfinite(torch.tensor(result['after']))
            from personal_deck import personalize
            from zipfile import ZipFile
            with ZipFile(io.BytesIO(personalize(result))) as z:
                assert z.testzip() is None and ('%.2f'%result['after']).encode() in z.read('ppt/slides/slide9.xml')
                assert len([k for k in z.namelist() if k.endswith('.wav')])==2
            print('PASS: isolated five-epoch adaptation with synthetic fixtures')

if __name__=='__main__':
    check()


