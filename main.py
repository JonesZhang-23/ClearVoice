"""Local-only desktop web application."""
import io, json, time, threading
from typing import Literal
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool
import uvicorn
from voice import ROOT, RUN, LOCAL, SR, read, process, wav, spec, torch, model
from adapt import adapt, split_record

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1','localhost','testserver'])
job = {'busy':False}
lock = threading.Lock()
networks = {}


def load():
    networks.update({k:model(k) for k in ('multi','base')})

load()

async def audio(request):
    if request.headers.get('x-clearvoice') != '1':
        raise HTTPException(403,'仅限本地工作台')
    if int(request.headers.get('content-length','0')) not in range(44,36000001):
        raise HTTPException(413,'文件为空或超过 36 MB')
    try:
        return read(io.BytesIO(await request.body()))
    except Exception as exc:
        raise HTTPException(400,'请使用 0.08 至 180 秒的有效 WAV 文件') from exc

@app.get('/demo')
def demo(keys:bool=False):
    if keys:
        return Response(wav(read(RUN/'keyboard.wav')[:40960]),media_type='audio/wav')
    return FileResponse(RUN/'input.wav',media_type='audio/wav')

@app.post('/enhance/{method}')
async def transform(method:Literal['base','multi','wiener','sub','personal'],request:Request):
    a = await audio(request)
    if method=='personal' and (job['busy'] or not (RUN/'personal.pt').exists()):
        raise HTTPException(409,'请先完成个人微调')
    start = time.perf_counter()
    y = await run_in_threadpool(process,a,networks.get(method,method))
    return Response(wav(y),media_type='audio/wav',headers={'X-RTF':str((time.perf_counter()-start)*SR/len(a))})

@app.post('/spectrum')
async def spectrum(request:Request):
    a = await audio(request)
    mag = spec(a).abs()
    db = 20*(mag/mag.amax().clamp_min(.001)+1e-6).log10()
    pixels = torch.nn.functional.adaptive_max_pool1d(db[None],800)[0]
    return Response(((pixels+65)*255/65).clamp(0,255).byte().numpy().tobytes(),media_type='application/octet-stream')

@app.post('/save/{kind}')
async def save(kind:Literal['noise','speech'],request:Request):
    a = await audio(request)
    try:
        split_record(a)
    except ValueError as e:
        raise HTTPException(400,str(e)) from e
    with lock:
        if job['busy']:
            raise HTTPException(409,'正在训练，请稍后再试')
        path = LOCAL/(kind+'.wav')
        if path.exists():
            path.replace(LOCAL/(kind+'_'+str(time.time_ns())+'.wav'))
        path.write_bytes(wav(a))
    return {'seconds':len(a)/SR}

def fit():
    try:
        job['result'] = adapt(lambda row:job.update(epoch=row))
    except Exception as e:
        job['error'] = str(e)
    finally:
        job['busy'] = False

@app.post('/train')
def start(request:Request):
    if request.headers.get('x-clearvoice')!='1':
        raise HTTPException(403)
    with lock:
        if job['busy'] or not (LOCAL/'noise.wav').exists():
            raise HTTPException(409,'请先保存背景噪声，且勿重复启动')
        job.clear()
        job['busy']=True
        threading.Thread(target=fit,daemon=True).start()
    return job

@app.get('/report')
def report():
    results = {k:json.loads((RUN/(k+'.json')).read_text()) for k in ('base','multi','results','external','adaptation')
               if (RUN/(k+'.json')).exists()}
    return dict(job=job, files=[k for k in ('noise','speech') if (LOCAL/(k+'.wav')).exists()],
                personal=(RUN/'personal.pt').exists(), ppt_template=(ROOT/'slides/ClearVoice_答辩版.pptx').exists(),**results)

@app.get('/personal.pptx')
def personal_ppt():
    from personal_deck import personalize
    file = RUN/'adaptation.json'
    if job['busy'] or not file.exists():
        raise HTTPException(409,'请先完成微调')
    if not (ROOT/'slides/ClearVoice_答辩版.pptx').exists():
        raise HTTPException(404,'本地未配置 PPT 模板')
    return Response(personalize(json.loads(file.read_text())),
                    media_type='application/vnd.openxmlformats-officedocument.presentationml.presentation',
                    headers={'Content-Disposition':'attachment; filename="ClearVoice-Personal.pptx"'})

app.mount('/',StaticFiles(directory=ROOT/'web',html=True))
if __name__=='__main__':
    if '--open' in __import__('sys').argv:
        def browser():
            import urllib.request, webbrowser
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(80):
                try:
                    with opener.open('http://127.0.0.1:8765/report',timeout=1) as r:
                        if 'results' in json.load(r):
                            webbrowser.open('http://127.0.0.1:8765/')
                            return
                except (OSError, ValueError):
                    time.sleep(.25)
        threading.Thread(target=browser,daemon=True).start()
    uvicorn.run(app, host='127.0.0.1',port=8765,access_log=False)





