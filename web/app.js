const {createApp,nextTick}=Vue
let ctx,recorder,chart,timer,clock,version=0
const player=new Audio(), urls=['','']
async function api(path,body){
 const res=await fetch(path,body===undefined?{}:{method:'POST',headers:{'X-ClearVoice':'1'},body})
 if(!res.ok) throw Error((await res.json()).detail||'处理失败')
 return res
}
function encode(buffer){
 const n=buffer.length,data=new DataView(new ArrayBuffer(44+n*2)),sr=buffer.sampleRate
 function str(i,s){[...s].forEach((c,j)=>data.setUint8(i+j,c.charCodeAt(0)))}
 str(0,'RIFF');data.setUint32(4,36+n*2,true);str(8,'WAVEfmt ');data.setUint32(16,16,true)
 data.setUint16(20,1,true);data.setUint16(22,1,true);data.setUint32(24,sr,true);data.setUint32(28,2*sr,true)
 data.setUint16(32,2,true);data.setUint16(34,16,true);str(36,'data');data.setUint32(40,n*2,true)
 const x=new Float32Array(n);for(let c=0;c<buffer.numberOfChannels;c++){const raw=buffer.getChannelData(c);for(let i=0;i<n;i++)x[i]+=raw[i]/buffer.numberOfChannels}
 for(let i=0;i<n;i++)data.setInt16(44+i*2,Math.max(-1,Math.min(1,x[i]))*32767,true)
 return new Blob([data.buffer],{type:'audio/wav'})
}
function draw(id,x){
 const c=document.getElementById('wave'+id),g=c.getContext('2d')
 g.clearRect(0,0,c.width,c.height);g.fillStyle=id?'#67e6c3':'#83aaca'
 const step=x.length/c.width
 for(let i=0;i<c.width;i++){
  let v=0
  for(let j=Math.floor(step*i);j<step*(i+1)&&j<x.length;j++)v=Math.max(v,Math.abs(x[j]))
  g.fillRect(i,65-63*v,1,1+126*v)
 }
}
async function spectrum(id,blob,token){
 const bytes=new Uint8Array(await (await api('/spectrum',blob)).arrayBuffer())
 if(token!==version)return
 const g=document.getElementById('spec'+id).getContext('2d'),img=g.createImageData(800,129)
 bytes.forEach((n,i)=>{
  const v=n/255,j=4*((128-Math.floor(i/800))*800+i%800)
  img.data[j]=10+235*v**3;img.data[j+1]=19+211*v;img.data[j+2]=30+165*Math.sin(v*2.4);img.data[j+3]=255
 })
 g.putImageData(img,0,0)
}
const app=createApp({
 data:()=>({tabs:['工作台','个人适配','实验结果'],page:0,msg:'',active:0,filename:'请选择录音',duration:0,position:0,playing:false,recording:false,busy:false,method:'multi',output:'',resultName:'',rtf:'',report:{},metric:'val',snr:0,names:{raw:'原始录音',sub:'谱减法',wiener:'维纳滤波',base:'基础 CRN',multi:'多尺度 CRN',personal:'个人模型'}}),
 computed:{options(){const x={...this.names};delete x.raw;if(!this.report.personal)delete x.personal;return x}},
 async mounted(){
  player.ontimeupdate=()=>this.position=player.currentTime
  player.onpause=()=>this.playing=false
  player.onplay=()=>this.playing=true
  player.onended=()=>{player.currentTime=0}
  window.onresize=()=>chart?.resize()
  await this.refresh();await this.demo()
 },
 methods:{
  tell(s){clearTimeout(timer);this.msg=s;timer=setTimeout(()=>this.msg='',4300)},
  async refresh(){this.report=await(await api('/report')).json();if(this.report.job.busy)setTimeout(()=>this.refresh(),1000)},
  async go(i){this.page=i;await nextTick();if(i===2)this.plot()},
  plot(){
   chart??=echarts.init(document.querySelector('#chart'))
   chart.resize();chart.setOption({color:['#86aed8','#6ce1bb'],tooltip:{trigger:'axis'},legend:{textStyle:{color:'#a8c0d2'},top:12},grid:{left:58,right:30,bottom:32},xAxis:{type:'category',data:this.report.multi.map(a=>'轮 '+a.epoch),axisLabel:{color:'#97afba'}},yAxis:{type:'value',scale:true,axisLabel:{color:'#97afba'},splitLine:{lineStyle:{color:'#2b3944'}}},series:['base','multi'].map(k=>({name:this.names[k],type:'line',data:this.report[k].map(a=>+a[this.metric].toFixed(4))}))})
  },
  async demo(keys=false){if(this.busy)return;await this.load(await(await api('/demo?keys='+keys)).blob(),keys?'公开示例　/　英语数字与键盘声':'公开示例　/　英语数字与合成噪声');await this.run();this.select(0)},
  async openFile(e){const f=e.target.files[0];e.target.value='';if(f&&!this.busy)await this.load(f,f.name)},
  async load(file,name){
   if(file.size>36e6)throw Error('请导入小于 36 MB 的文件')
   ctx??=new AudioContext({sampleRate:8000})
   const buf=await ctx.decodeAudioData(await file.arrayBuffer())
   if(buf.duration<.08||buf.duration>180)throw Error('音频长度应为 0.08 至 180 秒')
   version++;player.pause();this.position=0;this.active=0;this.output=this.rtf=this.resultName=''
   urls.forEach((u,i)=>{if(u)URL.revokeObjectURL(u);urls[i]=''})
   const blob=encode(buf);this.file=blob;this.filename=name;this.duration=buf.duration
   player.src=urls[0]=URL.createObjectURL(blob)
   document.querySelectorAll('canvas').forEach(c=>c.getContext('2d').clearRect(0,0,c.width,c.height))
   draw(0,buf.getChannelData(0));await spectrum(0,blob,version)
  },
  async run(){
   if(!this.file||this.busy)return
   const token=version,k=this.method
   this.busy=true
   try{
    const res=await api('/enhance/'+k,this.file),blob=await res.blob(),buf=await ctx.decodeAudioData(await blob.arrayBuffer())
    if(version!==token)return
    this.rtf=(+res.headers.get('x-rtf')).toFixed(4);this.resultName=this.names[k]
    if(urls[1])URL.revokeObjectURL(urls[1])
    urls[1]=this.output=URL.createObjectURL(blob);draw(1,buf.getChannelData(0));this.select(1)
    await spectrum(1,blob,token)
   }finally{this.busy=false}
  },
  select(i){if(!urls[i])return;const t=player.currentTime,p=!player.paused;this.active=i
   if(player.src===urls[i])return
   player.src=urls[i];player.currentTime=t;if(p)player.play().catch(()=>{})},
  seek(e,i){if(!urls[i])return;this.select(i);const r=e.currentTarget.getBoundingClientRect();player.currentTime=this.duration*(e.clientX-r.left)/r.width},
  toggle(){if(player.paused)player.play().catch(e=>this.tell(e.message));else player.pause()},
  async record(){
   if(this.recording){recorder.stop();return}
   player.pause()
   const stream=await navigator.mediaDevices.getUserMedia({audio:{noiseSuppression:false,echoCancellation:false,autoGainControl:false}})
   const chunks=[]
   try{recorder=new MediaRecorder(stream);recorder.ondataavailable=e=>chunks.push(e.data)
   recorder.onstop=async()=>{clearTimeout(clock);stream.getTracks().forEach(t=>t.stop());this.recording=false
    try{await this.load(new Blob(chunks,{type:recorder.mimeType}),'本机录音')}catch(e){this.tell(e.message)}}
   recorder.start();this.recording=true;clock=setTimeout(()=>recorder.stop(),175000)
   }catch(e){stream.getTracks().forEach(t=>t.stop());throw e}
  },
  async save(k){if(!this.file)return;await api('/save/'+k,this.file);await this.refresh();this.tell('录音已保存到本机')},
  async fit(){await api('/train','');await this.refresh()}
 }
})
app.config.errorHandler=(e,vm)=>vm?.tell?vm.tell(e.message):console.error(e)
app.mount('#app')
window.addEventListener('unhandledrejection',e=>alert(e.reason.message))

