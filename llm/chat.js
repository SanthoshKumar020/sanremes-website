// SanRemes LLM v2 (2.65M params) running 100% in your browser.
// No server, no API key, nothing you type leaves this page.
(function(){
"use strict";
const SPECIALS=["<pad>","<bos>","<eos>","<system>","<user>","<assistant>","<tool_call>","<tool_result>"];
const D=192,L=6,H=6,HKV=2,DH=32,FF=512,V=1536;
let W=null,merges=null,rank=null,ready=null;
async function load(){
  if(ready)return ready;
  ready=(async()=>{
    const base=document.currentScript?new URL('.',document.currentScript.src):new URL('llm/',location.href);
    const [meta,buf]=await Promise.all([
      fetch(new URL('model.json',base)).then(r=>r.json()),
      fetch(new URL('weights.bin',base)).then(r=>r.arrayBuffer())]);
    const q=new Int8Array(buf); W={};
    for(const t of meta.tensors){
      if(t.fp32){W[t.name]=Float32Array.from(t.fp32);continue;}
      const[rows,cols]=t.shape,f=new Float32Array(rows*cols);
      for(let r=0;r<rows;r++){const s=t.scales[r],o=t.off+r*cols;
        for(let c=0;c<cols;c++)f[r*cols+c]=q[o+c]*s;}
      W[t.name]=f;
    }
    merges=meta.merges; rank=new Map(merges.map((m,i)=>[m[0]+','+m[1],i]));
  })();
  return ready;
}
function encodeWord(word){
  let ids=[...new TextEncoder().encode(word)].map(b=>8+b);
  while(ids.length>=2){
    let br=1e9,bp=null;
    for(let i=0;i<ids.length-1;i++){const r=rank.get(ids[i]+','+ids[i+1]);
      if(r!==undefined&&r<br){br=r;bp=[ids[i],ids[i+1]];}}
    if(!bp)break;
    const nid=264+br,out=[];
    for(let i=0;i<ids.length;){if(i<ids.length-1&&ids[i]===bp[0]&&ids[i+1]===bp[1]){out.push(nid);i+=2;}else out.push(ids[i++]);}
    ids=out;
  }
  return ids;
}
function encode(text){
  const ids=[],re=new RegExp('('+SPECIALS.map(s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')).join('|')+')');
  for(const part of text.split(re)){if(!part)continue;
    const si=SPECIALS.indexOf(part);
    if(si>=0)ids.push(si);
    else for(const w of part.match(/\S+|\s+/g)||[])ids.push(...encodeWord(w));}
  return ids;
}
const tokBytesCache={};
function tokBytes(tid){
  if(tokBytesCache[tid])return tokBytesCache[tid];
  let b;
  if(tid<8)b=new TextEncoder().encode(SPECIALS[tid]);
  else if(tid<264)b=new Uint8Array([tid-8]);
  else{const[a,c]=merges[tid-264],x=tokBytes(a),y=tokBytes(c);
    b=new Uint8Array(x.length+y.length);b.set(x);b.set(y,x.length);}
  return tokBytesCache[tid]=b;
}
function decode(ids){
  let len=0;const parts=ids.filter(t=>t>=8).map(t=>{const b=tokBytes(t);len+=b.length;return b;});
  const all=new Uint8Array(len);let o=0;
  for(const b of parts){all.set(b,o);o+=b.length;}
  return new TextDecoder().decode(all);
}
function rms(x,g){
  let s=0;for(let i=0;i<D;i++)s+=x[i]*x[i];
  const r=1/Math.sqrt(s/D+1e-5),out=new Float32Array(D);
  for(let i=0;i<D;i++)out[i]=x[i]*r*g[i];
  return out;
}
function matvec(w,rows,cols,x){
  const out=new Float32Array(rows);
  for(let r=0;r<rows;r++){let s=0;const o=r*cols;
    for(let c=0;c<cols;c++)s+=w[o+c]*x[c];out[r]=s;}
  return out;
}
function rope(vec,heads,pos){
  for(let h=0;h<heads;h++)for(let i=0;i<DH;i+=2){
    const ang=pos*Math.pow(10000,-i/DH),c=Math.cos(ang),s=Math.sin(ang);
    const o=h*DH+i,a=vec[o],b=vec[o+1];
    vec[o]=a*c-b*s;vec[o+1]=a*s+b*c;}
}
// one token forward with KV cache; returns logits
function step(tid,pos,cache){
  let x=W.tok_emb.slice(tid*D,tid*D+D);
  for(let l=0;l<L;l++){
    const p='l'+l+'.',h=rms(x,W[p+'ln1']);
    const q=matvec(W[p+'wq'],D,D,h),k=matvec(W[p+'wk'],HKV*DH,D,h),v=matvec(W[p+'wv'],HKV*DH,D,h);
    rope(q,H,pos);rope(k,HKV,pos);
    cache[l].k.push(k);cache[l].v.push(v);
    const y=new Float32Array(D),T=cache[l].k.length;
    for(let hd=0;hd<H;hd++){
      const kvh=Math.floor(hd/(H/HKV)),scores=new Float32Array(T);
      let mx=-1e30;
      for(let t=0;t<T;t++){let s=0;const kk=cache[l].k[t];
        for(let i=0;i<DH;i++)s+=q[hd*DH+i]*kk[kvh*DH+i];
        scores[t]=s/Math.sqrt(DH);if(scores[t]>mx)mx=scores[t];}
      let sum=0;for(let t=0;t<T;t++){scores[t]=Math.exp(scores[t]-mx);sum+=scores[t];}
      for(let t=0;t<T;t++){const w=scores[t]/sum,vv=cache[l].v[t];
        for(let i=0;i<DH;i++)y[hd*DH+i]+=w*vv[kvh*DH+i];}
    }
    const ao=matvec(W[p+'wo'],D,D,y);
    for(let i=0;i<D;i++)x[i]+=ao[i];
    const h2=rms(x,W[p+'ln2']);
    const a=matvec(W[p+'wg'],FF,D,h2),b=matvec(W[p+'wu'],FF,D,h2),hid=new Float32Array(FF);
    for(let i=0;i<FF;i++)hid[i]=(a[i]/(1+Math.exp(-a[i])))*b[i];
    const mo=matvec(W[p+'wd'],D,FF,hid);
    for(let i=0;i<D;i++)x[i]+=mo[i];
  }
  return matvec(W.tok_emb,V,D,rms(x,W.ln_f));
}
async function reply(user,onToken){
  await load();
  const prompt='<bos><system>You are SanRemes Assistant, a helpful local AI. Ask before risky actions.<user>'+user+'<assistant>';
  const ids=encode(prompt),cache=Array.from({length:L},()=>({k:[],v:[]}));
  let logits=null;
  for(let i=0;i<ids.length;i++)logits=step(ids[i],i,cache);
  const out=[],seen=new Set(ids);
  for(let n=0;n<90;n++){
    // greedy with repetition penalty (matches app temperature=0 setting)
    let best=0,bv=-1e30;
    for(let t=0;t<V;t++){let s=logits[t];
      if(seen.has(t))s=s>0?s/1.1:s*1.1;
      if(s>bv){bv=s;best=t;}}
    if(best===2||best===4||best===0)break;
    out.push(best);seen.add(best);
    if(onToken)onToken(decode(out));
    logits=step(best,ids.length+n,cache);
    if(n%8===7)await new Promise(r=>setTimeout(r,0));
  }
  return decode(out).replace(/<tool_call>|<tool_result>/g,'').trim();
}
// ---- chat widget ----
function widget(){
  const css=document.createElement('style');
  css.textContent='#sr-chat-btn{position:fixed;right:18px;bottom:18px;z-index:999;background:#16a34a;color:#fff;border:0;border-radius:999px;padding:13px 20px;font:700 15px system-ui;cursor:pointer;box-shadow:0 8px 30px rgba(0,0,0,.35)}'
  +'#sr-chat{position:fixed;right:18px;bottom:76px;z-index:999;width:min(360px,92vw);height:min(520px,72vh);display:none;flex-direction:column;background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:16px;overflow:hidden;font:14px system-ui;box-shadow:0 18px 50px rgba(0,0,0,.5)}'
  +'#sr-chat header{padding:13px 16px;background:#111c33;font-weight:800}#sr-chat header small{display:block;font-weight:400;color:#94a3b8;margin-top:2px}'
  +'#sr-msgs{flex:1;overflow:auto;padding:14px;display:flex;flex-direction:column;gap:9px}'
  +'.sr-m{max-width:86%;padding:9px 12px;border-radius:13px;line-height:1.45;white-space:pre-wrap}.sr-u{align-self:flex-end;background:#16a34a;color:#fff}.sr-a{align-self:flex-start;background:#1e293b}'
  +'#sr-form{display:flex;gap:8px;padding:11px;border-top:1px solid #334155}#sr-in{flex:1;background:#020617;color:#fff;border:1px solid #475569;border-radius:10px;padding:10px}#sr-send{background:#16a34a;color:#fff;border:0;border-radius:10px;padding:0 16px;font-weight:700;cursor:pointer}';
  document.head.appendChild(css);
  const btn=document.createElement('button');btn.id='sr-chat-btn';btn.textContent='💬 Ask SanRemes AI';
  const box=document.createElement('div');box.id='sr-chat';
  box.innerHTML='<header>SanRemes Assistant<small>Our own tiny LLM — runs in your browser, no server. Small specialist, not ChatGPT.</small></header>'
    +'<div id="sr-msgs"><div class="sr-m sr-a">Hi! I am SanRemes Assistant, running fully in your browser. Ask me what SanRemes is or what our AI employees can do.</div></div>'
    +'<form id="sr-form"><input id="sr-in" placeholder="Ask something…" autocomplete="off"><button id="sr-send">Send</button></form>';
  document.body.append(btn,box);
  const msgs=box.querySelector('#sr-msgs'),input=box.querySelector('#sr-in');
  btn.onclick=()=>{box.style.display=box.style.display==='flex'?'none':'flex';input.focus();load();};
  box.querySelector('#sr-form').onsubmit=async e=>{
    e.preventDefault();const q=input.value.trim();if(!q)return;input.value='';
    const u=document.createElement('div');u.className='sr-m sr-u';u.textContent=q;msgs.appendChild(u);
    const a=document.createElement('div');a.className='sr-m sr-a';a.textContent='Thinking… (first reply loads the 2.7MB model)';msgs.appendChild(a);
    msgs.scrollTop=msgs.scrollHeight;
    try{const r=await reply(q,t=>{a.textContent=t;msgs.scrollTop=msgs.scrollHeight;});
      a.textContent=r||'I could not answer that one. Email AUDIT to kumarsanthosh2743@gmail.com for a human reply.';
    }catch(err){a.textContent='Model failed to load on this connection. Email AUDIT to kumarsanthosh2743@gmail.com.';}
    msgs.scrollTop=msgs.scrollHeight;
  };
}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',widget);else widget();
window.SanRemesLLM={reply,load};
})();
