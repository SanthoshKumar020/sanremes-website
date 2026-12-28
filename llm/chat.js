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
  // Never surface raw tool markup: the model sometimes emits literal
  // </tool_call> byte tokens (special ids are already filtered in decode).
  return decode(out).replace(/<\/?(tool_call|tool_result|system|user|assistant|bos|eos|pad)>/g,'').trim();
}
// ---- hybrid router: curated FAQ first, tiny LLM only as gated fallback ----
// The 2.65M model garbles paraphrased questions, so anything we can answer
// exactly from the site is answered exactly. The model only sees questions
// no intent matches, and its output must pass qualityGate() or the visitor
// gets the AUDIT fallback instead of nonsense.
const SITE=(()=>{try{return new URL('../',document.currentScript.src).href;}catch(e){return location.href;}})();
const MAIL='kumarsanthosh2743@gmail.com';
const AUDIT_LINK={href:'mailto:'+MAIL+'?subject=AUDIT%20-%20Free%2015-min%20check',label:'Email AUDIT — free 15-min check'};
const FALLBACK='I am a small specialist model, so I could not answer that one reliably. '
  +'Try one of the suggested questions below, or email AUDIT to '+MAIL+' and a human will reply.';
const INTENTS=[
 [/^ ?(hi|hello|hey|vanakkam|namaste)( there)? ?$/,()=>({text:'Hi! I am SanRemes Assistant. Ask me about our services, pricing, the 175-service catalog, the SanRemes app, or the free audit.'})],
 [/\b(your name|who are you|whats your name|what is your name)\b/,()=>({text:'I am SanRemes Assistant — the small in-browser model of SanRemes AI Solutions. I run fully on this page, no server. I am a small specialist, not ChatGPT, so for anything detailed a human reply is one AUDIT email away.',link:AUDIT_LINK})],
 [/\b(list|show|tell|give|name|see|browse|view|display|enumerate)\b[^.]*\b(services?|offerings?|catalog|catalogue)\b|\b(services?|offerings?)\b[^.]*\b(list|all|available|provided?|offered?)\b|\ball (your |the )?services\b|\bservices list\b/,()=>({text:'Our services: WhatsApp and voice agents, AI agents, CRM, web development, app development, data engineering, and scheduled cron bots — 175 AI-automation services across 19 categories (marketing, sales, support, finance, HR, operations, e-commerce, real estate, healthcare admin, education, legal admin, data and more). Any repetitive job becomes an AI employee that drafts and queues work for your approval; nothing sends, posts or pays without your OK.',link:{href:SITE+'services.html',label:'Browse all 175 services'}})],
 [/\b175\b/,()=>({text:'We list 175 AI-automation services across 19 categories — marketing, sales, support, finance, HR, operations, e-commerce, real estate, healthcare admin, education, legal admin, data and more. Each is custom-built per client, approval-gated: nothing sends, posts or pays without your OK.',link:{href:SITE+'services.html',label:'Browse all 175 services'}})],
 [/\b(audit|free check|free consultation|get started|start with|book a call|demo)\b/,()=>({text:'Start with a free 15-minute audit: tell us how enquiries reach you today and we show where leads leak and what fixing it costs — fixed price, no obligation. Email AUDIT to '+MAIL+'.',link:AUDIT_LINK})],
 [/\b(contact|email|reach you|phone|whatsapp number|talk to (a )?human|human)\b/,()=>({text:'Email us at '+MAIL+' — send AUDIT for the free 15-minute check. We are based in India and serve businesses worldwide (India, US, UK, UAE and beyond).',link:AUDIT_LINK})],
 [/\b(country|countries|worldwide|international|uk|europe|usa|united states|uae|dubai|india|where are you|location|based)\b/,()=>({text:'Based in India, serving businesses worldwide — India, US, UK, UAE and beyond. Service pricing is in INR for India; USD/GBP/EUR pricing on request for international clients. The SanRemes app shows prices in your country currency: India ₹399/mo, UK £19/mo, Europe €19/mo, rest of world $19/mo.'})],
 [/\b(trial|free trial)\b/,()=>({text:'SanRemes Pro has a 14-day free trial. The app itself is free to download with a built-in local LLM — no API key needed to start, works offline after first setup. Pro: India ₹399/mo, UK £19/mo, Europe €19/mo, rest $19/mo. Paid checkout is opening soon.',link:{href:'https://github.com/SanthoshKumar020/SanRemes/releases/tag/v1.6.0',label:'Download SanRemes v1.6.0 — free'}})],
 [/\b(app|desktop|download|install|windows|mac|linux|product|software)\b/,()=>({text:'SanRemes is our free, local-first desktop app: run your company with AI employees — set a goal, approve your AI team and tools, and every send, payment and delete needs your approval. Free local LLM built in (v1.6.0), 322 bot role templates, approval queue, scheduled cron bots. Windows installer; macOS/Linux from source. Honest limit: the free local model is a small specialist, not a ChatGPT replacement. Pro is ₹399/mo in India (£19 UK, €19 Europe, $19 elsewhere) with a 14-day free trial; paid checkout opening soon.',link:{href:'https://github.com/SanthoshKumar020/SanRemes/releases/tag/v1.6.0',label:'Download SanRemes v1.6.0 — free'}})],
 [/\b(price|pricing|cost|charge|how much|rate|fee|pilot|package)\b/,()=>({text:'Fixed founding prices (India): Lead-Reply System ₹24,999 setup + ₹3,999/mo care (14-day pilot ₹9,999, credited to setup). Custom AI Employee Pilot ₹14,999 for 14 days, credited; care from ₹3,999/mo. Website ₹19,999–₹29,999. App development ₹49,999+. CRM Sprint ₹19,999–₹29,999. Data pipeline ₹40,000–₹80,000. 50% advance, 50% on go-live. Platform fees are paid by you directly in your own name. International USD/GBP/EUR pricing on request.',link:{href:SITE+'#pricing',label:'See full pricing'}})],
 [/\b(safe|approval|approve|control|permission|privacy|data|lock-in|lock in)\b/,()=>({text:'Approval-gated by design: AI employees draft, monitor and queue work, but every send, post, payment and delete needs human approval, with logs on every action. You own your accounts, data and numbers — no lock-in. This chat model runs in your browser; nothing you type here leaves the page.'})],
 [/\b(whatsapp|lead|leads|enquir|inquir|missed call|booking|appointment)\b/,()=>({text:'Our hero offer is the Lead-Reply System: WhatsApp Business API bot + CRM + follow-up reminders + human handoff. Replies in seconds, 24×7, every lead saved to CRM, staff training included. ₹24,999 setup + ₹3,999/mo care, live in 7–10 days; 14-day pilot ₹9,999 credited to setup.',link:AUDIT_LINK})],
 [/\b(websites?|web development|web dev|sites?)\b/,()=>({text:'Web development: a fast 5–8 page website that gets enquiries — WhatsApp click-to-chat, Google Business Profile, basic SEO, form → CRM. Next.js / Strapi / WordPress, live in 7–14 days, ₹19,999–₹29,999 in India; USD pricing on request.'})],
 [/\b(mobile app|app development|flutter|android|ios)\b/,()=>({text:'App development: Flutter apps for bookings, catalogues and internal tools — fixed scope from ₹49,999 in India, 50% advance, Android first and iOS ready, payments and login included. USD pricing on request.'})],
 [/\b(crm|zoho|hubspot)\b/,()=>({text:'CRM + Automation Sprint: Zoho/HubSpot setup, lead sources connected (forms, WhatsApp, IndiaMART, JustDial, Meta), pipeline + 3 automations + dashboard, automatic follow-up reminders. ₹19,999–₹29,999 in India; care plan optional ₹2,999/mo.'})],
 [/\b(data|pipeline|dashboard|etl|sql|python|databricks|airflow)\b/,()=>({text:'Data engineering: SQL, Python, PySpark, Databricks, Airflow and AWS pipelines and dashboards — documented, handed over, yours. One pipeline at a fixed price: India ₹40,000–₹80,000, foreign clients $20–30/hr.'})],
 [/\b(student|students|college|final year|mini project|viva|tutoring|project guidance)\b/,()=>({text:'College project guidance, done honestly: build-with-you mentoring for mini, final-year and portfolio projects (web, data, AI agents) that you understand and can defend in viva. Mini from ₹1,999, final-year guidance ₹6,999–₹9,999 per project (group can share), viva prep ₹999, tutoring ₹499/hr. We teach and review — no ghost work. Free scope call: DM PROJECT.',link:AUDIT_LINK})],
 [/\b(chat support|email support|customer support|support automation|support team|tickets?|helpdesk)\b/,()=>({text:'Chat + email support automation: AI auto-answers repetitive Tier-1 questions from your approved FAQs, drafts the rest for one-click approval, and escalates refunds, anger and VIP cases to your team with full context. Same team, 2–3× volume. Free demo on your top 20 FAQs; 14-day pilot ₹14,999 credited, setup ₹29,999 + ₹7,999/mo care in India, international on request.',link:AUDIT_LINK})],
 [/\b(invoice|invoices|payment|payments|finance|bookkeeping|expense|hr|hiring|resume|screening|marketing|content|social media|support|ecommerce|e-commerce|real estate|healthcare|education|legal)\b/,()=>({text:'Yes — that is in the 175-service catalog: finance/HR/operations (invoice and payment reminders, bookkeeping drafts, resume screening, interview scheduling), marketing and sales AI, support and voice agents, and industry admin for e-commerce, real estate, healthcare, education and legal. Money moves only with your approval. A custom AI employee pilot is ₹14,999 for 14 days in India, credited; international pricing on request.',link:{href:SITE+'services.html',label:'Browse all 175 services'}})],
 [/\b(service|services|offer|provide|do you do|what do you|can you do|automation|ai employee|cron)\b/,()=>({text:'We build AI automation for any department: WhatsApp and voice agents, AI agents, CRM, web development, app development, data engineering and scheduled cron bots — 175 services in the catalog. Any repetitive job becomes an AI employee that drafts, monitors and queues work for your approval; nothing sends, posts or pays without your OK. Start with the job losing you money first: unanswered leads.',link:{href:SITE+'services.html',label:'Browse all 175 services'}})],
 [/\b(who (is|are) sanremes|what is sanremes|about (you|sanremes|the company)|company)\b/,()=>({text:'SanRemes AI Solutions builds AI automation for any department — WhatsApp/voice agents, CRM, web and app development, data and cron bots — for businesses worldwide. One founder, a team of approval-gated AI employees, fixed prices, no lock-in: you own your accounts, data and numbers. SanRemes is also our desktop app for running a company with AI employees.',link:AUDIT_LINK})],
 [/\b(founder|owner|who runs|team)\b/,()=>({text:'SanRemes AI Solutions is run by its founder, Santhoshkumar Karthikeyan, from India, with a team of approval-gated AI employees — the same system we install for clients worldwide.'})],
 [/\b(how long|timeline|delivery|days|when)\b/,()=>({text:'Typical timelines: Lead-Reply System live in 7–10 days, website 7–14 days, custom AI employee pilot 14 days, data pipeline 2–4 weeks. Process: free 15-min audit, fixed proposal the same day, build with daily updates and a demo on day 3–4, then go-live, staff training and a day-30 report.'})],
 [/\b(thank|thanks|great|nice|good)\b/,()=>({text:'You are welcome! If you want, email AUDIT to '+MAIL+' for the free 15-minute check.',link:AUDIT_LINK})],
 [/\b(bye|goodbye)\b/,()=>({text:'Bye! Email AUDIT to '+MAIL+' anytime for the free 15-minute check.',link:AUDIT_LINK})],
];
function route(q){
  const s=' '+q.toLowerCase().replace(/['’]/g,'').replace(/[^a-z0-9₹£€$]+/g,' ').trim()+' ';
  for(const[re,fn]of INTENTS)if(re.test(s))return fn();
  return null;
}
const COMMON=new Set(('the of and a an to in is are was were be been being you your yours we our ours it its this that these those i me my he she they them his her their for on with as at by from or if then than so such into about over after before between through during each other more most many much own same only very can could will would shall should may might must do does did done have has had having not no yes all any both few nor too just also now here there when where why how what which who whom whose get gets got make makes made take use used using work works working need needs needed want help helps like new first one two three day days time way people business businesses company companies team teams service services price prices pricing cost costs free small large local data file files email emails message messages send sends sent sending approve approval approved check checks report reports list lists set setup start starts run runs running build builds built create add adds open close free trial download install windows computer browser server model models ai agent agents bot bots automation automated employee employees lead leads customer customers client clients whatsapp crm web app apps website websites development developer data pipeline pipelines dashboard dashboards marketing sales support finance operations founder india worldwide country countries contact audit question questions answer answers ask asked tell show give given know think see look find keep let put mean become leave feel talk turn move live bring happen write sit stand lose pay meet include continue learn change understand watch follow stop create speak allow add spend grow open walk win teach offer remember consider appear buy wait serve die send expect build stay fall cut reach kill remain suggest raise pass sell require report decide pull return explain hope carry break receive agree support hit produce eat cover catch draw choose cause point listen real place close fear check agree sign add computer card access choose connected sign needs approval').split(' '));
const DOMAIN=/\b(sanremes|ai|bot|bots|agent|agents|automation|whatsapp|crm|website|app|data|lead|leads|service|services|price|pricing|audit|employee|employees|cron|business|company|marketing|sales|support|invoice|booking)\b/;
function qualityGate(text){
  const t=(text||'').trim();
  if(t.length<12||t.length>700)return false;
  if(/[<>{}\\]|\uFFFD/.test(t))return false;
  // Raw tool/JSON/code must never reach a visitor (screenshot leak:
  // {"tool":"list_connector_status","args":{}}</tool_call>).
  if(/tool_call|tool_result|"tool"\s*:|"args"\s*:|list_connector|```|function\s*\(|=>|;\s*$|\b(args|kwargs|json|api_key)\b/i.test(t))return false;
  if(/^\s*[\[{]/.test(t))return false;
  if(/"[^"]+"\s*:/.test(t))return false; // JSON key:value shape
  if(/[.!?]["'][a-z]/.test(t))return false; // fragment like: approval."gress.
  const words=t.toLowerCase().replace(/[^a-z0-9\s]/g,' ').split(/\s+/).filter(Boolean);
  if(words.length<3||words.length>80)return false;
  const uniq=new Set(words).size;
  if(words.length>=12&&uniq/words.length<0.68)return false;
  const counts={};let max=0,maxContent=0;
  for(const w of words){counts[w]=(counts[w]||0)+1;
    if(counts[w]>max)max=counts[w];
    if(w.length>2&&!COMMON.has(w)&&counts[w]>maxContent)maxContent=counts[w];}
  if(max>=4)return false;
  if(words.length>=12&&maxContent>=3)return false;
  const bigrams={};let maxBi=0;
  for(let i=0;i<words.length-1;i++){const b=words[i]+' '+words[i+1];
    bigrams[b]=(bigrams[b]||0)+1;if(bigrams[b]>maxBi)maxBi=bigrams[b];}
  if(maxBi>=3)return false;
  const known=words.filter(w=>COMMON.has(w)||/^[0-9]+$/.test(w)).length;
  if(words.length>=10&&known/words.length<0.6)return false;
  const letters=t.replace(/[^a-zA-Z]/g,'').length;
  if(letters/t.length<0.55)return false;
  return true;
}
async function answer(q){
  const hit=route(q);
  if(hit)return{...hit,source:'faq'};
  // Off-topic questions never reach the tiny model: an honest fallback beats
  // a confident garble on a client-facing page.
  if(DOMAIN.test(q.toLowerCase())){
    try{
      const r=await reply(q);
      // Relevance gate: fluent-but-wrong answers (tiny model reciting a
      // memorised line) must share a content keyword with the question.
      const keys=q.toLowerCase().replace(/[^a-z0-9\s]/g,' ').split(/\s+/)
        .filter(w=>w.length>3&&!COMMON.has(w));
      const relevant=!keys.length||keys.some(k=>r.toLowerCase().includes(k.replace(/s$/,'')));
      const clean=r.replace(/<\/?[a-z_]+>/gi,'').trim();
      if(clean===r&&qualityGate(clean)&&relevant)return{text:clean,source:'llm'};
    }catch(e){/* fall through to fallback */}
  }
  return{text:FALLBACK,link:AUDIT_LINK,source:'fallback'};
}
// ---- chat widget ----
function widget(){
  const css=document.createElement('style');
  css.textContent='#sr-chat-btn{position:fixed;right:14px;bottom:calc(14px + env(safe-area-inset-bottom));z-index:999;background:#16a34a;color:#fff;border:0;border-radius:999px;padding:13px 20px;font:700 15px system-ui;cursor:pointer;box-shadow:0 8px 30px rgba(0,0,0,.35)}'
  +'#sr-chat{position:fixed;right:12px;bottom:calc(72px + env(safe-area-inset-bottom));z-index:999;width:min(380px,calc(100vw - 24px));height:min(560px,calc(100dvh - 96px));display:none;flex-direction:column;background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:16px;overflow:hidden;font:14px system-ui;box-shadow:0 18px 50px rgba(0,0,0,.5)}'
  +'#sr-chat header{padding:13px 16px;background:#111c33;font-weight:800;display:flex;justify-content:space-between;gap:10px}#sr-chat header small{display:block;font-weight:400;color:#94a3b8;margin-top:2px;line-height:1.4}'
  +'#sr-close{background:none;border:0;color:#94a3b8;font-size:20px;line-height:1;cursor:pointer;padding:2px 4px;height:fit-content}'
  +'#sr-msgs{flex:1;overflow:auto;padding:14px;display:flex;flex-direction:column;gap:9px}'
  +'.sr-m{max-width:88%;padding:9px 12px;border-radius:13px;line-height:1.45;white-space:pre-wrap;overflow-wrap:anywhere}.sr-u{align-self:flex-end;background:#16a34a;color:#fff}.sr-a{align-self:flex-start;background:#1e293b}'
  +'.sr-m a{display:inline-block;margin-top:8px;background:#16a34a;color:#fff;font-weight:700;text-decoration:none;padding:7px 12px;border-radius:9px}'
  +'#sr-chips{display:flex;gap:7px;flex-wrap:wrap;padding:0 12px 10px}.sr-chip{background:#111c33;color:#cbd5e1;border:1px solid #334155;border-radius:999px;padding:7px 12px;font:600 12.5px system-ui;cursor:pointer}.sr-chip:hover{border-color:#16a34a;color:#fff}'
  +'#sr-form{display:flex;gap:8px;padding:11px;border-top:1px solid #334155}#sr-in{flex:1;min-width:0;background:#020617;color:#fff;border:1px solid #475569;border-radius:10px;padding:10px;font-size:16px}#sr-send{background:#16a34a;color:#fff;border:0;border-radius:10px;padding:0 16px;font-weight:700;cursor:pointer}';
  document.head.appendChild(css);
  const btn=document.createElement('button');btn.id='sr-chat-btn';btn.textContent='💬 Ask SanRemes AI';
  const box=document.createElement('div');box.id='sr-chat';
  box.setAttribute('role','dialog');box.setAttribute('aria-label','SanRemes Assistant chat');
  box.innerHTML='<header><div>SanRemes Assistant<small>Our own tiny LLM — runs in your browser, no server. Small specialist, not ChatGPT.</small></div><button id="sr-close" aria-label="Close chat">×</button></header>'
    +'<div id="sr-msgs"><div class="sr-m sr-a">Hi! I am SanRemes Assistant, running fully in your browser. Ask me about our services, pricing, the app, or the free audit — or tap a suggestion.</div></div>'
    +'<div id="sr-chips"></div>'
    +'<form id="sr-form"><input id="sr-in" placeholder="Ask something…" autocomplete="off" aria-label="Ask SanRemes Assistant"><button id="sr-send">Send</button></form>';
  document.body.append(btn,box);
  const msgs=box.querySelector('#sr-msgs'),input=box.querySelector('#sr-in'),chips=box.querySelector('#sr-chips');
  const SUGGESTIONS=['What services do you provide?','Pricing','All 175 services','Free audit','App & free trial','Contact'];
  function renderChips(){
    chips.innerHTML='';
    for(const s of SUGGESTIONS){
      const c=document.createElement('button');c.type='button';c.className='sr-chip';c.textContent=s;
      c.onclick=()=>ask(s);chips.appendChild(c);
    }
  }
  async function ask(q){
    const u=document.createElement('div');u.className='sr-m sr-u';u.textContent=q;msgs.appendChild(u);
    const a=document.createElement('div');a.className='sr-m sr-a';a.textContent='Thinking…';msgs.appendChild(a);
    msgs.scrollTop=msgs.scrollHeight;
    // No token streaming: raw tiny-model output can garble mid-stream, so the
    // visitor only ever sees the final, quality-gated answer.
    const r=await answer(q);
    a.textContent=r.text;
    if(r.link){
      const br=document.createElement('br');a.appendChild(br);
      const link=document.createElement('a');link.href=r.link.href;link.textContent=r.link.label;
      if(/^https?:/.test(r.link.href)&&!r.link.href.startsWith(SITE)){link.target='_blank';link.rel='noopener';}
      a.appendChild(link);
    }
    msgs.scrollTop=msgs.scrollHeight;
  }
  renderChips();
  btn.onclick=()=>{const open=box.style.display!=='flex';box.style.display=open?'flex':'none';if(open)input.focus();};
  box.querySelector('#sr-close').onclick=()=>{box.style.display='none';};
  box.querySelector('#sr-form').onsubmit=e=>{
    e.preventDefault();const q=input.value.trim();if(!q)return;input.value='';ask(q);
  };
}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',widget);else widget();
window.SanRemesLLM={reply,load,answer,route,qualityGate};
})();
