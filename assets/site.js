// SanRemes site interactions — no trackers, no cookies, everything runs locally.
(function(){
"use strict";
// Lite YouTube facade: iframe loads only after a click (privacy + performance).
document.querySelectorAll("[data-yt]").forEach(function(el){
  el.addEventListener("click",function(){
    var f=document.createElement("iframe");
    f.src="https://www.youtube-nocookie.com/embed/"+el.getAttribute("data-yt")+"?autoplay=1&rel=0";
    f.title=el.getAttribute("data-title")||"SanRemes video";
    f.allow="accelerometer;autoplay;encrypted-media;picture-in-picture";
    f.allowFullscreen=true;f.loading="lazy";
    f.style.cssText="width:100%;height:100%;border:0;border-radius:14px";
    el.replaceChildren(f);
  },{once:true});
});
// Interactive demo: scripted illustration, clearly labelled. Not a live bot, no data leaves the page.
var scripts={
 clinic:[["patient","Hi, is Dr. available tomorrow evening?"],["bot","Hello! Yes — tomorrow 6:30 PM or 7:15 PM are open. Which suits you?"],["patient","6:30 please"],["bot","Booked for tomorrow 6:30 PM. You'll get a reminder 2 hours before. Anything else?"],["sys","✓ Saved to CRM · reminder scheduled · front desk notified"]],
 estate:[["buyer","Interested in the 3BHK. Price?"],["bot","Hi! It's listed at the price on the brochure I just sent. To suggest the best options: your budget range and preferred area?"],["buyer","Around 90L, near the metro"],["bot","Two matching homes fit that. Site visit Saturday 11 AM or Sunday 4 PM?"],["sys","✓ Lead qualified + scored in CRM · visit booked · agent notified"]]
};
var chat=document.getElementById("demo-chat");
function playDemo(kind){
  if(!chat)return;chat.innerHTML="";
  scripts[kind].forEach(function(m,i){
    setTimeout(function(){
      var d=document.createElement("div");d.className="bubble "+m[0];d.textContent=m[1];
      chat.appendChild(d);chat.scrollTop=chat.scrollHeight;
    },500*i+300);
  });
}
document.querySelectorAll("[data-demo]").forEach(function(b){
  b.addEventListener("click",function(){playDemo(b.getAttribute("data-demo"));});
});
if(chat&&"IntersectionObserver" in window){
  var seen=false;
  new IntersectionObserver(function(e){if(e[0].isIntersecting&&!seen){seen=true;playDemo("clinic");}}).observe(chat);
}
// Missed-lead calculator: visitor's own numbers, estimate only.
function calc(){
  var enq=+document.getElementById("c-enq").value||0,
      miss=+document.getElementById("c-miss").value||0,
      conv=+document.getElementById("c-conv").value||0,
      val=+document.getElementById("c-val").value||0;
  var lost=enq*30*(miss/100)*(conv/100)*val;
  document.getElementById("c-out").textContent="₹"+Math.round(lost).toLocaleString("en-IN")+" / month";
  document.getElementById("c-note").textContent="Estimate from your numbers: "+enq+" enquiries/day × "+miss+"% missed or slow × "+conv+"% that would book × ₹"+val.toLocaleString("en-IN")+" per booking. Not a promise — the free audit measures your real leak.";
}
["c-enq","c-miss","c-conv","c-val"].forEach(function(id){
  var el=document.getElementById(id);if(el)el.addEventListener("input",calc);
});
if(document.getElementById("c-out"))calc();
// Audit form: composes an email in the visitor's own mail app. Nothing is sent to a server.
var form=document.getElementById("audit-form");
if(form)form.addEventListener("submit",function(e){
  e.preventDefault();
  var g=function(id){return document.getElementById(id).value.trim();};
  var body="Hi SanRemes,\n\nFree audit request\nBusiness: "+g("a-biz")+"\nType: "+g("a-type")+"\nEnquiries per day: "+g("a-enq")+"\nBiggest repetitive job: "+g("a-job")+"\nCountry / city: "+g("a-loc")+"\n\nPlease reply with the next step.";
  location.href="mailto:kumarsanthosh2743@gmail.com?subject="+encodeURIComponent("AUDIT - "+(g("a-biz")||"Free audit"))+"&body="+encodeURIComponent(body);
});
})();
