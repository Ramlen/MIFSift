"use strict";
const qs = (selector, root = document) => root.querySelector(selector);
const all = (selector, root = document) => [...root.querySelectorAll(selector)];
const nav = qs('#nav');
const toggle = qs('#toggle');
const finder = qs('#finder');
const input = qs('#query');
const results = qs('#results');
const toast = qs('#toast');
const path = location.pathname;
// Resolve the site root even when this page is several directories deep.
const rootURL = new URL('../',document.currentScript.src);
const hashText = hash => {try {return decodeURIComponent(hash.slice(1))}catch{return ''}};
const keyLabel = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘ K' : 'Ctrl K';
qs('#search kbd').textContent = keyLabel;

qs('#theme').onclick = () => {
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  try {localStorage.setItem('theme',root.dataset.theme)} catch {}
};
function menu(open) {
  toggle.setAttribute('aria-expanded', open);
  nav.classList.toggle('open',open);
  qs('#shade').hidden=!open;
  document.body.style.overflow=open?'hidden':'';
  if (open) revealNav();
}
toggle.onclick=()=>menu(!nav.classList.contains('open'));
qs('#shade').onclick=()=>menu(false);
nav.addEventListener('click',e=>{ if(e.target.closest('a'))menu(false) });
matchMedia('(max-width:810px)').addEventListener('change',()=>menu(false));
function revealNav(){
  const link=qs('a[aria-current]',nav);
  if(link&&link.offsetTop>nav.clientHeight-70)nav.scrollTop=link.offsetTop-nav.clientHeight*.35;
}
revealNav();

const sections = all('#toc a').map(a=>[a,document.getElementById(hashText(a.hash))]);
const sideLinks = all('section a',nav).filter(a=>a.pathname===path);
let current=null, waiting=false;
function scrollSpy() {
  waiting=false;
  const edge=qs('header').offsetHeight+42;
  let active;
  for (const [link,block] of sections) if(block?.getBoundingClientRect().top<=edge)active=link;
  if (innerHeight+scrollY>=document.documentElement.scrollHeight-3)active=sections.at(-1)?.[0];
  if(current===active)return;
  current=active;
  for (const [link] of sections){
    if(link===active)link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  }
  const exact=sideLinks.find(a=>a.hash&&a.hash===active?.hash);
  for(const a of sideLinks){
    if(exact?a===exact:!a.hash)a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');
  }
}
function refresh(){if (!waiting){waiting=true;requestAnimationFrame(scrollSpy)}}
for(const ev of ['load','resize','scroll','hashchange'])addEventListener(ev,refresh,{passive:true});
refresh();

let timer;
function notify(msg){
  toast.textContent=msg;
  toast.hidden=false;
  clearTimeout(timer);
  timer=setTimeout(()=>toast.hidden=true,2100);
}
async function copy(text, label){
  try{
    await navigator.clipboard.writeText(text);
    notify(label);
  }catch{
    const el=document.createElement('textarea');
    el.style.cssText='position:fixed;left:-200vw;top:0';
    el.value=text;document.body.append(el);el.select();
    let ok=false;
    try{ok=document.execCommand('copy')}catch{}
    el.remove();
    if(ok)notify(label);
    else prompt('Скопируйте текст',text);
  }
}
for(const block of all('.source')){
  const btn=qs('#copy').content.firstElementChild.cloneNode(true);
  btn.onclick=()=>copy(qs('code',block).textContent,'Код скопирован');
  block.append(btn);
}
for(const btn of all('.share'))btn.onclick=()=>copy(location.href,'Ссылка скопирована');
for(const a of all('.anchor')){
  a.title='Скопировать ссылку на раздел';
  a.addEventListener('click',e=>{
    if(!e.metaKey&&!e.ctrlKey&&!e.shiftKey)copy(a.href,'Ссылка на раздел скопирована');
  });
}
const tabs=all('.tab');
tabs.forEach((tab,i)=>{
  tab.onclick=()=>{
    tabs.forEach(t=>{
      t.setAttribute('aria-selected',t===tab);
      t.tabIndex=t===tab?0:-1;
      document.getElementById(t.getAttribute('aria-controls')).hidden=t!==tab;
    });
  };
  tab.onkeydown=e=>{
    const j={ArrowRight:i+1,ArrowLeft:i-1,Home:0,End:tabs.length-1}[e.key];
    if (j===undefined)return;
    e.preventDefault();
    const next=tabs[(j+tabs.length)%tabs.length];
    next.click();next.focus();
  };
});

const norm = text => text.toLowerCase().replace(/ё/g,'е').replace(/[\s_.,-]+/g,' ').trim();
let index, loading, active=0, items=[];
async function getIndex(){
  if(!loading)loading=fetch(new URL('search.json',rootURL)).then(r=>{if(!r.ok)throw Error(r.status);return r.json()}).then(rows=>rows.map(([url,name,section,summary,toc,fields,content])=>({
    url,name,section,summary, key:norm(name),slug:norm(url.split('/').at(-2)),
    title:norm(summary), headings:toc.map(([id,n])=>[id,n,norm(n)]),
    fields:fields.map(([n,id])=>[n,id,norm(n)]), words:norm(content)
  }))).catch(()=>{loading=undefined;return null});
  return loading;
}
function find(q){
  if(!q)return ['/api/auto_select/','/methods/','/api/select/','/guides/streaming/','/guides/s3/','/examples/'].map(url=>index.find(v=>v.url===url)).filter(Boolean);
  const hits=[], tokens=q.split(' ');
  for (const row of index){
    let target=row.url, name=row.name, score=0, summary=row.summary;
    const field=q.startsWith(row.key+' ')?q.slice(row.key.length+1):q;
    const match=row.fields.find(f=>f[2]===field);
    const heading=row.headings.find(h=>h[2].includes(q));
    if(row.key===q)score=110;
    else if (match){
      name=row.name+' · '+match[0];target+='#'+encodeURIComponent(match[1]);
      score=field!==q?108:row.name==='Config'?100:92;
    }
    else if(row.slug===q)score=98;
    else if(row.key.startsWith(q))score=90;
    else if(row.key.includes(q))score=80;
    else if(heading){
      name=row.name+' · '+heading[1];target+='#'+encodeURIComponent(heading[0]);
      score=heading[2]===q?84:72;
    }
    else if(row.title.includes(q))score=65;
    else if(row.words.includes(q))score=50;
    else if(tokens.every(t=>row.key.includes(t)||row.words.includes(t)||row.title.includes(t)))score=20;
    if(score)hits.push({score,url:target,name,section:row.section,summary});
  }
  return hits.sort((a,b)=>b.score-a.score).slice(0,25);
}
function choose(i){
  if(!items.length)return;
  active=(i+items.length)%items.length;
  items.forEach((a,j)=>a.setAttribute('aria-selected',j===active));
  input.setAttribute('aria-activedescendant',items[active].id);
  items[active].scrollIntoView({block:'nearest'});
}
function message(text){
  const node=document.createElement('p');node.textContent=text;results.append(node);
}
function render(){
  if(!index)return;
  const q=norm(input.value.trim().replace(/^(mifsift|ms)\./i,'').replace(/\(.*$/,''));
  results.replaceChildren();
  input.removeAttribute('aria-activedescendant');
  if(!q)message('Популярные разделы');
  items=find(q).map((hit,i)=>{
    const a=document.createElement('a'),strong=document.createElement('strong'),details=document.createElement('span');
    a.id='option-'+i;a.href=new URL(hit.url.slice(1),rootURL);a.setAttribute('role','option');
    strong.textContent=hit.name;
    details.textContent=hit.section+' · '+hit.summary;
    a.append(strong,details);a.onclick=()=>finder.close();
    results.append(a);
    return a;
  });
  if(!items.length)message('Совпадений нет. Попробуйте имя функции, например select, или параметр Config.mi_normalization.');
  results.scrollTop=0;choose(0);
}
async function search(){
  if(finder.open)return;
  menu(false);input.value='';finder.showModal();input.focus();
  if(!index){
    results.replaceChildren();message('Загружаем указатель…');
    index=await getIndex();
    if(!index){results.replaceChildren();message('Поиск недоступен. Проверьте соединение и откройте поиск снова.');return}
  }
  render();
}
qs('#search').onclick=search;
input.oninput=render;
input.onkeydown=e=>{
  if(e.key==='ArrowDown'||e.key==='ArrowUp'){
    e.preventDefault();choose(active+(e.key==='ArrowDown'?1:-1));
  } else if(e.key==='Enter'){e.preventDefault();items[active]?.click()}
};
finder.addEventListener('click',e=>{
  if(e.target===finder && !e.target.matches(':hover'))finder.close();
  else if(e.target===finder){const r=finder.getBoundingClientRect();if(e.clientY<r.top||e.clientY>r.bottom||e.clientX<r.left||e.clientX>r.right)finder.close()}
});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&nav.classList.contains('open')){menu(false);toggle.focus()}
  if((e.key==='/'&&!finder.open)||((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k')){
    e.preventDefault();search();
  }
});
