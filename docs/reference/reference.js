"use strict";
(() => {
  const $ = (s, p = document) => p.querySelector(s);
  const all = (s, p = document) => Array.from(p.querySelectorAll(s));
  const articles = all("article");
  const links = all("nav a");
  const input = $("#query");
  const results = $("#results");
  const menu = $("#menu");
  const nav = $("nav");
  const title = document.title;
  const normalize = value => value.toLocaleLowerCase("ru").replace(/ё/g,"е").replace(/[\s_.-]+/g," ").trim();
  const index = articles.map(page => ({
    page,
    key: normalize(page.id),
    name: normalize(page.dataset.name),
    label: normalize($(".subtitle",page)?.textContent || ""),
    rows: all("tr td:first-child", page).map(td => normalize(td.textContent)),
    words: normalize(all("h2,p,td,.subtitle,.tags",page).map(item=>item.textContent).join(" ")),
  }));
  function clearSearch() {
    input.value = "";
    results.hidden = true;
  }
  function toggle(open) {
    nav.classList.toggle("open", open);
    menu.setAttribute("aria-expanded", String(open));
  }
  function route() {
    const target = document.getElementById(location.hash.slice(1));
    const page = target?.closest("article") || $("#start");
    for (const article of articles) article.hidden = article !== page;
    for (const link of links) {
      if (link.hash.slice(1) === page.id) {
        link.setAttribute("aria-current","page");
        const top = link.offsetTop - nav.scrollTop;
        if (top < 10 || top > nav.clientHeight - 38) nav.scrollTop = link.offsetTop - 100;
      } else link.removeAttribute("aria-current");
    }
    // A user may already be typing after requesting the preceding page.
    if (document.activeElement!==input) clearSearch();
    toggle(false);
    document.title = page.id === "start" ? title : page.dataset.name + " · " + title;
    if (target && target !== page && page.contains(target)) target.scrollIntoView();
    else window.scrollTo(0,0);
  }
  menu.addEventListener("click",()=>toggle(!nav.classList.contains("open")));
  addEventListener("hashchange",route);
  document.addEventListener("click", event => {
    const link = event.target.closest("a");
    if (link?.hash === location.hash) {
      event.preventDefault();
      route();
    }
    if (!event.target.closest(".find")) clearSearch();
    if (!event.target.closest("nav,#menu") || link) toggle(false);
  });
  let active=0;
  function refresh() {
    // Accept names copied from the examples, including ms.select_sequences().
    const q=normalize(input.value.trim().replace(/^(?:mifsift|ms)\./i,"").replace(/\(\s*\)?$/,""));
    results.replaceChildren();
    results.hidden=!q;
    if (!q) return;
    const tokens=q.split(" ");
    const found=[];
    for (const item of index) {
      const field = q.startsWith(item.name+" ") ? q.slice(item.name.length+1) : q;
      const exact = item.rows.indexOf(field);
      const row = exact<0 ? item.rows.findIndex(v=>v.includes(q)) : exact;
      // Link field names to the defining signature before method-level summaries.
      const definition = exact>=0 && (item.page.id==="Config" || field!==q);
      const score = item.name === q || item.key === q ? 10 : item.name.startsWith(q) || item.key.startsWith(q) ? 9
        : definition ? 8.5 : exact>=0 ? 8 : item.name.includes(q) ? 7
        : item.label.includes(q) ? 6 : row >= 0 ? 5 : item.words.includes(q) ? 4
        : tokens.every(t => (item.name+" "+item.words).includes(t)) ? 1 : 0;
      if (score) found.push({...item,score,row});
    }
    found.sort((a,b)=>b.score-a.score);
    active=0;
    for (const hit of found.slice(0,25)) {
      const a=document.createElement("a");
      const label=document.createElement("small");
      a.href="#"+hit.page.id;
      a.textContent=hit.page.dataset.name;
      label.textContent=hit.page.dataset.group+" · "+($(".subtitle",hit.page)?.textContent||$("p",hit.page).textContent.slice(0,95));
      if (hit.row>=0 && [5,8,8.5].includes(hit.score)) {
        const cell=all("tr td:first-child",hit.page)[hit.row];
        const heading=cell.closest(".table").previousElementSibling;
        a.href="#"+cell.parentElement.id;
        label.textContent=heading.textContent+" · "+cell.textContent;
      }
      a.append(label);
      results.append(a);
    }
    if (!found.length) {
      const msg=document.createElement("p");
      msg.textContent="Совпадений нет. Попробуйте имя метода или параметра.";
      results.append(msg);
    } else results.firstElementChild.classList.add("active");
  }
  input.addEventListener("input",refresh);
  input.addEventListener("keydown", event => {
    const hits=all("a",results);
    if (!hits.length || results.hidden) return;
    if (event.key==="Enter") {
      event.preventDefault();
      input.blur();
      hits[active].click();
    } else if (["ArrowDown","ArrowUp"].includes(event.key)) {
      event.preventDefault();
      hits[active].classList.remove("active");
      active=(active+(event.key==="ArrowDown"?1:-1)+hits.length)%hits.length;
      hits[active].classList.add("active");
      hits[active].scrollIntoView({block:"nearest"});
    }
  });
  document.addEventListener("keydown",event=>{
    if(event.key==="/" && event.target!==input && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      toggle(false);
      input.focus();
    }
    if(event.key==="Escape") {
      clearSearch();
      input.blur();
      toggle(false);
    }
  });
  for (const pre of all("pre")) {
    const button=document.createElement("button");
    button.textContent="Копировать";
    button.addEventListener("click", async()=>{
      const src=$("code",pre);
      try {
        await navigator.clipboard.writeText(src.textContent);
        button.textContent="Скопировано";
      } catch {
        const range=document.createRange();
        range.selectNodeContents(src);
        getSelection().removeAllRanges();
        getSelection().addRange(range);
        button.textContent="Выделено";
      }
      setTimeout(()=>button.textContent="Копировать",1600);
    });
    pre.append(button);
  }
  document.documentElement.classList.add("js");
  const narrow=window.matchMedia("(max-width: 600px)");
  function resize(){
    input.placeholder=narrow.matches?"Поиск в справочнике":"Поиск по методам, аргументам и полям";
  }
  narrow.addEventListener("change",resize);
  resize();
  route();
})();
