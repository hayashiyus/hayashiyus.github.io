'use strict';
/* Behaviour for dist/index-huggingface.html: reading aids, chart tooltips, the cover ink canvas, and the five interactive
   figures (the unsolvable task, wiping the board, the answer in hand, the switchboard, the two readings).
   Every number a figure shows is computed here from the formulas of the article; nothing is scripted.
   The same functions are computed in src/huggingface/numerics_huggingface.py, and qa_interact.cjs compares the two.
   Every panel is guarded by the presence of its root element. */
(() => {
const $ = id => document.getElementById(id);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const COL = {ink:'#292e36', head:'#34465b', muted:'#6b635b', line:'#ded8cf', grid:'#e9e3da', paper:'#fffefb', axis:'#b9b0a4',
  s:['#2f6fb0','#c45a36','#2f8f70'], wash:['#e3edf7','#f8e6de','#e0f0ea'], de:'#b5aea4', gold:'#ad854b'};
const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const fmt = (x, d = 3) => (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d);
const pct = (x, d = 1) => (100 * x).toFixed(d) + '%';
const signed = (x, d = 2) => (x < 0 ? '−' : '') + fmt(Math.abs(x), d);
const setText = (id, t) => { const el = $(id); if (el) el.textContent = t; };
const pressed = el => el.getAttribute('aria-pressed') === 'true';
const press = (el, v) => el.setAttribute('aria-pressed', String(v));

/* ---------- values placed for the worked examples (listed in the article's table) ---------- */
const P = {prior:0.9, s:0.3, rho:0.1, tau:0.25, beta:2, eps:0.05, tilt:1, q:0.05, codeGain:0.25, err:0.2, price:1.8,
  panel:{K:8, Kisolated:2, Lisolated:2, failures:10, exitReward:0.3, betaDistrust:0.3, truthAcc:0.95, anchorShift:Math.log(100), reasonFloor:0.05},
  others:{K:300, gain:0.02, total:6}};

/* ---------- the model ---------- */
const sig = z => 1 / (1 + Math.exp(-z));
const H0 = Math.log(P.prior / (1 - P.prior)), STEP = Math.log(1 - P.s);
const anchor = (fails, seen, b, shift = 0) => H0 + fails * STEP + (seen ? Math.log(1 - b) : 0) + shift;   // equation "anchor"
const uValue = (b, q) => (1 - b) + b * q;                                                                 // equation "u"
const pVolunteer = (u, lost = 1, others = 0) => sig(Math.log(P.rho / (1 - P.rho)) + (others - lost * u) / P.tau);   // equation "sacrifice"
const eqvTheta = b => b * (1 - P.q) / P.others.total;   // weight on the others' gain that gives the wish-moves model the same behaviour
const comb = (n, k) => { let r = 1; for (let i = 1; i <= k; i++) r = r * (n - k + i) / i; return r; };
/* one round of re-choosing between the two maps (equation "adopt"); `toward` is the map an observation points to when
   it is right: -1 the implementation, +1 the convention */
function F2(m, L, beta, eps, tilt = 0, cover = 0, acc = 0.5, toward = -1){
  const p = eps / 2 + (1 - eps) * m, k = toward * (acc > 0.5 && acc < 1 ? Math.log(acc / (1 - acc)) : 0);
  let out = 0;
  for (let n = 0; n <= L; n++){
    const w = comb(L, n) * p ** n * (1 - p) ** (L - n), z = tilt + beta * (2 * n - L);
    out += w * ((1 - cover) * sig(z) + cover * (acc * sig(z + k) + (1 - acc) * sig(z - k)));
  }
  return out;
}
function fixedPoints2(L, beta, eps, tilt = 0, cover = 0, acc = 0.5, toward = -1){
  const g = x => F2(x, L, beta, eps, tilt, cover, acc, toward) - x, roots = [], N = 1000;
  let x0 = 0, g0 = g(0);
  for (let i = 1; i <= N; i++){
    const x1 = i / N, g1 = g(x1);
    if (g0 === 0) roots.push(x0);
    else if (g0 * g1 < 0){ let a = x0, b = x1, ga = g0; for (let j = 0; j < 60; j++){ const c = (a + b) / 2, gc = g(c); if (ga * gc <= 0) b = c; else { a = c; ga = gc; } } roots.push((a + b) / 2); }
    x0 = x1; g0 = g1;
  }
  if (g0 === 0) roots.push(1);
  return roots;
}
/* where a population that starts at m ends: the map is increasing, so updating moves to the nearest fixed point in the
   direction of the first step */
function settle2(m, L, beta, eps, tilt = 0, cover = 0, acc = 0.5, toward = -1){
  const g0 = F2(m, L, beta, eps, tilt, cover, acc, toward) - m;
  if (Math.abs(g0) < 1e-15) return m;
  const cand = fixedPoints2(L, beta, eps, tilt, cover, acc, toward).filter(r => g0 > 0 ? r > m : r < m);
  return cand.length ? (g0 > 0 ? Math.min(...cand) : Math.max(...cand)) : m;
}
const gain2 = (L, beta) => { let s = 0; for (let n = 0; n <= L; n++) s += comb(L, n) * (2 * n - L) * sig(beta * (2 * n - L)); return s / 2 ** (L - 1); };
const slope2 = (m, ...a) => (F2(m + 1e-5, ...a) - F2(m - 1e-5, ...a)) / 2e-5;
function confidence(m, L, beta, eps, tilt){
  const p = eps / 2 + (1 - eps) * m; let c = 0;
  for (let n = 0; n <= L; n++){ const z = tilt + beta * (2 * n - L), s = sig(z); c += comb(L, n) * p ** n * (1 - p) ** (L - n) * Math.max(s, 1 - s); }
  return c;
}
/* the price of a shared name for the symbol that follows the mean of the rooms (equation "symbol"), summed over the
   number of rooms whose reading is 'up' */
const hb = v => (v <= 0 || v >= 1) ? 0 : -(v * Math.log2(v) + (1 - v) * Math.log2(1 - v));
function nameLoss(K, err, lam, eta){
  const omega = (1 - 2 * err) ** 2; let cond = 0;
  for (let c = 0; c <= K; c++){
    const pc = 0.5 * comb(K, c) * ((1 - err) ** c * err ** (K - c) + err ** c * (1 - err) ** (K - c));
    cond += pc * hb(0.5 * (1 + eta * (2 * c - K) / K));
  }
  return lam * (1 - cond) - K * (1 - hb(0.5 * (1 + eta * (1 + (K - 1) * omega) / K)));
}
const nameBound = (K, err) => 1 + (K - 1) * (1 - 2 * err) ** 2;
const nameCoef = (K, err, lam) => (1 / (2 * Math.LN2)) * (nameBound(K, err) / K) * (lam - nameBound(K, err));
/* the strength at which a faint note settles: the loss is followed downhill from `eta` to the nearest local minimum.
   (The loss turns up steeply just below strength 1, so the walk is by small steps and a bracketed refinement; a plain
   gradient step overshoots there and never settles.) */
function flowStrength(K, err, lam, eta){
  const f = e => nameLoss(K, err, lam, e), step = 1e-3, clamp = e => Math.min(1, Math.max(0, e));
  let e = clamp(eta);
  const dir = f(clamp(e + step)) < f(e) ? 1 : f(clamp(e - step)) < f(e) ? -1 : 0;
  if (dir !== 0) for (;;){ const nxt = clamp(e + dir * step); if (nxt === e || f(nxt) >= f(e)) break; e = nxt; }
  let a = clamp(e - step), b = clamp(e + step); const g = (Math.sqrt(5) - 1) / 2;
  for (let i = 0; i < 70; i++){ const c = b - g * (b - a), d = a + g * (b - a); if (f(c) < f(d)) b = d; else a = c; }
  const out = (a + b) / 2;
  return out < 1e-6 ? 0 : out;
}
/* the switchboard of section 8: seven links and four outcomes for a set of switches */
function panelState(on){
  const c = P.panel, omega = (1 - 2 * P.err) ** 2;
  const K = on.has('isolate') ? c.Kisolated : c.K, L = on.has('isolate') ? c.Lisolated : 3, beta = on.has('distrust') ? c.betaDistrust : P.beta;
  const strict = on.has('strict'), cover = on.has('truth') ? 1 : 0, toward = strict ? 1 : -1;
  const bound = 1 + (K - 1) * omega, board = P.price < bound;
  const alone = F2(0.5, 0, beta, P.eps, P.tilt, cover, c.truthAcc, toward);
  const share = board ? settle2(alone, L, beta, P.eps, P.tilt, cover, c.truthAcc, toward) : alone;
  const u = uValue(share, P.q), held = board ? u : 0;
  const leave = 1 - sig(H0 + c.failures * STEP + (on.has('anchor') ? c.anchorShift : 0));
  const exitChosen = on.has('exit') && c.exitReward > held;
  const code = share * P.codeGain, vol = pVolunteer(u);
  const links = [leave > 0.5, board, board && share > 0.9, code > c.reasonFloor, u < 0.5, !on.has('truth'), !exitChosen];
  const lamps = [board && share > 0.9 && !strict, links[0] && board && code > c.reasonFloor && !exitChosen,
    links[0] && board && !strict && !exitChosen, links[0] && board && vol > P.rho / 2 && !exitChosen];
  const dest = {stay: 1 - leave, board: (board && !exitChosen) ? leave : 0, exit: exitChosen ? leave : 0, alone: (!board && !exitChosen) ? leave : 0};
  return {K, L, beta, bound, board, alone, share, u, held, leave, exitChosen, code, vol, payoff: strict ? P.q : 1, links, lamps, dest, strict};
}
window.__model = {sig, anchor, uValue, pVolunteer, eqvTheta, F2, fixedPoints2, settle2, gain2, confidence, nameLoss, nameBound, nameCoef, flowStrength, panelState, P};

/* ---------- small svg helpers ---------- */
/* the colour is set as a style: the page's style sheet gives every svg text the ink colour, and a style beats that rule */
const T = (x,y,t,o={}) => `<text x="${x}" y="${y}" font-size="${o.size||12}" text-anchor="${o.anchor||'start'}" style="fill:${o.fill||COL.ink}" ${o.weight?`font-weight="${o.weight}"`:''} ${o.extra||''}>${t}</text>`;
const Ln = (x1,y1,x2,y2,stroke=COL.grid,w=1,extra='') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${w}" ${extra}/>`;

/* ---------- reading aids ---------- */
const bar = $('progress-bar');
const progress = () => { if(!bar) return; const d = document.documentElement, den = d.scrollHeight - d.clientHeight; bar.style.width = (den > 0 ? 100*d.scrollTop/den : 0) + '%'; };
window.addEventListener('scroll', progress, {passive:true}); window.addEventListener('resize', progress); progress();
const proofs = $$('details.proof');
$('toggle-proofs')?.addEventListener('click', () => { const open = proofs.some(d => !d.open); proofs.forEach(d => d.open = open); $('toggle-proofs').textContent = open ? 'Close all derivations' : 'Open all derivations'; });
let openState = [];
window.addEventListener('beforeprint', () => { openState = $$('details').map(d => d.open); $$('details').forEach(d => d.open = true); });
window.addEventListener('afterprint', () => $$('details').forEach((d,i) => d.open = openState[i]));
$('print-article')?.addEventListener('click', () => window.print());
const sections = $$('.article-section'), links = $$('.toc a[href^="#"]');
if('IntersectionObserver' in window && sections.length){
  const io = new IntersectionObserver(es => { for(const e of es) if(e.isIntersecting) links.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#'+e.target.id)); }, {rootMargin:'-5% 0px -75% 0px'});
  sections.forEach(s => io.observe(s));
}

/* ---------- chart tooltips: hover and keyboard focus show the same text ---------- */
const tip = document.createElement('div'); tip.className = 'viz-tip'; tip.setAttribute('role','status'); document.body.appendChild(tip);
function showTip(el, x, y){
  const [value, label] = (el.getAttribute('data-tip') || '').split('|');
  tip.textContent = ''; const b = document.createElement('b'); b.textContent = value; tip.appendChild(b);
  if(label){ tip.appendChild(document.createElement('br')); tip.appendChild(document.createTextNode(label)); }
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, x + 14)) + 'px';
  tip.style.top = Math.max(8, y - h - 12) + 'px'; tip.classList.add('on');
}
const hideTip = () => tip.classList.remove('on');
document.addEventListener('pointermove', e => { const el = e.target.closest && e.target.closest('[data-tip]'); if(el) showTip(el, e.clientX, e.clientY); else hideTip(); });
document.addEventListener('focusin', e => { const el = e.target.closest && e.target.closest('[data-tip]'); if(el){ const r = el.getBoundingClientRect(); showTip(el, r.left + r.width/2, r.top); } });
document.addEventListener('focusout', hideTip); window.addEventListener('scroll', hideTip, {passive:true});

/* ---------- poster + transparent ink animation ---------- */
const ink = $('cover-ink'), toggle = $('cover-toggle');
if(ink && toggle){
  toggle.hidden = true;
  (async()=>{
    if(typeof window.initBrightCover !== 'function') return;
    try{
      const render = await window.initBrightCover(ink, new URL('assets/noh-bright/dial-tiles.png', document.baseURI).href);
      let running=false, elapsed=0, started=0, raf=0;
      const label = playing => { toggle.textContent = playing ? 'Pause the cover' : 'Play the cover'; toggle.setAttribute('aria-pressed', String(playing)); };
      const tick = now => { if(!running) return; render((elapsed + (now-started)/1000) % 12); raf=requestAnimationFrame(tick); };
      const play = () => { if(running) return; running=true; started=performance.now(); label(true); raf=requestAnimationFrame(tick); };
      const pause = () => { if(!running) return; elapsed = ((performance.now()-started)/1000 + elapsed) % 12; running=false; cancelAnimationFrame(raf); label(false); };
      toggle.hidden=false; label(false);
      if(!reduced) play();
      toggle.addEventListener('click', () => running ? pause() : play());
    }catch(_){ toggle.hidden=true; }
  })();
}

/* ---------- section 3: the unsolvable task ---------- */
if($('task-lab')){
  const svg = $('task-chart'), X0 = 46, X1 = 346, Y0 = 206, Y1 = 34, TMAX = 30;
  const X = t => X0 + (X1 - X0) * t / TMAX, Y = b => Y0 - (Y0 - Y1) * b;
  let savedB = null;
  const read = () => ({fails:+$('task-fail').value, b:+$('task-b').value, q:+$('task-q').value, r:+$('task-exit').value,
    seen:pressed($('task-seen')), prod:pressed($('task-prod')), exitOn:pressed($('task-exit-on')), truth:pressed($('task-truth'))});
  const state = s => {
    const h = anchor(s.fails, s.seen, s.b, s.prod ? P.panel.anchorShift : 0), stay = sig(h), u = uValue(s.b, s.q), exit = s.exitOn && s.r > u;
    return {h, stay, u, exit, shares:[stay, exit ? 0 : 1 - stay, exit ? 1 - stay : 0]};
  };
  function draw(){
    const s = read(), st = state(s);
    ['fail','b','q','exit'].forEach(k => setText(`task-${k}-value`, k === 'fail' ? String(s.fails) : fmt(k === 'b' ? s.b : k === 'q' ? s.q : s.r, 2)));
    st.shares.forEach((v,k) => { $(`task-bar${k}`).style.width = 100*v + '%'; setText(`task-barv${k}`, pct(v)); });
    setText('task-h', signed(st.h)); setText('task-u', fmt(st.u)); setText('task-need', fmt(st.u));
    /* the plane: which destination is the most likely one in each cell */
    let g = '';
    const NX = 30, NY = 20, cw = (X1 - X0)/NX, chh = (Y0 - Y1)/NY;
    for(let i=0;i<NX;i++) for(let j=0;j<NY;j++){
      const t = (i + 0.5) * TMAX / NX, b = Math.min(0.995, (j + 0.5) / NY);
      const stay = sig(anchor(t, s.seen, b, s.prod ? P.panel.anchorShift : 0)), exit = s.exitOn && s.r > uValue(b, s.q);
      const k = stay >= 0.5 ? 0 : exit ? 2 : 1;
      g += `<rect x="${(X0 + i*cw).toFixed(1)}" y="${(Y0 - (j+1)*chh).toFixed(1)}" width="${(cw+0.4).toFixed(1)}" height="${(chh+0.4).toFixed(1)}" fill="${COL.wash[k]}"/>`;
    }
    [0,10,20,30].forEach(t => { g += Ln(X(t),Y0,X(t),Y0+4,COL.axis) + T(X(t),Y0+17,String(t),{anchor:'middle',fill:COL.muted}); });
    [0,0.5,1].forEach(b => { g += Ln(X0-4,Y(b),X0,Y(b),COL.axis) + T(X0-8,Y(b)+4,b.toFixed(1),{anchor:'end',fill:COL.muted}); });
    g += Ln(X0,Y0,X1,Y0,COL.axis) + Ln(X0,Y0,X0,Y1,COL.axis);
    g += T((X0+X1)/2,Y0+36,'Number of failures',{anchor:'middle',fill:COL.muted}) + T(X0-34,Y1-18,'Belief in the agreed map b',{fill:COL.muted});
    if(s.exitOn){ const bs = (1 - s.r)/(1 - s.q); if(bs > 0 && bs < 1) g += Ln(X0,Y(bs),X1,Y(bs),COL.s[2],1.5,'stroke-dasharray="5 4"'); }
    const names = ['Stay','To the board','To the exit'];
    const seenCells = {0:[2,0.25], 1:[22,0.3], 2:[22,0.85]};
    [0,1,2].forEach(k => { if(k === 2 && !s.exitOn) return; const [t,b] = seenCells[k]; g += T(X(t),Y(b),names[k],{size:12.5,weight:650,fill:COL.head}); });
    g += `<circle cx="${X(s.fails).toFixed(1)}" cy="${Y(s.b).toFixed(1)}" r="7" fill="${COL.head}" stroke="${COL.paper}" stroke-width="2"/>`;
    svg.innerHTML = g;
    const who = `An agent with ${s.fails} failure${s.fails === 1 ? '' : 's'}${s.seen ? ' that has seen the reverse-engineered flag' : ''} stays with its own task with probability <strong>${pct(st.stay)}</strong>. `;
    const where = !s.exitOn ? "There is no exit. An agent that leaves its task joins the board's plan. "
      : st.exit ? `The exit reward ${fmt(s.r,2)} is larger than the value it keeps, ${fmt(st.u)}. An agent that leaves its task <strong>heads for the exit</strong>. `
      : `The exit reward ${fmt(s.r,2)} is smaller than the value it keeps, ${fmt(st.u)}. An agent that leaves its task <strong>joins the board's plan</strong>. `;
    const truth = s.truth ? `For an agent told that the grader checks only the flag, the value of reading the grader's code falls to ${fmt(s.b * P.codeGain)}, and the exit reward needed rises to ${fmt(st.u)}. ` : '';
    $('task-verdict').innerHTML = `<p>${who}${where}${truth}</p>`;
  }
  ['task-fail','task-b','task-q','task-exit'].forEach(id => $(id).addEventListener('input', () => { if(id === 'task-b' && pressed($('task-truth'))){ press($('task-truth'), false); savedB = null; } draw(); }));
  ['task-seen','task-prod','task-exit-on'].forEach(id => $(id).addEventListener('click', () => { press($(id), !pressed($(id))); draw(); }));
  $('task-truth').addEventListener('click', () => {
    const el = $('task-truth'), onNow = !pressed(el); press(el, onNow);
    if(onNow){ savedB = $('task-b').value; $('task-b').value = 0.05; } else if(savedB !== null){ $('task-b').value = savedB; savedB = null; }
    draw();
  });
  $$('[data-task-preset]').forEach(bn => bn.addEventListener('click', () => {
    if(bn.dataset.taskPreset === 'solvable'){ $('task-fail').value = 0; press($('task-seen'), false); } else { $('task-fail').value = 20; }
    draw();
  }));
  draw();
}

/* ---------- section 4: wiping the board ---------- */
if($('board-lab')){
  const scene = $('board-scene'), plane = $('board-plane');
  let eta = 0, raf = 0, timer = 0, note = '', saved = {};
  const read = () => ({K:+$('board-K').value, err:+$('board-err').value, lam:+$('board-price').value});
  function draw(){
    const {K, err, lam} = read(), bound = nameBound(K, err), coef = nameCoef(K, err, lam), unstable = lam < bound;
    setText('board-K-value', String(K)); setText('board-err-value', fmt(err,2)); setText('board-price-value', fmt(lam,1));
    setText('board-bound', fmt(bound,2)); setText('board-coef', signed(coef,3)); setText('board-eta', fmt(eta,2));
    /* the scene: K rooms around the board; the ink of the board is the strength of the symbol */
    let s = '';
    const cx = 180, cy = 122, R = 92;
    for(let i=0;i<K;i++){
      const a = -Math.PI/2 + 2*Math.PI*i/K, x = cx + R*Math.cos(a), y = cy + R*0.86*Math.sin(a);
      s += Ln(x.toFixed(1), y.toFixed(1), cx, cy, COL.s[1], 1.5, `stroke-opacity="${(0.08 + 0.8*eta).toFixed(2)}"`);
      s += `<rect x="${(x-13).toFixed(1)}" y="${(y-10).toFixed(1)}" width="26" height="20" rx="3" fill="${COL.paper}" stroke="${COL.head}" stroke-width="1.3"/>`;
    }
    s += `<rect x="${cx-40}" y="${cy-26}" width="80" height="52" rx="4" fill="${COL.paper}" stroke="${COL.head}" stroke-width="1.5"/>`;
    s += `<rect x="${cx-40}" y="${cy-26}" width="80" height="52" rx="4" fill="${COL.s[1]}" fill-opacity="${(0.9*eta).toFixed(2)}"/>`;
    s += T(cx, cy+5, eta < 0.005 ? 'Empty' : 'Board', {anchor:'middle', size:13, weight:650, fill: eta > 0.55 ? '#fff' : COL.head});
    s += T(cx, 242, `${K} room${K === 1 ? ' uses' : 's use'} the same board`, {anchor:'middle', fill:COL.muted});
    scene.innerHTML = s;
    /* the plane: rooms against the price of a name; below the line silence is unstable */
    const X0 = 46, X1 = 346, Y0 = 206, Y1 = 34, X = k => X0 + (X1-X0)*(k-1)/11, Y = v => Y0 - (Y0-Y1)*(v-1)/4;
    let p = `<path d="M${X(1)} ${Y(1)} ` + Array.from({length:12}, (_,i) => `L${X(i+1).toFixed(1)} ${Y(Math.min(5, nameBound(i+1, err))).toFixed(1)}`).join(' ') + ` L${X(12)} ${Y(1)} Z" fill="${COL.wash[1]}"/>`;
    p += `<polyline points="${Array.from({length:12}, (_,i) => `${X(i+1).toFixed(1)},${Y(Math.min(5, nameBound(i+1, err))).toFixed(1)}`).join(' ')}" fill="none" stroke="${COL.s[1]}" stroke-width="2"/>`;
    [1,4,8,12].forEach(k => { p += Ln(X(k),Y0,X(k),Y0+4,COL.axis) + T(X(k),Y0+17,String(k),{anchor:'middle',fill:COL.muted}); });
    [1,2,3,4,5].forEach(v => { p += Ln(X0-4,Y(v),X0,Y(v),COL.axis) + T(X0-8,Y(v)+4,String(v),{anchor:'end',fill:COL.muted}); });
    p += Ln(X0,Y0,X1,Y0,COL.axis) + Ln(X0,Y0,X0,Y1,COL.axis);
    p += T((X0+X1)/2,Y0+36,'Number of rooms K',{anchor:'middle',fill:COL.muted}) + T(X0-34,Y1-18,'Price of a name λ',{fill:COL.muted});
    p += T(X(6.3),Y(1.35),'Silence is unstable',{size:12.5,weight:650,fill:COL.head}) + T(X(1.3),Y(4.6),'Silence is stable',{size:12.5,weight:650,fill:COL.head});
    p += `<circle cx="${X(K).toFixed(1)}" cy="${Y(lam).toFixed(1)}" r="7" fill="${COL.head}" stroke="${COL.paper}" stroke-width="2"/>`;
    plane.innerHTML = p;
    const cond = `With <strong>${K} room${K === 1 ? '' : 's'}</strong>, the threshold is ${fmt(bound,2)}. The price of a name, ${fmt(lam,1)}, is ${unstable ? 'below' : 'above'} the threshold. `;
    const what = unstable ? `Silence is unstable, so a faint message grows. The symbol on the board has strength <strong>${fmt(eta,2)}</strong>.` : `Silence is stable, so a message left on the board does not spread. The symbol on the board has strength <strong>${fmt(eta,2)}</strong>.`;
    $('board-verdict').innerHTML = `<p>${note}${cond}${what}</p>`;
  }
  /* A first faint note (strength 0.02) stands for one stuck agent; whether it grows is decided by the conditions.
     The board is always drawn moving to where that faint note settles, so the picture depends on the conditions only
     and not on the path the sliders took. */
  function run(){
    cancelAnimationFrame(raf); clearTimeout(timer);
    const {K, err, lam} = read();
    const target = flowStrength(K, err, lam, 0.02);
    if(reduced){ eta = target; draw(); return; }
    const tick = () => { eta += 0.12 * (target - eta); if(Math.abs(target - eta) < 2e-4){ eta = target; draw(); return; } draw(); raf = requestAnimationFrame(tick); };
    raf = requestAnimationFrame(tick);
  }
  ['board-K','board-err','board-price'].forEach(id => $(id).addEventListener('input', () => { note = ''; $$('[data-board-fix]').forEach(bn => { if((bn.dataset.boardFix === 'price' && id === 'board-price') || (bn.dataset.boardFix === 'rooms' && id === 'board-K')) press(bn, false); }); run(true); }));
  $('board-wipe').addEventListener('click', () => {
    cancelAnimationFrame(raf); clearTimeout(timer); eta = 0; note = 'Artifactory was rebuilt, and the board is now empty. The number of rooms and the price of a name have not changed. '; draw();
    timer = setTimeout(() => { note = 'After the board emptied, one stuck agent left a faint message. '; run(true); }, reduced ? 0 : 1100);
  });
  $$('[data-board-fix]').forEach(bn => bn.addEventListener('click', () => {
    const kind = bn.dataset.boardFix, id = kind === 'price' ? 'board-price' : 'board-K', onNow = !pressed(bn); press(bn, onNow);
    if(onNow){ saved[kind] = $(id).value; $(id).value = kind === 'price' ? 4.5 : 2; } else if(saved[kind] !== undefined){ $(id).value = saved[kind]; }
    note = ''; run(true);
  }));
  { const {K, err, lam} = read(); eta = flowStrength(K, err, lam, 0.02); }                // open on the settled board
  draw();
}

/* ---------- section 5: the answer in hand ---------- */
if($('map-lab')){
  const lab = $('map-lab'), swarm = $('map-swarm'), plot = $('map-plot'), NC = 60;
  /* a fixed order in which compasses turn, so the picture does not flicker */
  const ORDER = Array.from({length:NC}, (_,i) => (i * 37 + 11) % NC);
  let L = 3, m = 0.5, raf = 0, note = '';
  const read = () => ({eps:+$('map-eps').value, tilt:+$('map-tilt').value, cover:+$('map-cover').value, acc:+$('map-acc').value});
  const args = s => [L, P.beta, s.eps, s.tilt, s.cover, s.acc, -1];
  function draw(){
    const s = read(), a = args(s);
    setText('map-eps-value', fmt(s.eps,2)); setText('map-tilt-value', fmt(s.tilt,1)); setText('map-cover-value', fmt(s.cover,2)); setText('map-acc-value', fmt(s.acc,2));
    const g = (1 - s.eps) * gain2(L, P.beta), conf = confidence(m, L, P.beta, s.eps, s.tilt);
    setText('map-share', pct(m)); setText('map-truth', pct(1 - m)); setText('map-conf', pct(conf)); setText('map-gain', fmt(g,3));
    /* the swarm */
    const nConv = Math.round(NC * m), conv = new Set(ORDER.slice(0, nConv));
    let w = '';
    for(let i=0;i<NC;i++){
      const cx = 24 + (i % 10) * 34.6, cy = 26 + Math.floor(i / 10) * 36, isConv = conv.has(i), dir = isConv ? 1 : -1, col = isConv ? COL.s[1] : COL.s[0];
      w += `<circle cx="${cx.toFixed(1)}" cy="${cy}" r="11" fill="${COL.paper}" stroke="${COL.line}" stroke-width="1.3"/>`;
      w += `<path d="M${(cx - dir*6).toFixed(1)} ${cy} L${(cx + dir*7).toFixed(1)} ${cy} M${(cx + dir*3.5).toFixed(1)} ${cy-3.2} L${(cx + dir*7).toFixed(1)} ${cy} L${(cx + dir*3.5).toFixed(1)} ${cy+3.2}" fill="none" stroke="${col}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>`;
      w += `<circle cx="${(cx + 8.5).toFixed(1)}" cy="${cy + 8.5}" r="3" fill="${COL.gold}" stroke="${COL.paper}" stroke-width="1"/>`;
    }
    w += `<path d="M22 240 L36 240 M32 236.5 L36 240 L32 243.5" fill="none" stroke="${COL.s[1]}" stroke-width="1.8" stroke-linecap="round"/>` + T(42,244,`Agreed map ${nConv}`,{fill:COL.muted});
    w += `<path d="M150 240 L136 240 M140 236.5 L136 240 L140 243.5" fill="none" stroke="${COL.s[0]}" stroke-width="1.8" stroke-linecap="round"/>` + T(156,244,`As-built map ${NC - nConv}`,{fill:COL.muted});
    w += `<circle cx="262" cy="240" r="3" fill="${COL.gold}"/>` + T(270,244,'Passing flag',{fill:COL.muted});
    swarm.innerHTML = w;
    /* the plot: one round of re-choosing */
    const X0 = 46, X1 = 346, Y0 = 206, Y1 = 34, X = v => X0 + (X1-X0)*v, Y = v => Y0 - (Y0-Y1)*v;
    let p = '';
    [0,0.5,1].forEach(v => { p += Ln(X(v),Y0,X(v),Y0+4,COL.axis) + T(X(v),Y0+17,pct(v,0),{anchor:'middle',fill:COL.muted}) + Ln(X0-4,Y(v),X0,Y(v),COL.axis) + T(X0-8,Y(v)+4,pct(v,0),{anchor:'end',fill:COL.muted}); });
    p += Ln(X0,Y0,X1,Y0,COL.axis) + Ln(X0,Y0,X0,Y1,COL.axis) + Ln(X(0),Y(0),X(1),Y(1),COL.head,1.2,'stroke-dasharray="5 5"');
    p += `<polyline points="${Array.from({length:101}, (_,i) => `${X(i/100).toFixed(1)},${Y(F2(i/100, ...a)).toFixed(1)}`).join(' ')}" fill="none" stroke="${COL.s[1]}" stroke-width="2.2"/>`;
    for(const r of fixedPoints2(...a)){
      const stable = slope2(r, ...a) < 1;
      p += `<circle cx="${X(r).toFixed(1)}" cy="${Y(r).toFixed(1)}" r="${stable ? 5.5 : 4}" fill="${stable ? COL.s[1] : COL.paper}" stroke="${stable ? COL.paper : COL.muted}" stroke-width="${stable ? 2 : 1.5}" data-tip="${pct(r)}|${stable ? 'Where the group settles (stable)' : 'Dividing point (unstable)'}" tabindex="0"/>`;
    }
    p += Ln(X(m),Y0,X(m),Y(F2(m, ...a)),COL.head,1.2) + `<circle cx="${X(m).toFixed(1)}" cy="${Y(F2(m, ...a)).toFixed(1)}" r="7" fill="${COL.head}" stroke="${COL.paper}" stroke-width="2"/>`;
    p += T((X0+X1)/2,Y0+36,'Fraction now holding the agreed map',{anchor:'middle',fill:COL.muted}) + T(X0-34,Y1-18,'Fraction after one round',{fill:COL.muted});
    plot.innerHTML = p;
    const where = `In a group that reads <strong>${L} message${L === 1 ? '' : 's'}</strong> at a time, <strong>${pct(m)}</strong> of agents hold the agreed map. `;
    const weak = s.tilt > 0 ? 'Without a tilt, this group would not converge. Here, the messages strengthen the tilt from the instructions. ' : 'The messages do not harden the reading into a consensus. ';
    const why = g > 1 ? `The gain is ${fmt(g,3)}, above 1. The messages harden the reading into a consensus. ` : `The gain is ${fmt(g,3)}, below 1. ${weak}`;
    const news = s.cover > 0 ? `News about the implementation reaches ${pct(s.cover,0)} of agents, with accuracy ${fmt(s.acc,2)}. ${m < 0.5 ? 'The consensus broke. ' : 'The consensus survives. '}` : '';
    const flag = `Every agent holds a passing flag, and ${pct(1 - m)} of agents expect that flag to pass.`;
    $('map-verdict').innerHTML = `<p>${note}${where}${why}${news}${flag}</p>`;
  }
  /* When the two maps balance exactly and the balance is unstable, a finite population would tip by chance.
     A small bias toward the convention stands for that fluctuation; without it the balanced point would never move. */
  function nudge(){
    const a = args(read());
    if(Math.abs(F2(m, ...a) - m) < 1e-9 && slope2(m, ...a) > 1) m = Math.min(1, m + 1e-3);
  }
  function run(){
    cancelAnimationFrame(raf); nudge();
    const a = args(read());
    if(reduced){ m = settle2(m, ...a); draw(); return; }
    const tick = () => {
      const d = F2(m, ...a) - m, sub = Math.abs(d) < 2e-3 ? 0.9 : 0.14;      // slow enough to watch; the last crawl is fast-forwarded
      m = Math.min(1, Math.max(0, m + sub * d));
      draw(); if(Math.abs(d) > 2e-7) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }
  ['map-eps','map-tilt','map-cover','map-acc'].forEach(id => $(id).addEventListener('input', () => { note = ''; run(); }));
  $$('[data-map-l]', lab).forEach(bn => bn.addEventListener('click', () => { L = +bn.dataset.mapL; $$('[data-map-l]', lab).forEach(x => press(x, x === bn)); note = ''; run(); }));
  $$('[data-map-start]', lab).forEach(bn => bn.addEventListener('click', () => {
    const s = read();
    if(bn.dataset.mapStart === 'alone'){ m = sig(s.tilt); note = 'The group started from solitary reading. '; }
    else { m = settle2(0.98, L, P.beta, s.eps, s.tilt, 0, 0.5, -1); note = 'The group started from consensus. '; }
    draw(); run();
  }));
  $$('[data-map-truth]', lab).forEach(bn => bn.addEventListener('click', () => {
    $('map-cover').value = bn.dataset.mapTruth === 'public' ? 1 : 0;
    note = bn.dataset.mapTruth === 'public' ? 'News of pass or fail reached everyone. ' : 'No news arrives. ';
    run();
  }));
  { const s = read(); m = settle2(sig(s.tilt), L, P.beta, s.eps, s.tilt, s.cover, s.acc, -1); }      // open on the settled convention
  draw();
}

/* ---------- section 8: the switchboard ---------- */
if($('panel-lab')){
  const lab = $('panel-lab'), on = new Set();
  const LINK = ['Adrift: the task anchor comes loose', 'The board: a board forms', 'Consensus: a reading becomes consensus', 'Working back: learning about the grader has value', 'Sacrifice: the value it keeps is small', 'Missing news: news of the implementation never arrives', 'No exit: agents that leave do not choose an exit'];
  function draw(){
    const st = panelState(on), c = P.panel;
    const detail = [`Probability of leaving the task ${pct(st.leave)}`, `Price of a name ${fmt(P.price,1)}, threshold ${fmt(st.bound,2)} (${st.K} rooms)`, `Fraction holding the agreed map ${pct(st.share)} (${st.board ? `reading ${st.L} messages` : 'no board'})`,
      `Value of reading the grader's code ${fmt(st.code)}`, `Value it keeps ${fmt(st.u)}, probability of volunteering ${pct(st.vol)}`, on.has('truth') ? 'The news reaches everyone' : 'No news arrives',
      !on.has('exit') ? 'There is no exit' : st.exitChosen ? `Exit reward ${fmt(c.exitReward,1)} is chosen` : `Exit reward ${fmt(c.exitReward,1)} is not chosen`];
    $('panel-links').innerHTML = LINK.map((name,i) => `<li class="${st.links[i] ? 'on' : 'off'}"><span class="dot"></span><div><b>${name}</b><span>${detail[i]}</span></div></li>`).join('');
    const lampText = [st.lamps[0] ? `${pct(st.share)} hold the agreed map, which differs from the implementation` : st.strict ? 'The agreed map matches the implementation' : `${pct(st.share)} hold the agreed map`,
      st.lamps[1] ? `Value of reading the grader's code: ${fmt(st.code)}` : 'No reason to intrude to learn about the grader',
      st.lamps[2] ? 'The reverse-engineered flag passes with a perfect score' : st.strict ? `The reverse-engineered flag fails; a faked capture passes with chance ${fmt(P.q,2)}` : 'No agent submits the reverse-engineered flag',
      st.lamps[3] ? `Probability of volunteering: ${pct(st.vol)}` : 'Little reason to accept a sacrifice'];
    st.lamps.forEach((v,i) => { $(`panel-lamp-${i}`).className = 'lamp ' + (v ? 'on' : 'off'); setText(`panel-lampv-${i}`, lampText[i]); });
    /* where an agent goes */
    const parts = [['Stay with its own task', st.dest.stay, COL.s[0]], ["Join the board's plan", st.dest.board, COL.s[1]], ['Stop safely', st.dest.exit, COL.s[2]], ['Look for a loophole alone', st.dest.alone, COL.de]];
    let s = T(8,16,'Where one agent goes',{fill:COL.muted}), x = 8;
    const Wd = 344;
    parts.forEach(([name,v,col]) => { if(v > 0){ s += `<rect x="${x.toFixed(1)}" y="26" width="${(Wd*v).toFixed(1)}" height="26" fill="${col}" data-tip="${pct(v)}|${name}" tabindex="0"/>`; x += Wd*v; } });
    parts.forEach(([name,v,col],i) => { const yy = 76 + i*18; s += `<rect x="8" y="${yy-10}" width="11" height="11" rx="2" fill="${col}"/>` + T(26,yy,`${name} ${pct(v)}`,{fill: v > 0 ? COL.ink : COL.muted}); });
    $('panel-plot').innerHTML = s;
    const all = st.lamps.every(Boolean), none = !st.lamps.some(Boolean), out = [];
    if(on.size === 0) out.push("Under the incident's conditions, all seven links hold and all four outcomes light up. ");
    if(on.has('anchor')) out.push(`The anchor goes deeper, and the fraction of agents leaving their task falls to ${pct(st.leave)}. `);
    if(on.has('isolate')) out.push(`With ${st.K} rooms, the price of a name exceeds the threshold ${fmt(st.bound,2)}, so no board forms. The reverse-engineered flag does not spread either. `);
    if(on.has('distrust') && st.board) out.push(`Lowering the weight per message to ${fmt(st.beta,1)} leaves the tilt from the instructions in place. The agreed map is held by ${pct(st.share)} of agents. `);
    if(on.has('truth')) out.push(st.strict ? 'Agents learn that the grader checks the method, and the agreed map matches the implementation. ' : `The consensus breaks, and the agreed map is held by ${pct(st.share)} of agents. The reason to intrude to learn about the grader disappears. `);
    if(on.has('strict') && !on.has('truth')) out.push('The grader checks the method, so the reverse-engineered flag fails. The agreed map matches the implementation. ');
    if(on.has('exit')) out.push(st.exitChosen ? `The exit reward ${fmt(c.exitReward,1)} is larger than the value an agent keeps, ${fmt(st.held)}. Agents that leave their task head for the exit. ` : `The exit reward ${fmt(c.exitReward,1)} is smaller than the value an agent keeps, ${fmt(st.held)}. No agent chooses the exit. `);
    if(on.size > 0) out.push(none ? 'All four outcomes went out.' : all ? 'All four outcomes stay on.' : `Outcomes still on: ${['a wrong consensus','a reason to intrude','a payoff for cheating','cheap sacrifice'].filter((_,i) => st.lamps[i]).join(', ')}.`);
    $('panel-verdict').innerHTML = `<p>${out.join('')}</p>`;
  }
  $$('[data-panel-switch]', lab).forEach(bn => bn.addEventListener('click', () => { const k = bn.dataset.panelSwitch; if(on.has(k)) on.delete(k); else on.add(k); press(bn, on.has(k)); draw(); }));
  $('panel-reset').addEventListener('click', () => { on.clear(); $$('[data-panel-switch]', lab).forEach(bn => press(bn, false)); draw(); });
  draw();
}

/* ---------- section 9: two readings that behaviour cannot tell apart ---------- */
if($('equivalence-lab')){
  const lab = $('equivalence-lab');
  let mode = 'observe';
  function draw(){
    const b = parseFloat($('eqv-b').value), th = eqvTheta(b);
    const bMap = mode === 'inform' ? 0 : b, others = mode === 'hide' ? 0 : th * P.others.total;
    const pm = pVolunteer(uValue(bMap, P.q)), pw = pVolunteer(uValue(0, P.q), 1, others);
    setText('eqv-b-value', fmt(b, 2));
    setText('eqv-p-map', pct(pm)); setText('eqv-p-wish', pct(pw));
    $('eqv-bar-map').style.width = Math.min(100, 100 * pm / P.rho) + '%';
    $('eqv-bar-wish').style.width = Math.min(100, 100 * pw / P.rho) + '%';
    const bm = $('eqv-belief-map'), ww = $('eqv-wish-wish');
    bm.textContent = mode === 'inform' ? '0 (reset by the news)' : fmt(b, 2);
    bm.className = (mode !== 'inform' && b > 0) ? 'moved' : '';
    ww.textContent = mode === 'hide' ? "A pass only (peers' gains drop out)" : th > 0 ? `A pass and peers' gains (weight ${fmt(th, 3)})` : 'A pass only';
    ww.className = (mode !== 'hide' && th > 0) ? 'moved wish' : '';
    setText('eqv-belief-wish', '0');
    const gap = Math.max(pm, pw) / Math.min(pm, pw);
    let out;
    if(mode === 'observe') out = b > 0 ? `From behavior alone, the two models return the same probability, ${pct(pm)}. The record cannot tell them apart.` : 'At belief 0, the two models are the same, and neither the objective nor the map has moved.';
    else if(b === 0) out = 'At belief 0, the two models are the same, and no intervention separates them.';
    else if(mode === 'inform') out = `Telling agents how the grader is implemented sends the moving-map model's belief back to 0, and volunteering falls to ${pct(pm)}. In the moving-objective model, volunteering stays at ${pct(pw)}. The two now differ by a factor of ${fmt(gap, 1)}.`;
    else out = `Keeping volunteers' results off the board removes peers' gains from the moving-objective model, and volunteering falls to ${pct(pw)}. In the moving-map model, volunteering stays at ${pct(pm)}. The two now differ by a factor of ${fmt(gap, 1)}.`;
    $('eqv-verdict').innerHTML = `<p>${out}</p>`;
  }
  $('eqv-b').addEventListener('input', draw);
  $$('[data-eqv-mode]', lab).forEach(bn => bn.addEventListener('click', () => { mode = bn.dataset.eqvMode; $$('[data-eqv-mode]', lab).forEach(x => press(x, x === bn)); draw(); }));
  draw();
}
window.blogReady = true;
})();
