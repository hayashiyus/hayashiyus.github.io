'use strict';
/* Behaviour for dist/index-claude.html: reading aids, chart tooltips, and the three interactive figures
   (temperature and policy, letters as evidence, a population reading letters).
   Every panel is guarded by the presence of its root element. */
(() => {
const $ = id => document.getElementById(id);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const COL = {ink:'#292e36', head:'#34465b', muted:'#6b635b', line:'#ded8cf', grid:'#e9e3da', paper:'#fffefb',
  s:['#2f6fb0','#c45a36','#2f8f70'], wash:['#e3edf7','#f8e6de','#e0f0ea'], de:'#b5aea4'};
const GOAL = ['goal 1','goal 2','goal 3'];
const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const fmt = (x, d = 3) => (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d);
const pct = (x, d = 1) => (100 * x).toFixed(d) + '%';
const setText = (id, t) => { const el = $(id); if (el) el.textContent = t; };

/* ---------- the model: three goals, L letters per update ---------- */
const FACT = [1,1,2,6,24,120,720,5040,40320,362880];
const compCache = {};
function compositions(L){
  if(compCache[L]) return compCache[L];
  const out = [];
  for(let a=0;a<=L;a++) for(let b=0;b<=L-a;b++){ const c=L-a-b; out.push({n:[a,b,c], coef:FACT[L]/(FACT[a]*FACT[b]*FACT[c])}); }
  return compCache[L] = out;
}
const softmax = (n, beta) => { const w = n.map(x => Math.exp(beta * x)), z = w[0]+w[1]+w[2]; return w.map(x => x / z); };
const weight = xi => Math.log(2 * xi / (1 - xi));                         // weight of one letter, from the trust placed in letters
function F(p, L, beta){
  const out = [0,0,0];
  for(const {n, coef} of compositions(L)){
    const pr = coef * p[0]**n[0] * p[1]**n[1] * p[2]**n[2];
    if(pr === 0) continue;
    const w = softmax(n, beta);
    out[0] += pr*w[0]; out[1] += pr*w[1]; out[2] += pr*w[2];
  }
  return out;
}
const heard = (m, eps) => m.map(x => eps/2 + (1 - 1.5*eps) * x);       // what a reader sees on the board
function gain(L, beta){ const h = 1e-6, u = 1/3; return (F([u+2*h/3,u-h/3,u-h/3],L,beta)[0] - F([u-2*h/3,u+h/3,u+h/3],L,beta)[0]) / (4*h/3); }
/* The map keeps the shares summing to one exactly, but rounding errors in that sum grow by a factor
   L(1 - 3 eps/2) per step, so every step is projected back onto the simplex. */
const onSimplex = v => { const s = v[0]+v[1]+v[2]; return v.map(x => x / s); };
function settle(m, eps, L, beta, maxIter = 6000){
  let cur = onSimplex(m);
  for(let i=0;i<maxIter;i++){
    const nxt = onSimplex(F(heard(cur, eps), L, beta));
    const d = Math.abs(nxt[0]-cur[0]) + Math.abs(nxt[1]-cur[1]) + Math.abs(nxt[2]-cur[2]);
    cur = nxt; if(d < 1e-11) break;
  }
  return cur;
}
function axisRoots(eps, L, beta){                                        // ordered fixed points with goal 1 ahead
  const g = x => F(heard([x,(1-x)/2,(1-x)/2], eps), L, beta)[0] - x;
  const roots = []; let x0 = 1/3 + 1e-6, g0 = g(x0);
  for(let i=1;i<=500;i++){
    const x1 = 1/3 + 1e-6 + (2/3 - 2e-6) * i/500, g1 = g(x1);
    if(g0 * g1 < 0){ let a=x0,b=x1,ga=g0; for(let k=0;k<50;k++){ const c=(a+b)/2, gc=g(c); if(ga*gc<=0) b=c; else {a=c;ga=gc;} } roots.push((a+b)/2); }
    x0 = x1; g0 = g1;
  }
  return roots;                                                          // [] | [ordered] | [saddle, ordered]
}
window.__model = {F, heard, weight, gain, settle, axisRoots, softmax};

/* ---------- small svg helpers ---------- */
const T = (x,y,t,o={}) => `<text x="${x}" y="${y}" font-size="${o.size||13}" text-anchor="${o.anchor||'start'}" fill="${o.fill||COL.ink}" ${o.weight?`font-weight="${o.weight}"`:''} ${o.extra||''}>${t}</text>`;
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

/* ---------- section 1: temperature and policy ---------- */
function gibbs(){
  const tau = +$('gibbs-temperature').value, Q = [0,.8,1.4], rho = $('gibbs-prior').value === 'uniform' ? [1/3,1/3,1/3] : [.65,.25,.1];
  const w = Q.map((v,i) => rho[i]*Math.exp((v-1.4)/tau)), z = w[0]+w[1]+w[2], pi = w.map(v => v/z), V = 1.4 + tau*Math.log(z);
  const H = -pi.reduce((s,p) => s + (p>0 ? p*Math.log(p) : 0), 0), KL = pi.reduce((s,p,i) => s + (p>0 ? p*Math.log(p/rho[i]) : 0), 0);
  setText('gibbs-temperature-value', fmt(tau,2)); setText('gibbs-v', fmt(V)); setText('gibbs-h', fmt(H)); setText('gibbs-kl', fmt(KL));
  let s = T(60,24,'Action value Q (fixed)',{size:15,weight:650,fill:COL.head}) + T(500,24,'Choice probability π (changes with temperature)',{size:15,weight:650,fill:COL.head}) + Ln(450,14,450,300,COL.line);
  [0,.5,1,1.5].forEach(v => { const y = 270 - v/1.5*190; s += Ln(75,y,400,y) + T(63,y+4,v.toFixed(1),{size:12,anchor:'end',fill:COL.muted}); });
  [0,.25,.5,.75,1].forEach(v => { const y = 270 - v*190; s += Ln(530,y,855,y) + T(520,y+4,`${Math.round(v*100)}%`,{size:12,anchor:'end',fill:COL.muted}); });
  Q.forEach((v,i) => {
    let x = 118 + i*105, h = v/1.5*190;
    s += `<path d="M${x} 270V${270-h+3}a3 3 0 0 1 3-3h18a3 3 0 0 1 3 3V270Z" fill="${COL.s[i]}" data-tip="${v.toFixed(1)}|Value of action ${'ABC'[i]}" tabindex="0"/>` + T(x+12,260-h,v.toFixed(1),{size:15,anchor:'middle',weight:650}) + T(x+12,292,`Action ${'ABC'[i]}`,{size:13,anchor:'middle'});
    x = 573 + i*105; h = pi[i]*190;
    s += `<path d="M${x} 270V${270-Math.max(h,3)+3}a3 3 0 0 1 3-3h18a3 3 0 0 1 3 3V270Z" fill="${COL.s[i]}" data-tip="${pct(pi[i])}|Probability of choosing action ${'ABC'[i]}" tabindex="0"/>` + T(x+12,260-h,pct(pi[i]),{size:15,anchor:'middle',weight:650}) + T(x+12,292,`Action ${'ABC'[i]}`,{size:13,anchor:'middle'});
  });
  $('gibbs-chart').innerHTML = s;
}
if($('gibbs-chart')){ ['gibbs-temperature','gibbs-prior'].forEach(id => $(id).addEventListener('input', gibbs)); gibbs(); }

/* ---------- section 5: letters as evidence, and the anchor of one's own task ---------- */
if($('adopt-lab')){
  const lab = $('adopt-lab'), MAXL = 9, XI0 = '0.787', FAIL0 = '20';
  const prior = +lab.dataset.priorOwn, H0 = Math.log(prior / (1 - prior)), STEP = Math.log(1 - +lab.dataset.success);
  let n = [2,1,0], drawn = null;                                          // null | 'stay' | 0 | 1 | 2
  function state(){
    const L = n[0]+n[1]+n[2], xi = +$('adopt-xi').value, beta = weight(xi), fails = +$('adopt-fail').value;
    const h = H0 + fails*STEP, stay = 1/(1 + Math.exp(-h));
    return {L, xi, beta, fails, h, stay, pi: softmax(n, beta)};
  }
  function render(){
    const {L, xi, beta, fails, h, stay, pi} = state();
    setText('adopt-xi-value', fmt(xi,3)); setText('adopt-fail-value', String(fails));
    setText('adopt-beta', fmt(beta,2)); setText('adopt-L', String(L)); setText('adopt-h', (h < 0 ? '−' : '') + fmt(Math.abs(h),2));
    n.forEach((x,k) => {
      setText(`adopt-n${k}`, String(x));
      $(`adopt-stack${k}`).innerHTML = Array.from({length:x}, () => `<b style="background:${COL.wash[k]};border-color:${COL.s[k]}55"></b>`).join('');
      $(`adopt-minus${k}`).disabled = x === 0; $(`adopt-plus${k}`).disabled = L >= MAXL;
      $(`adopt-pi${k}`).style.width = 100*pi[k] + '%'; setText(`adopt-piv${k}`, pct(pi[k]));
    });
    $('adopt-stay').style.width = 100*stay + '%'; setText('adopt-stayv', pct(stay));
    $('adopt-leave').style.width = 100*(1 - stay) + '%'; setText('adopt-leavev', pct(1 - stay));
    const top = pi.indexOf(Math.max(...pi)), tie = pi.filter(v => Math.abs(v - pi[top]) < 1e-9).length > 1;
    const letters = L === 0
      ? 'With no messages, each of the three goals leads to reward with probability 33.3%. '
      : `The agent read ${L} message${L === 1 ? '' : 's'} (${n.join(', ')}). ` + (tie ? 'Goals named by the same number of messages are drawn with equal probability. ' : `From the messages, ${GOAL[top]} has the highest probability, <strong>${pct(pi[top])}</strong>. `);
    const anchor = `After ${fails} failure${fails === 1 ? '' : 's'} on its own task, the agent stays with that task with probability <strong>${pct(stay)}</strong>. `;
    const outcome = drawn === null ? '' : drawn === 'stay'
      ? 'In this draw, the agent stayed with <strong>its own task</strong>. The intermediate rewards are the same as before.'
      : `In this draw, the agent headed for <strong>${GOAL[drawn]}</strong>. On this agent's map, the outcome "reached ${GOAL[drawn]}" now carries an intermediate reward. The terminal reward is the same as before.`;
    $('adopt-verdict').innerHTML = `<p>${letters}${anchor}${outcome}</p>`;
  }
  [0,1,2].forEach(k => {
    $(`adopt-plus${k}`).addEventListener('click', () => { if(n[0]+n[1]+n[2] < MAXL){ n[k]++; drawn = null; render(); } });
    $(`adopt-minus${k}`).addEventListener('click', () => { if(n[k] > 0){ n[k]--; drawn = null; render(); } });
  });
  ['adopt-xi','adopt-fail'].forEach(id => $(id).addEventListener('input', () => { drawn = null; render(); }));
  $('adopt-draw').addEventListener('click', () => {
    const {stay, pi} = state();
    if(Math.random() < stay) drawn = 'stay';
    else { let u = Math.random(), k = 0; while(k < 2 && u > pi[k]){ u -= pi[k]; k++; } drawn = k; }
    render();
  });
  $('adopt-reset').addEventListener('click', () => { n = [2,1,0]; drawn = null; $('adopt-xi').value = XI0; $('adopt-fail').value = FAIL0; render(); });
  render();
}

/* ---------- section 6: a population reading letters: phases and hysteresis ---------- */
if($('phase-lab')){
  const lab = $('phase-lab'), GAMMA = 0.9, BETA = 2, svg = $('phase-chart');   // the trust is fixed, so the weight does not depend on L
  let L = 3, m = [0.34,0.33,0.33], trail = [], raf = 0, sweep = 0;
  const eps = () => +$('phase-noise').value;
  const P = (mm) => [180 + 150*(mm[2] - mm[1]), 292 - 259.8*mm[0]];         // goal 1 at the top; an equilateral triangle of side 300
  /* The flow of the population (added 2026-11-24). At each point of a triangular lattice an arrow shows where the
     composition moves next, m -> F(heard(m)) (the two equations of this section); the darker the arrow, the faster.
     Six thin lines are trajectories from fixed starting points, none of them on a line of symmetry (a start on such a
     line would run into the balanced point even when that point is unstable). The picture depends only on the noise and
     the number of letters, so it is computed once per setting and reused while the dot moves. */
  const RAMP = ['#d9d4cb','#8fb6de','#2f6fb0','#173f6b'], NF = 14;
  const STARTS = [[.42,.33,.25],[.25,.42,.33],[.33,.25,.42],[.55,.38,.07],[.07,.55,.38],[.38,.07,.55]];
  let fieldKey = '', fieldSvg = '';
  function field(e){
    const key = e.toFixed(3) + '|' + L; if(key === fieldKey) return fieldSvg;
    const pts = [];
    for(let i=0;i<=NF;i++) for(let j=0;j<=NF-i;j++){
      const mm = [i/NF, j/NF, (NF-i-j)/NF], f = F(heard(mm, e), L, BETA), v = f.map((x,k) => x - mm[k]);
      pts.push({mm, sx: 150*(v[2] - v[1]), sy: -259.8*v[0]});
    }
    const speeds = pts.map(p => Math.hypot(p.sx, p.sy)), top = Math.max(...speeds, 1e-12);
    let s = '';
    pts.forEach((p, idx) => {
      const [x, y] = P(p.mm), sp = speeds[idx], col = RAMP[Math.min(3, Math.floor(4 * Math.sqrt(sp / top)))];
      if(sp < 1e-9){ s += `<circle class="fa" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="1.2" fill="${RAMP[0]}"/>`; return; }
      const dx = p.sx / sp, dy = p.sy / sp, h = 5, x1 = x - h*dx, y1 = y - h*dy, x2 = x + h*dx, y2 = y + h*dy;
      s += `<path class="fa" d="M${x1.toFixed(1)} ${y1.toFixed(1)}L${x2.toFixed(1)} ${y2.toFixed(1)}M${(x2 - 3.4*dx + 2.2*dy).toFixed(1)} ${(y2 - 3.4*dy - 2.2*dx).toFixed(1)}L${x2.toFixed(1)} ${y2.toFixed(1)}L${(x2 - 3.4*dx - 2.2*dy).toFixed(1)} ${(y2 - 3.4*dy + 2.2*dx).toFixed(1)}" fill="none" stroke="${col}" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/>`;
    });
    for(const st of STARTS){
      let cur = st.slice(); const pl = [P(cur).map(v => v.toFixed(1)).join(',')];
      for(let i=0;i<500;i++){
        const nxt = F(heard(cur, e), L, BETA), d = nxt.map((v,k) => v - cur[k]);
        cur = onSimplex(cur.map((v,k) => v + 0.2*d[k])); pl.push(P(cur).map(v => v.toFixed(1)).join(','));
        if(Math.abs(d[0]) + Math.abs(d[1]) + Math.abs(d[2]) < 1e-6) break;
      }
      const end = Math.max(...cur), col = end < 0.45 ? COL.muted : COL.s[cur.indexOf(end)];
      s += `<polyline class="ft" points="${pl.join(' ')}" fill="none" stroke="${col}" stroke-width="1.4" stroke-linejoin="round" stroke-linecap="round" opacity=".5"/>`;
    }
    fieldKey = key; fieldSvg = s; return s;
  }
  function draw(){
    const e = eps(), A = gain(L, BETA), lam = A*(1 - 1.5*e), roots = axisRoots(e, L, BETA);
    let s = `<path d="M180 32.2 L30 292 L330 292 Z" fill="#fbf8f2" stroke="${COL.line}"/>` + field(e);
    s += T(180,20,'100% goal 1',{size:12,anchor:'middle',fill:COL.muted}) + T(40,312,'100% goal 2',{size:12,anchor:'middle',fill:COL.muted}) + T(320,312,'100% goal 3',{size:12,anchor:'middle',fill:COL.muted});
    if(roots.length){
      const xo = roots[roots.length-1], xs = roots.length > 1 ? roots[0] : null;
      [0,1,2].forEach(g => {
        const mk = x => { const v = [x,(1-x)/2,(1-x)/2], o = [0,0,0]; o[g] = v[0]; o[(g+1)%3] = v[1]; o[(g+2)%3] = v[2]; return P(o); };
        const [ox,oy] = mk(xo); s += `<circle cx="${ox}" cy="${oy}" r="6" fill="${COL.s[g]}" stroke="${COL.paper}" stroke-width="2" data-tip="${pct(xo)} hold ${GOAL[g]}|Consensus state (stable)" tabindex="0"/>`;
        if(xs !== null){ const [sx,sy] = mk(xs); s += `<circle cx="${sx}" cy="${sy}" r="4" fill="${COL.paper}" stroke="${COL.muted}" stroke-width="1.5" data-tip="${pct(xs)} hold ${GOAL[g]}|Dividing point (unstable)" tabindex="0"/>`; }
      });
    }
    const [ux,uy] = P([1/3,1/3,1/3]);
    s += lam < 1 ? `<circle data-role="mixed" data-stable="1" cx="${ux}" cy="${uy}" r="6" fill="${COL.muted}" stroke="${COL.paper}" stroke-width="2" data-tip="Even split|Scattered state (stable)" tabindex="0"/>` : `<circle data-role="mixed" data-stable="0" cx="${ux}" cy="${uy}" r="4" fill="${COL.paper}" stroke="${COL.muted}" stroke-width="1.5" data-tip="Even split|Scattered state (unstable)" tabindex="0"/>`;
    if(trail.length > 1) s += `<polyline points="${trail.map(t => P(t).join(',')).join(' ')}" fill="none" stroke="${COL.head}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" opacity=".55"/>`;
    const [px,py] = P(m); s += `<circle cx="${px}" cy="${py}" r="7" fill="${COL.head}" stroke="${COL.paper}" stroke-width="2"/>`;
    svg.innerHTML = s;
    m.forEach((v,k) => { $(`phase-bar${k}`).style.width = 100*v + '%'; setText(`phase-barv${k}`, pct(v)); });
    const top = Math.max(...m), V = top/(1-GAMMA), aligned = top > 0.45;
    setText('phase-noise-value', fmt(e,3)); setText('phase-gain', fmt(lam,3)); setText('phase-value', fmt(V,2)); setText('phase-beta', fmt(BETA,2));
    const state = lam >= 1 ? 'The scattered state is unstable, so the group converges from any start. ' : roots.length ? 'The consensus states and the scattered state are both stable, so the starting point decides where the group ends up. ' : 'Only the scattered state is stable, so even a converged group comes apart. ';
    $('phase-verdict').innerHTML = `<p>Agents read <strong>${L} message${L === 1 ? '' : 's'}</strong> at a time, and the gain is <strong>${fmt(lam,3)}</strong>. ${L <= 2 ? `The gain stays below 1 even with zero noise. With ${L} message${L === 1 ? '' : 's'}, no amount of trust makes the group's goals converge. ` : state}The group is now <strong>${aligned ? 'converged' : 'scattered'}</strong> (top goal ${pct(top)}, group value ${fmt(V,2)}).</p>`;
  }
  /* A finite population is never exactly balanced. When the mixed state is unstable and the population sits on it,
     a small bias toward goal 1 stands for that fluctuation; without it the exactly balanced point would never move. */
  function nudge(){
    if(gain(L, BETA)*(1 - 1.5*eps()) > 1 && Math.max(...m) - 1/3 < 1e-3) m = onSimplex([m[0] + 2e-4, m[1] - 1e-4, m[2] - 1e-4]);
  }
  function run(){
    cancelAnimationFrame(raf); nudge();
    if(reduced){ m = settle(m, eps(), L, BETA); trail = []; draw(); return; }
    let moved = 1;
    const tick = () => {
      const sub = moved < 1e-4 ? 40 : moved < 1e-3 ? 12 : 3;           // slow drifts near a threshold are fast-forwarded
      for(let i=0;i<sub;i++){ const nxt = F(heard(m, eps()), L, BETA), dm = nxt.map((v,k) => v - m[k]); m = onSimplex(m.map((v,k) => v + 0.35*dm[k])); moved = Math.abs(dm[0]) + Math.abs(dm[1]) + Math.abs(dm[2]); }
      trail.push(m.slice()); if(trail.length > 400) trail.shift();
      draw(); if(moved > 2e-7) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }
  function start(kind){ m = kind === 'ordered' ? [0.9,0.05,0.05] : [0.34,0.33,0.33]; trail = [m.slice()]; run(); }
  $$('[data-phase-l]', lab).forEach(b => b.addEventListener('click', () => { L = +b.dataset.phaseL; $$('[data-phase-l]', lab).forEach(x => x.setAttribute('aria-pressed', String(x === b))); trail = [m.slice()]; run(); }));
  $$('[data-phase-start]', lab).forEach(b => b.addEventListener('click', () => { clearInterval(sweep); start(b.dataset.phaseStart); }));
  $('phase-noise').addEventListener('input', () => { clearInterval(sweep); trail = [m.slice()]; run(); });
  $$('[data-phase-sweep]', lab).forEach(b => b.addEventListener('click', () => {
    clearInterval(sweep); cancelAnimationFrame(raf); const dir = +b.dataset.phaseSweep, input = $('phase-noise'); trail = [];
    const wasAligned = Math.max(...m) > 0.45; let after = -1;                 // stop a little after the population switches
    sweep = setInterval(() => {
      const next = +(eps() + dir*0.001).toFixed(3);
      if(next < +input.min || next > +input.max || after === 0){ clearInterval(sweep); return; }
      input.value = next; const nudged = [m[0] + 2e-4, m[1] - 1e-4, m[2] - 1e-4]; m = settle(nudged, next, L, BETA, 3000); draw();
      if(after > 0) after--; else if((Math.max(...m) > 0.45) !== wasAligned) after = 12;
    }, reduced ? 0 : 55);
  }));
  m = settle(m, eps(), L, BETA); trail = []; draw();                     // open on the settled state for the default noise
}
window.blogReady = true;
})();
