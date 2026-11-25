const brightCoverGeometry = {
    compasses: [
      // Image-space projections of the 11.6 cm compasses on the stone tables.
      {x:582.514,y:333.889,radius:.058,halfWidth:.005,east:[186.391,-28.224],north:[-64.983,-63.39],needleZero:-.84,phase:.1,
       planeEndpoint:{x:751,y:390}},
      {x:505.211,y:646.418,radius:.058,halfWidth:.005,east:[173.301,-115.087],north:[-215.904,-71.917],needleZero:1.72788,phase:1.8,
       planeEndpoint:{x:751,y:390}},
      {x:1027.012,y:525.319,radius:.058,halfWidth:.005,east:[-202.875,-68.071],north:[-133.496,81.137],needleZero:2.63545,phase:3.5,
       planeEndpoint:{x:751,y:390}}
    ],
    board: {x:751,y:390},
    lighthouse: {x:1415,y:54},

  };

function dialBox(compass, index) {
  const [rx, ry] = [[9.1, 3.15], [12.8, 6], [11.3, 4.4]][index];
  return {
    rx, ry,
    left: Math.floor(compass.x - rx - 2),
    top: Math.floor(compass.y - ry - 2),
    width: 2 * Math.ceil(rx) + 5,
    height: 2 * Math.ceil(ry) + 5
  };
}

// The page always displays the exact PNG. Only moving ink is drawn here.
async function initBrightCover(canvas, tilesUrl) {
  const W = canvas.width = 1536, H = canvas.height = 1024, DURATION = 12;
  const ctx = canvas.getContext('2d');
  const {compasses, board, lighthouse} = brightCoverGeometry;
  const tiles = new Image();
  tiles.src = tilesUrl;
  await tiles.decode();
  const patches = compasses.map(dialBox);
  const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
  const ease = x => x*x*(3-2*x);
  const bezier = (a,b,c,d,t) => ({x:(1-t)**3*a.x+3*(1-t)**2*t*b.x+3*(1-t)*t*t*c.x+t**3*d.x,y:(1-t)**3*a.y+3*(1-t)**2*t*b.y+3*(1-t)*t*t*c.y+t**3*d.y});
  const pathPoint = (compass, toBoard, t) => {
    const endpoint = compass.planeEndpoint || board;
    const start = toBoard ? compass : endpoint, end = toBoard ? endpoint : compass;
    const c1 = toBoard ? {x:(compass.x+endpoint.x)/2,y:compass.y-90} : {x:(compass.x+endpoint.x)/2,y:endpoint.y+80};
    const c2 = toBoard ? {x:(compass.x+endpoint.x)/2,y:endpoint.y+60} : {x:(compass.x+endpoint.x)/2,y:compass.y+85};
    return bezier(start,c1,c2,end,t);
  };
  function drawCompass(c, t, arrival) {
    ctx.save(); ctx.translate(c.x,c.y);
    // Invert the full tangent basis to express the screen-space lighthouse
    // heading in the station's local compass coordinates.
    const det=c.east[0]*c.north[1]-c.east[1]*c.north[0];
    const sx=lighthouse.x-c.x, sy=lighthouse.y-c.y;
    const lx=(c.north[1]*sx-c.north[0]*sy)/det;
    const ly=(-c.east[1]*sx+c.east[0]*sy)/det;
    const targetLocal=Math.atan2(ly,lx);
    const delta=Math.atan2(Math.sin(targetLocal-c.needleZero),Math.cos(targetLocal-c.needleZero));
    // No phase wiggle: t=0 and t=DURATION must be pixel-identical.
    const a=c.needleZero+delta*arrival;
    const ux=c.east[0]*Math.cos(a)+c.north[0]*Math.sin(a);
    const uy=c.east[1]*Math.cos(a)+c.north[1]*Math.sin(a);
    const px=c.east[0]*-Math.sin(a)*c.halfWidth+c.north[0]*Math.cos(a)*c.halfWidth;
    const py=c.east[1]*-Math.sin(a)*c.halfWidth+c.north[1]*Math.cos(a)*c.halfWidth;
    const tipScale=c.radius*.68, tailScale=c.radius*.68;
    const tipX=ux*tipScale, tipY=uy*tipScale;
    const tailX=-ux*tailScale, tailY=-uy*tailScale;
    // Two centered triangles: warm red toward the lighthouse, slate toward
    // the opposite side. Both remain inside the authored compass disk.
    ctx.fillStyle='#9a5743';
    ctx.beginPath(); ctx.moveTo(tipX,tipY); ctx.lineTo(px,py); ctx.lineTo(-px,-py); ctx.closePath(); ctx.fill();
    ctx.fillStyle='#606c70';
    ctx.beginPath(); ctx.moveTo(tailX,tailY); ctx.lineTo(px,py); ctx.lineTo(-px,-py); ctx.closePath(); ctx.fill();
    ctx.fillStyle='#79694f';
    ctx.beginPath(); ctx.arc(0,0,Math.max(.65,c.radius*Math.hypot(c.east[0],c.east[1])*.065),0,Math.PI*2); ctx.fill();
    ctx.restore();
  }
  function drawPaperPlane(p, angle, size, alpha, bank) {
    ctx.save(); ctx.translate(p.x,p.y); ctx.rotate(angle); ctx.scale(size,size*bank);
    ctx.globalAlpha=alpha;
    // Two translucent paper wings share a sharp nose and a visible fold.
    ctx.fillStyle='#fffced'; ctx.strokeStyle='rgba(67,87,106,.95)'; ctx.lineWidth=1.5;
    ctx.lineJoin='round';
    ctx.beginPath(); ctx.moveTo(19,0); ctx.lineTo(-15,-11); ctx.lineTo(-6,0); ctx.lineTo(-12,11); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle='rgba(142,174,194,.70)';
    ctx.beginPath(); ctx.moveTo(19,0); ctx.lineTo(-6,0); ctx.lineTo(-12,11); ctx.closePath(); ctx.fill();
    ctx.strokeStyle='rgba(83,106,125,.90)'; ctx.lineWidth=1.2;
    ctx.beginPath(); ctx.moveTo(-6,0); ctx.lineTo(19,0); ctx.stroke();
    ctx.restore();
  }
  function drawMessages(t) {
    for (let i=0;i<3;i++) {
      const c=compasses[i], phase=(t/DURATION+i/3)%1, toBoard=phase<.52, u=toBoard?phase/.52:(phase-.52)/.48;
      const progress=ease(u), p=pathPoint(c,toBoard,progress);
      const before=pathPoint(c,toBoard,clamp(progress-.001,0,1));
      const after=pathPoint(c,toBoard,clamp(progress+.001,0,1));
      const angle=Math.atan2(after.y-before.y,after.x-before.x);
      // Fade at each endpoint so the return heading changes while invisible.
      const fade=ease(clamp(u/.12,0,1))*ease(clamp((1-u)/.12,0,1));
      const actorSize=[.78,1.12,.96][i], depth=toBoard?progress:1-progress;
      const size=1.5*(actorSize*(1-depth)+.75*depth);
      const bank=.91+.09*Math.sin(4*Math.PI*t/DURATION+i);
      drawPaperPlane(p,angle,size,.72*fade,bank);
    }

  }
  return function render(t) {
    const time=((t%DURATION)+DURATION)%DURATION;
    ctx.clearRect(0,0,W,H);
    const arrival=ease((1-Math.cos(2*Math.PI*time/DURATION))/2);
    // Bind the first and last moment to the original painted needles.
    ctx.save();
    ctx.globalAlpha=ease(clamp(Math.min(time,DURATION-time)/.32,0,1));
    for(let i=0;i<compasses.length;i++){
      const {left,top,width,height}=patches[i];
      ctx.drawImage(tiles,i*32,0,width,height,left,top,width,height);
      drawCompass(compasses[i],time,arrival);
    }
    ctx.restore();
    drawMessages(time);
  };
}
