/* 3D upper body for the chest maps. Meshes: data/body3d.json (BodyParts3D, cut and reduced by pipeline/body3d_build.js; the places
   are computed there from the ribs, clavicles, shoulder blades and vertebrae of the same body). Library: three.js (WebGL).
   Body3D.html({label, marks:[{loc,at,text,title,color,ink,sel,ring}], places, compact})   the stage as an HTML string; every mark is a real button
                                                                    places: marks of the body map (data-place) instead of recordings (data-loc)
   Body3D.mount(el, {key, getJSON, view:'front'|'back', at:{loc:place}, layers:[...], valve, note})   draws it and places the marks
   Body3D.AT                                                        place on a page -> place on the model
   Body3D.kill()                                                    stops drawing (route change)
   Without WebGL or the library the stage says so; the list beside it keeps working. */
(function(){
// where the places of the datasets lie on the model: valve areas, SPRSound (side only, no height), the body map for adults
const AT={AV:'AV',PV:'PV',TV:'TV',MV:'MV',p1:'PLL',p2:'XLM',p3:'PRL',p4:'XRM',bLU:'PLU',bRU:'PRU',bLM:'PLM',bRM:'PRM',bLL:'PLL',bRL:'PRL',fRU:'ARU',fLU:'ALU',fRM:'AR5',fLM:'AL5',fRL:'ARL',sR10:'XRL',sL10:'XLL'};
const LIB='https://cdn.jsdelivr.net/npm/three@0.187.0/build/three.module.js';
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const CSS=`.b3-stage{position:relative;height:clamp(380px,46vw,560px);background:radial-gradient(ellipse at 50% 42%,#fff 0,#fff3f0 70%,#fbe6e1 100%);border-block:1.5px solid var(--grid2,#eebcb4);overflow:hidden;touch-action:pan-y;cursor:grab;user-select:none;-webkit-user-select:none}
.b3-stage.drag{cursor:grabbing}.b3-stage:focus-visible{outline:3px solid var(--accent);outline-offset:-3px}.b3-stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.b3-m{position:absolute;left:0;top:0;width:38px;height:38px;margin:-19px 0 0 -19px;padding:0;border-radius:50%;border:2.5px solid #fff;background:var(--c);color:#fff;font:700 14px/1 var(--f);cursor:pointer;box-shadow:0 1px 5px rgba(38,16,28,.45);visibility:hidden}
.b3-m::after{content:"";position:absolute;inset:-6px;border-radius:50%}.b3-m[aria-pressed="true"]{box-shadow:0 0 0 3.5px var(--ink)}.b3-m.base{outline:2px dashed var(--ink);outline-offset:3px}.b3-m.aud{outline:2.5px dashed var(--flag,#b8142c);outline-offset:4px}
.b3-m.on{visibility:visible}.b3-m.far{opacity:.3;pointer-events:none;box-shadow:none}.b3-m:focus-visible{outline:3px solid var(--accent);outline-offset:4px;opacity:1}
.b3-m.bm-spot{border:1.5px solid var(--ink);color:var(--t);font-size:13.5px}.b3-m.bm-spot[aria-pressed="true"]{box-shadow:0 0 0 2.5px #fff,0 0 0 5.5px var(--ink)}.b3-m.bm-spot.far{box-shadow:none;opacity:0}.b3-m.bm-spot.far:focus-visible{opacity:1}
.b3-m.none{width:24px;height:24px;margin:-12px 0 0 -12px}.b3-m.none::after{inset:-10px}
.b3-off .b3-stage{height:150px;cursor:default}.b3-off .b3-ctl{display:none}
.b3-msg{position:absolute;inset:0;display:grid;place-content:center;text-align:center;padding:24px;color:var(--muted);font-size:16px}.b3-dir{position:absolute;top:10px;font-size:14.5px;color:var(--ink);background:rgba(255,255,255,.75);padding:1px 7px;border-radius:4px;pointer-events:none}.b3-dir.l{left:10px}.b3-dir.r{right:10px}
.b3-ctl{display:flex;flex-wrap:wrap;gap:8px 18px;margin:12px 0 0}.b3-ctl>span{display:inline-flex;gap:6px;flex-wrap:wrap}.b3-ctl button{font:600 15px var(--f);min-height:40px;padding:6px 13px;border-radius:6px;border:1.5px solid var(--ink);background:transparent;color:var(--ink);cursor:pointer}.b3-ctl button[aria-pressed="true"]{background:var(--ink);color:#fff}
.b3-cap{margin:12px 0 0;font-size:16px}.b3-cr{margin:6px 0 0;font-size:14.5px;color:var(--muted)}
@media (max-width:700px){.b3-stage{height:430px}.b3-ctl button{min-height:44px}}`;
const GROUP={Skin:['skin'],Ribs:['ribs','cartilage','sternum','girdle','spine'],Lungs:['RUL','RML','RLL','LUL','LLL','airway'],Heart:['heart','aorta','cava','TV','PV','MV']};
const COL={ribs:0xf0e4cf,cartilage:0xdfe3e2,sternum:0xf0e4cf,girdle:0xe9dcc6,spine:0xe6d8c1,RUL:0xe59a98,RML:0xd97f80,RLL:0xce7274,LUL:0xe59a98,LLL:0xce7274,airway:0xbfd3d8,heart:0xa8283a,aorta:0xc23a3f,cava:0x5a6aa8,TV:0xf6e3b8,PV:0xf6e3b8,MV:0xf6e3b8};
const HI=0x1c46d6, VIEW={Front:0,Back:Math.PI,'Left side':Math.PI/2,'Right side':-Math.PI/2}, VALVE={AV:'aortic',PV:'pulmonary',TV:'tricuspid',MV:'mitral'};
let T=null,D=null,R=null,busy=null,M=null,raf=0; const S={key:null,yaw:0,pitch:0,zoom:1,on:null,loc:null};
const wrap=a=>Math.atan2(Math.sin(a),Math.cos(a)), arr=(s,A)=>{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return new A(u.buffer)};
const calm=()=>window.matchMedia&&matchMedia('(prefers-reduced-motion:reduce)').matches;
function css(){if(document.getElementById('b3css'))return;const s=document.createElement('style');s.id='b3css';s.textContent=CSS;document.head.append(s)}

function html({label,marks,places,compact}){css();
  return `<div class="b3"><div class="b3-stage" tabindex="0" role="group" aria-label="${esc(label)}. Drag, or use the arrow keys, to turn the body." data-notip><div class="b3-msg">Loading the 3D body…</div>
    ${marks.map(m=>`<button type="button" class="${places?'bm-spot':'site'} b3-m${m.ring?' '+m.ring:''}" data-${places?'place':'loc'}="${esc(m.loc)}" data-at="${esc(m.at)}" style="--c:${m.color}${m.ink?`;--t:${m.ink}`:''}" aria-pressed="${!!m.sel}" aria-label="${esc(m.title)}" title="${esc(m.title)}">${esc(m.text)}</button>`).join('')}
    <span class="b3-dir l"></span><span class="b3-dir r"></span></div>
    <div class="b3-ctl"><span role="group" aria-label="View">${Object.keys(VIEW).map(v=>`<button type="button" data-view="${v}">${v}</button>`).join('')}${compact?'</span>':`<button type="button" data-zoom="1.25" aria-label="Zoom in">+</button><button type="button" data-zoom=".8" aria-label="Zoom out">−</button></span><span role="group" aria-label="Show">${Object.keys(GROUP).map(g=>`<button type="button" data-layer="${g}" aria-pressed="true">${g}</button>`).join('')}</span>`}</div>
    <p class="b3-cap" aria-live="polite"></p><p class="b3-cr"></p></div>`}

async function load(getJSON){if(T&&D)return;busy=busy||Promise.all([import(LIB),getJSON('data/body3d.json')]).then(([t,d])=>{D=d;build(t);T=t}).catch(e=>{busy=null;throw e});return busy}
function build(t){
  const gl=new t.WebGLRenderer({antialias:true,alpha:true,powerPreference:'low-power'}); gl.setPixelRatio(Math.min(2,window.devicePixelRatio||1)); gl.setClearColor(0,0);
  const scene=new t.Scene(),cam=new t.PerspectiveCamera(22,1,200,5000),parts={}; scene.add(cam,new t.HemisphereLight(0xffffff,0xd9b8b0,1.9)); const key=new t.DirectionalLight(0xffffff,2.1); key.position.set(-450,520,900); cam.add(key);
  // the skin is see-through where it faces the viewer and denser at its edge, so the outline reads and the organs stay visible
  const skin=new t.ShaderMaterial({transparent:true,depthWrite:false,uniforms:{a:{value:new t.Color(0xf3c9b9)},b:{value:new t.Color(0xb9786a)}},vertexShader:'varying vec3 n,v;void main(){vec4 p=modelViewMatrix*vec4(position,1.);n=normalize(normalMatrix*normal);v=normalize(-p.xyz);gl_Position=projectionMatrix*p;}',
    fragmentShader:'varying vec3 n,v;uniform vec3 a,b;void main(){float f=1.-clamp(dot(normalize(n),normalize(v)),0.,1.);float l=.86+.14*normalize(n).y;gl_FragColor=vec4(mix(a,b,smoothstep(.25,1.,f))*l,mix(.20,.92,pow(f,1.7)));\n#include <colorspace_fragment>\n}'});
  for(const [k,p] of Object.entries(D.parts)){const g=new t.BufferGeometry();g.setAttribute('position',new t.BufferAttribute(arr(p.pos,Int16Array),3));g.setAttribute('normal',new t.BufferAttribute(arr(p.nor,Int8Array),3,true));g.setIndex(new t.BufferAttribute(arr(p.idx,Uint16Array),1));
    const m=new t.Mesh(g,k==='skin'?skin:new t.MeshStandardMaterial({color:COL[k],roughness:.62,metalness:0,side:t.DoubleSide})); m.scale.setScalar(D.scale); m.renderOrder=k==='skin'?5:1; parts[k]=m; scene.add(m)}
  const line=new t.Mesh(new t.CylinderGeometry(1.7,1.7,1,10),new t.MeshBasicMaterial({color:HI,depthTest:false,transparent:true})),dot=new t.Mesh(new t.SphereGeometry(6,18,12),new t.MeshBasicMaterial({color:HI,depthTest:false,transparent:true})); line.renderOrder=dot.renderOrder=6; line.visible=dot.visible=false; scene.add(line,dot);
  R={gl,scene,cam,parts,line,dot};
}
const place=b=>D.places[b.dataset.at], target=(b,base)=>{const q=place(b),v=M&&M.valve&&D.valves[b.dataset.at]; if(v){const a=Math.atan2(q.p[0]-v[0],q.p[2]-v[2]);return a-(a<0?-.75:.75)} // valves: about 45 degrees off the line from the valve to the place, so the line shows
  return base+.5*wrap(Math.atan2(q.n[0],q.n[2])-base)};
function draw(){raf=0; if(!M||!M.stage.isConnected)return; const {gl,scene,cam}=R,w=M.stage.clientWidth,h=M.stage.clientHeight; if(!w||!h)return;
  if(M.w!==w||M.h!==h){M.w=w;M.h=h;gl.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix()}
  // the view holds the head and the lower ribs (down to the 10th space when a place lies there), and the shoulders on a narrow screen; zooming moves the centre to the chest
  const top=M.low?-8:19,need=Math.max(M.low?735:640,500*h/w)/S.zoom,dist=need/2/Math.tan(cam.fov*Math.PI/360),cy=S.zoom>1?top-94*Math.min(1,(S.zoom-1)/.5):top,cp=Math.cos(S.pitch);
  cam.position.set(Math.sin(S.yaw)*cp*dist,cy+Math.sin(S.pitch)*dist,Math.cos(S.yaw)*cp*dist); cam.lookAt(0,cy,0); cam.updateMatrixWorld(); gl.render(scene,cam);
  const v=new T.Vector3(),d=new T.Vector3(),n=new T.Vector3(); for(const b of M.marks){const q=place(b); v.set(q.p[0]+q.n[0]*3,q.p[1]+q.n[1]*3,q.p[2]+q.n[2]*3); n.set(...q.n); d.copy(cam.position).sub(v).normalize(); const near=n.dot(d); v.project(cam); b.style.transform=`translate(${((v.x+1)/2*w).toFixed(1)}px,${((1-v.y)/2*h).toFixed(1)}px)`; b.classList.toggle('far',near<-.22); b.classList.add('on')}
  const c=Math.cos(S.yaw),s=Math.sin(S.yaw),[l,r]=Math.abs(c)>=.5?(c>0?["patient's right","patient's left"]:["patient's left","patient's right"]):(s>0?['front','back']:['back','front']); M.dl.textContent=l; M.dr.textContent=r;
  for(const x of M.el.querySelectorAll('[data-view]'))x.setAttribute('aria-pressed',Math.abs(wrap(VIEW[x.dataset.view]-S.yaw))<.12&&Math.abs(S.pitch)<.12)}
const ask=()=>{if(!raf)raf=requestAnimationFrame(draw)};
function turn(yaw,pitch=0){if(!M)return; const y0=S.yaw,p0=S.pitch,dy=wrap(yaw-y0),t0=performance.now(),ms=calm()?0:520,me=M; me.goal=yaw; const step=t=>{if(M!==me||me.goal!==yaw)return;const k=ms?Math.min(1,(t-t0)/ms):1,e=k<.5?2*k*k:1-(2-2*k)**2/2;S.yaw=wrap(y0+dy*e);S.pitch=p0+(pitch-p0)*e;ask();if(k<1)requestAnimationFrame(step)};step(performance.now())}
const BONE=['ribs','cartilage','sternum','girdle'];
function layers(){for(const k of BONE){const m=R.parts[k].material,g=!!M.valve;if(m.transparent!==g){m.transparent=g;m.opacity=g?.42:1;m.depthWrite=!g;m.side=g?T.FrontSide:T.DoubleSide;m.needsUpdate=true}R.parts[k].renderOrder=g?3:1}
  for(const [g,ks] of Object.entries(GROUP))for(const k of ks)R.parts[k].visible=S.on.has(g); for(const x of M.el.querySelectorAll('[data-layer]'))x.setAttribute('aria-pressed',S.on.has(x.dataset.layer))}
function select(b,valve){ // tint the lobe under the place, or join the valve to the place where it is heard
  for(const [k,c] of Object.entries(COL))R.parts[k].material.color.setHex(c); R.line.visible=R.dot.visible=false; const cap=M.el.querySelector('.b3-cap'); if(!b){cap.textContent='';return}
  const q=place(b),at=b.dataset.at;
  if(valve&&D.valves[at]){const a=new T.Vector3(...D.valves[at]),e=new T.Vector3(...q.p),d=e.clone().sub(a); R.line.position.copy(a).addScaledVector(d,.5); R.line.scale.set(1,d.length(),1); R.line.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),d.clone().normalize()); R.dot.position.copy(a); R.line.visible=R.dot.visible=true;
    cap.innerHTML=`Blue: the ${VALVE[at]} valve and the place on the chest where it is listened to, ${Math.round(d.length()/10)} cm apart on this body.`}
  else if(D.lobes[q.under]){R.parts[q.under].material.color.setHex(HI); cap.innerHTML=`Blue: the lobe under this place on this body, the <b>${esc(D.lobes[q.under])}</b>.`}
  else if(q.edge){R.parts[q.edge[0]].material.color.setHex(HI); cap.innerHTML=`Blue: the <b>${esc(D.lobes[q.edge[0]])}</b>. On this body it ends ${Math.round(q.edge[1]/10)} cm above this place; in a deep breath it comes lower.`} else cap.textContent=''}

async function mount(el,o){const stage=el.querySelector('.b3-stage'); if(!stage)return; if(M&&M.ro)M.ro.disconnect(); const me={el,stage,valve:!!o.valve,marks:[...stage.querySelectorAll('.b3-m')],dl:stage.querySelector('.b3-dir.l'),dr:stage.querySelector('.b3-dir.r')}; M=me;
  me.low=me.marks.some(b=>/^X.L$/.test(b.dataset.at));
  try{await load(o.getJSON)}catch(e){stage.querySelector('.b3-msg').textContent='The 3D body needs WebGL and three.js from cdn.jsdelivr.net, which did not load here. The list works without it.';el.classList.add('b3-off');window.__body3d={ok:false,error:e.message};return}
  if(M!==me||!stage.isConnected)return; stage.querySelector('.b3-msg').remove(); stage.prepend(R.gl.domElement); R.gl.domElement.setAttribute('aria-hidden','true'); me.marks=me.marks.filter(b=>{const ok=!!D.places[b.dataset.at];if(!ok)b.remove();return ok});
  const base=o.view==='back'?Math.PI:0,sel=me.marks.find(b=>b.getAttribute('aria-pressed')==='true'),same=S.key===o.key,go=sel?target(sel,base):base;
  if(!same){Object.assign(S,{key:o.key,yaw:go,pitch:0,zoom:1,on:new Set(o.layers||Object.keys(GROUP))})} layers(); select(sel,o.valve); if(same&&sel&&S.loc!==sel.dataset.at)turn(go); S.loc=sel?sel.dataset.at:null;
  el.querySelector('.b3-cr').innerHTML=`3D body: ${esc(D.credit.replace('(c)','©')).replace('CC Attribution-Share Alike 2.1 Japan',`<a href="${esc(D.licenceUrl)}" target="_blank" rel="noopener">CC BY-SA 2.1 Japan</a>`)}. One adult man; the places were computed from his ribs, clavicles and shoulder blades.${o.note?' '+esc(o.note):''}`;
  el.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>turn(VIEW[b.dataset.view])); el.querySelectorAll('[data-zoom]').forEach(b=>b.onclick=()=>{S.zoom=Math.max(1,Math.min(2.4,S.zoom*b.dataset.zoom));ask()});
  el.querySelectorAll('[data-layer]').forEach(b=>b.onclick=()=>{const g=b.dataset.layer;S.on.has(g)?S.on.delete(g):S.on.add(g);layers();ask()});
  me.marks.forEach(b=>b.addEventListener('focus',()=>{if(b.matches(':focus-visible')&&b.classList.contains('far'))turn(target(b,Math.atan2(place(b).n[0],place(b).n[2])))}));
  let p=null; stage.onpointerdown=e=>{if(e.target.closest('.b3-m'))return;p={x:e.clientX,y:e.clientY};me.goal=null;stage.setPointerCapture(e.pointerId);stage.classList.add('drag')};
  stage.onpointermove=e=>{if(!p)return;S.yaw=wrap(S.yaw-(e.clientX-p.x)*.009);if(e.pointerType!=='touch')S.pitch=Math.max(-.6,Math.min(.6,S.pitch+(e.clientY-p.y)*.006));p={x:e.clientX,y:e.clientY};ask()};
  stage.onpointerup=stage.onpointercancel=()=>{p=null;stage.classList.remove('drag')};
  stage.onkeydown=e=>{if(e.target!==stage)return;const k={ArrowLeft:[-.2,0],ArrowRight:[.2,0],ArrowUp:[0,.12],ArrowDown:[0,-.12]}[e.key];if(!k)return;e.preventDefault();me.goal=null;S.yaw=wrap(S.yaw+k[0]);S.pitch=Math.max(-.6,Math.min(.6,S.pitch+k[1]));ask()};
  me.ro=new ResizeObserver(ask); me.ro.observe(stage); draw(); window.__body3d={ok:true,state:S,triangles:R.gl.info.render.triangles,data:D}}
function kill(){if(M&&M.ro)M.ro.disconnect();M=null;if(raf)cancelAnimationFrame(raf);raf=0}
window.Body3D={html,mount,kill,AT};
})();
