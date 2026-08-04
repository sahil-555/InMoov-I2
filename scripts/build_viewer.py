"""Build viewer/index.html with the hand spec inlined, so it opens by double-click
(no server, no CORS). Uses the same handspec source as the sim via dump_hand_json.
    python scripts/build_viewer.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dump_hand_json import build as build_spec  # noqa: E402

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>InMoov i2 — Assembled Hand</title>
<style>
  body{margin:0;font-family:system-ui,Segoe UI,sans-serif;background:#0b0d12;color:#cdd2dc;overflow:hidden}
  #ui{position:fixed;top:0;left:0;padding:12px 14px;background:rgba(10,12,18,.78);
      max-height:100vh;overflow:auto;font-size:12px;backdrop-filter:blur(4px);border-right:1px solid #1d2330}
  h3{margin:0 0 8px;font-size:13px;letter-spacing:.04em}
  .muted{color:#7a8294;font-size:11px;margin-bottom:8px}
  .row{margin:5px 0;display:flex;align-items:center;gap:8px}
  .row span{display:inline-block;width:52px;color:#9aa3b4}
  input[type=range]{width:150px}
  button{background:#1c2636;color:#cdd2dc;border:1px solid #2c3a52;border-radius:6px;padding:5px 9px;margin:3px 3px 3px 0;cursor:pointer;font-size:12px}
  button:hover{background:#26354c}
  canvas{display:block}
</style>
<script type="importmap">
{"imports":{
  "three":"https://unpkg.com/three@0.160.0/build/three.module.js",
  "three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"
}}
</script>
</head>
<body>
<div id="ui"></div>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const HAND = __HAND_JSON__;
const S = 10;                       // metres -> scene units
const RAD = [0.006,0.005,0.004];

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0d12);
const cam = new THREE.PerspectiveCamera(45, innerWidth/innerHeight, 0.01, 100);
cam.position.set(1.4,1.1,1.7);
const rnd = new THREE.WebGLRenderer({antialias:true});
rnd.setSize(innerWidth,innerHeight);
document.body.appendChild(rnd.domElement);
const ctr = new OrbitControls(cam, rnd.domElement);
ctr.target.set(0,0.4,0); ctr.update();
scene.add(new THREE.HemisphereLight(0xffffff,0x202838,1.05));
const dl = new THREE.DirectionalLight(0xffffff,0.7); dl.position.set(2,3,2); scene.add(dl);
const mat = c => new THREE.MeshStandardMaterial({color:c,metalness:0.15,roughness:0.65});

function box(half,center,color){
  const g = new THREE.BoxGeometry(half[0]*2*S,half[1]*2*S,half[2]*2*S);
  const m = new THREE.Mesh(g,mat(color));
  m.position.set(center[0]*S,center[1]*S,center[2]*S);
  return m;
}
function cyl(len,r,color){
  const g = new THREE.CylinderGeometry(r*S,r*S,len*S,14);
  g.translate(0,len*S/2,0);
  return new THREE.Mesh(g,mat(color));
}

const root = new THREE.Group(); scene.add(root);
root.add(box(HAND.forearm_half,HAND.forearm_center,0x8a909c));
const palm = new THREE.Group(); root.add(palm);   // wrist pivot at origin
palm.add(box(HAND.palm_half,HAND.palm_center,0x9aa1ae));

const fingers = [];
for(const f of HAND.fingers){
  const fg = new THREE.Group();
  fg.position.set(f.base[0]*S,f.base[1]*S,f.base[2]*S);
  fg.rotation.z = f.yaw;
  palm.add(fg);
  let parent = fg; const pivots = [];
  f.links.forEach((L,i)=>{
    const piv = new THREE.Group();
    if(i>0) piv.position.y = f.links[i-1]*S;
    parent.add(piv);
    piv.add(cyl(L, RAD[Math.min(i,2)], 0xc9ccd6));
    pivots.push(piv); parent = piv;
  });
  const tip = new THREE.Mesh(new THREE.SphereGeometry(0.005*S,10,10),mat(0xff5a5a));
  tip.position.y = f.links[f.links.length-1]*S; parent.add(tip);
  fingers.push({name:f.name, pivots, limits:f.joint_limits});
}

function setCurl(f,t){ f.pivots.forEach((p,i)=>{const[lo,hi]=f.limits[i]; p.rotation.x = -(lo+t*(hi-lo));}); }
function setWrist(a){ palm.rotation.x = a; }

// ---- UI ----
const ui = document.getElementById('ui');
ui.innerHTML = '<h3>InMoov i2 — Assembled Hand</h3>'+
  '<div class="muted">Generated from handspec.py — same source as the MuJoCo model. Drag to orbit.</div>';
function slider(label,min,max,val,step,on){
  const row=document.createElement('div'); row.className='row';
  const s=document.createElement('span'); s.textContent=label; row.appendChild(s);
  const r=document.createElement('input'); r.type='range'; r.min=min; r.max=max; r.step=step; r.value=val;
  r.oninput=()=>on(parseFloat(r.value)); row.appendChild(r); ui.appendChild(row); return r;
}
const fSliders=[];
const close=slider('CLOSE',0,1,0,0.01,v=>{fingers.forEach(f=>setCurl(f,v)); fSliders.forEach(s=>s.value=v);});
const [wlo,whi]=HAND.wrist_range;
const wSlider=slider('wrist',wlo,whi,0,0.01,setWrist);
fingers.forEach(f=>fSliders.push(slider(f.name,0,1,0,0.01,v=>setCurl(f,v))));

const brow=document.createElement('div');
function btn(label,fn){const b=document.createElement('button');b.textContent=label;b.onclick=fn;brow.appendChild(b);}
btn('Open',()=>{fingers.forEach(f=>setCurl(f,0));fSliders.forEach(s=>s.value=0);close.value=0;wSlider.value=0;setWrist(0);});
btn('Fist',()=>{fingers.forEach(f=>setCurl(f,1));fSliders.forEach(s=>s.value=1);close.value=1;});
btn('Pinch',()=>{['thumb','index'].forEach(n=>{const f=fingers.find(x=>x.name===n);setCurl(f,0.7);const i=fingers.indexOf(f);fSliders[i].value=0.7;});});
btn('Export pose',()=>{
  const js={wrist:parseFloat(wSlider.value),fingers:{}};
  fingers.forEach((f,i)=>{const t=parseFloat(fSliders[i].value);js.fingers[f.name]=f.limits.map(([lo,hi])=>lo+t*(hi-lo));});
  const blob=new Blob([JSON.stringify(js,null,2)],{type:'application/json'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='pose.json';a.click();
});
ui.appendChild(brow);

addEventListener('resize',()=>{cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();rnd.setSize(innerWidth,innerHeight);});
(function loop(){requestAnimationFrame(loop);ctr.update();rnd.render(scene,cam);})();
</script>
</body>
</html>
"""


def main() -> None:
    spec = build_spec()
    html = TEMPLATE.replace("__HAND_JSON__", json.dumps(spec))
    out = ROOT / "viewer" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes) — open it in a browser")


if __name__ == "__main__":
    main()
