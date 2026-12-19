'use strict';
const D = JSON.parse(document.getElementById('experiment-data').textContent);
const $ = id => document.getElementById(id);
const C = {native:'#326c89', disabled:'#8b8477', sal_l1:'#b75f34', sal_adc:'#83669b', feature:'#397e67', full:'#173a39', disabled_repeat:'#b8af9d', free_0001:'#c3975a', free_001:'#287367'};
const N = {native:'Native Splatfacto', disabled:'Guidance disabled', sal_l1:'Saliency L1 only', sal_adc:'Saliency densification only', feature:'VGGT feature loss only', full:'Full FSGR', disabled_repeat:'Zero-weight control B', free_0001:'Empty-space weight 0.0001', free_001:'Empty-space weight 0.001', l1_l025:'L1 weight 0.25', l1_l05:'L1 weight 0.5', adc_l025:'Densification weight 0.25', adc_l1:'Densification weight 1', feature_b1e6:'Feature weight 0.000001', feature_b1e5:'Feature weight 0.00001', feature_b1e4:'Feature weight 0.0001'};
const T = {reconstruction:'Recreation', heldout:'Held out'};
const esc = s => String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const f = (n,d=4) => Number.isFinite(n)?n.toFixed(d):'—';
const num = n => Number.isFinite(n)?n.toLocaleString('en-US'):'—';
const metric = (r,key='dreamsim') => r?.aggregate?.[key];
const perView = (r,stem) => r.per_image?.find(i=>i.image_stem===stem)?.dreamsim;
const title = (text,x,y,size=14,anchor='start',color='#173a39') => `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" fill="${color}">${esc(text)}</text>`;
function svgWrap(content,width,height,label){return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(label)}"><title>${esc(label)}</title>${content}</svg>`;}
function table(id, headers, rows){
 $(id).innerHTML=`<table><thead><tr>${headers.map(h=>`<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map((v,i)=>i===0?`<th scope="row">${esc(v)}</th>`:`<td class="${typeof v==='number'?'num':''}">${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}
function bars(id,entries,options={}){
 const W=900,L=272,R=90,top=31,rowH=45,bottom=45,H=top+entries.length*rowH+bottom;
 const max=options.max||Math.max(...entries.map(e=>e.value))*1.15;
 const width=W-L-R, fmt=options.tickFormat||(v=>f(v,2));
 let s='';
 for(let i=0;i<=4;i++){const x=L+width*i/4;s+=`<path d="M${x} ${top-6}V${H-bottom+3}" stroke="#dde1d6"/>`+title(fmt(max*i/4),x,H-17,12,'middle','#657471');}
 entries.forEach((e,i)=>{
  const y=top+i*rowH,w=Math.max(0,e.value/max*width);
  s+=title(e.label,L-15,y+22,13,'end');
  s+=`<rect x="${L}" y="${y+3}" width="${w}" height="29" rx="3" fill="${e.color||'#287367'}"><title>${esc(e.label)}: ${esc(e.display||f(e.value,6))}</title></rect>`;
  s+=title(e.display||f(e.value),L+w+9,y+23,13);
 });
 if(options.reference!==undefined){const x=L+width*options.reference/max;s+=`<path d="M${x} ${top-15}V${H-bottom+3}" stroke="#b75f34" stroke-width="2" stroke-dasharray="6 5"/>`+title(options.referenceLabel||'Reference',x-5,13,11,'end','#b75f34');}
 $(id).innerHTML=svgWrap(s,W,H,options.label||'Recorded validation results; exact values are also available in the accompanying table.');
}
function segmented(id,initial,change){
 const root=$(id);let value=initial;
 root.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{value=b.dataset.value;root.querySelectorAll('button').forEach(x=>{const active=x===b;x.classList.toggle('active',active);x.setAttribute('aria-pressed',String(active));});change(value);}));
 change(value);
}
function photo(row,stem,label,reference=false){
 const paths=row?.images?.[stem];if(!paths)return '';
 const path=reference?paths.gt:paths.pred;
 return `<figure class="photo-card"><a href="${esc(path)}" target="_blank" rel="noopener"><img src="${esc(path)}" loading="lazy" width="1008" height="756" alt="${esc(label)} — ${esc(T[row.protocol])}, seed ${row.seed}, ${esc(stem)}"></a><figcaption><strong>${esc(label)}</strong><span class="photo-score">${reference?'Real reference photograph':`DreamSim ${f(perView(row,stem))} · ${esc(T[row.protocol])}`}</span></figcaption></figure>`;
}
function compare(id,row,stem,label){
 const p=row.images[stem],name=id+'-slider';
 $(id).innerHTML=`<div class="compare-stage"><img src="${p.pred}" alt="${esc(label)} prediction, ${esc(stem)}"><img class="ref-layer" src="${p.gt}" alt="Reference photograph, ${esc(stem)}"><div class="divider"></div><span class="image-label ref-label">REFERENCE</span><span class="image-label pred-label">PREDICTION</span></div><label class="sr-only" for="${name}">Reference/prediction divider for ${esc(label)}</label><input id="${name}" type="range" min="0" max="100" value="50" aria-label="Reference/prediction divider for ${esc(label)}"><div class="links"><a href="${p.gt}" target="_blank" rel="noopener">Open reference ↗</a><a href="${p.pred}" target="_blank" rel="noopener">Open prediction ↗</a></div>`;
 const root=$(id),slider=$(name),stage=root.querySelector('.compare-stage');
 function move(value){slider.value=Math.round(Math.max(0,Math.min(100,value)));root.querySelector('.ref-layer').style.clipPath=`inset(0 ${100-slider.value}% 0 0)`;root.querySelector('.divider').style.left=slider.value+'%';}
 slider.addEventListener('input',()=>move(+slider.value));
 function atPointer(e){const box=stage.getBoundingClientRect();move((e.clientX-box.left)/box.width*100);}
 stage.addEventListener('pointerdown',e=>{stage.setPointerCapture(e.pointerId);stage.dataset.dragging='true';atPointer(e);});
 stage.addEventListener('pointermove',e=>{if(stage.dataset.dragging==='true')atPointer(e);});
 stage.addEventListener('pointerup',()=>{stage.dataset.dragging='false';});
 stage.addEventListener('pointercancel',()=>{stage.dataset.dragging='false';});
}

// Deterministic conceptual drawings, not generated reconstructions or measured data.
function seeded(n){let s=n>>>0;return()=>{s=(1664525*s+1013904223)>>>0;return s/4294967296;};}
function sceneColor(x,y){
 if(y<.32)return '#c3d1ce';if(y>.73)return '#a8a497';
 if(x<.10||x>.90)return '#70835b';
 if(y<.48&&x>.14&&x<.87)return '#d8d7bf';
 if(y<.67&&x>.14&&x<.87){if(Math.abs((x-.14)% .09)<.013)return '#e7e4d1';return '#385e5c';}
 if(y<.73)return '#a1a77b';return '#9d9d91';
}
function splatDrawing(id,detail=45,style='flat'){
 const el=$(id),view=el.getAttribute('viewBox').split(' ').map(Number),W=view[2],H=view[3],rng=seeded(709),cols=6+Math.round(detail/3),rows=Math.round(cols*.62),sx=W/(cols+2),sy=(H-35)/(rows+1);
 let s=`<rect width="${W}" height="${H}" rx="8" fill="#e6e7dc"/>`;
 for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
  let px=(x+1.3+(rng()-.5)*.30)*sx,py=(y+1+(rng()-.5)*.30)*sy;
  if(style==='cloud'){px+=(y/rows-.5)*18;py+=(x/cols-.5)*14;}
  s+=`<ellipse cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" rx="${(sx*(.69+rng()*.3)).toFixed(2)}" ry="${(sy*(.50+rng()*.28)).toFixed(2)}" fill="${sceneColor(x/cols,y/rows)}" opacity="${(.52+rng()*.26).toFixed(2)}" transform="rotate(${(rng()*30-15).toFixed(2)} ${px} ${py})"/>`;
 }
 s+=title('Illustration · soft, overlapping primitives',W/2,H-10,10,'middle','#657471');el.innerHTML=s;
}
splatDrawing('heroCloud',64,'cloud');splatDrawing('blobCard',42);splatDrawing('detailDemo',45);
$('detail').addEventListener('input',e=>{$('detailValue').textContent=e.target.value;splatDrawing('detailDemo',+e.target.value);});
const hero=D.baselines.find(r=>r.seed===44&&r.protocol==='reconstruction'&&r.arm==='native');
$('heroPhoto').src=hero.images.image_000061.gt;
const when=new Date(D.built_utc);$('builtTime').dateTime=D.built_utc;$('builtTime').textContent=when.toLocaleString(undefined,{year:'numeric',month:'short',day:'numeric',hour:'2-digit',minute:'2-digit',timeZoneName:'short'});$('footerDate').textContent=when.toLocaleDateString();$('jobStatus').textContent=D.job_status;

const methodCopy={
 weight:{tag:'CHANGE THE IMAGE PENALTY',title:'Give some pixels a louder voice.',text:'Ordinary L1 measures the absolute difference between corresponding pixels. Saliency-weighted L1 multiplies those errors by a map from the frozen guide, so some regions matter more to the update. It changes the training objective, not the camera poses.',caution:'If the map emphasizes the wrong areas, the model may spend effort there while other detail gets worse. A guide’s feature magnitude is only a heuristic for useful importance.'},
 density:{tag:'CHANGE WHERE CAPACITY GROWS',title:'Spend more shapes where the guide points.',text:'Native Splatfacto already splits or duplicates shapes during training. Saliency-steered densification changes the growth threshold according to the guide map. This can allocate extra detail to selected visible regions without adding a feature-matching loss.',caution:'Extra shapes can also describe an artifact or an uncertain region. We report Gaussian counts because an increase in model size is not itself an improvement.'},
 feature:{tag:'ADD A FEATURE-MATCHING OBJECTIVE',title:'Ask the rendering to resemble the reference in feature space.',text:'The frozen VGGT model extracts numerical features from the rendered picture. An auxiliary loss compares them with the reference features. The feature weight β controls how strongly this objective contributes alongside the ordinary image loss.',caution:'A small-looking loss value can still produce a strong gradient. The original β = 0.1 runs encountered rapid population growth; smaller weights are being screened.'}
};
function drawGuide(method){
 const x=methodCopy[method];$('methodTag').textContent=x.tag;$('methodTitle').textContent=x.title;$('methodText').textContent=x.text;$('methodCaution').textContent=x.caution;
 let s='<rect width="560" height="310" rx="8" fill="#edf0e5"/>';
 if(method==='feature'){
  for(let k=0;k<2;k++){const ox=34+k*285;s+=`<rect x="${ox}" y="40" width="210" height="116" fill="#cbd6ca" rx="5"/><path d="M${ox+15} 126V85h180v41" fill="#d3d0b7"/><rect x="${ox+22}" y="104" width="165" height="32" fill="#587269"/>`+title(k?'Rendered picture':'Reference photo',ox+105,27,12,'middle');
   for(let i=0;i<7;i++)s+=`<rect x="${ox+7+i*28}" y="190" width="19" height="30" rx="3" fill="${i%3===0?'#b75f34':i%2?'#73988b':'#a8bd9f'}" opacity="${k&&i===4?.4:1}"/>`;
   s+=title('Visual features',ox+105,242,11,'middle','#657471');}
  s+='<path d="M253 203h45m-8-7 8 7-8 7" stroke="#b75f34" stroke-width="2" fill="none"/>'+title('Penalize a feature mismatch',280,280,14,'middle');
 }else{
  s+='<path d="M50 211V91h460v120" fill="#d8d4bd" stroke="#bfc7b7"/><path d="M63 137h433v72H63Z" fill="#57736a"/><path d="M63 209h433" stroke="#a6b398" stroke-width="6"/>';
  for(let i=0;i<8;i++)s+=`<path d="M${82+i*54} 136v73" stroke="#d4d9c6" stroke-width="5"/>`;
  if(method==='weight'){
   const vals=[.15,.2,.7,.9,.85,.4,.18,.15];vals.forEach((v,i)=>{s+=`<rect x="${64+i*54}" y="109" width="52" height="99" fill="#d49b5b" opacity="${v*.70}"/>`;});
   s+=title('Smaller image-error weight',120,254,12,'middle','#657471')+title('Larger image-error weight',360,254,12,'middle','#b75f34');
  }else{
   const rng=seeded(20);for(let i=0;i<53;i++){const dense=i>24,cx=dense?240+rng()*130:65+rng()*430,cy=112+rng()*93;s+=`<circle cx="${cx}" cy="${cy}" r="${dense?3.4:6}" fill="${dense?'#b75f34':'#bad0bb'}" opacity=".8"/>`;}
   s+='<rect x="228" y="105" width="155" height="108" rx="5" stroke="#b75f34" stroke-dasharray="5 4" fill="none" stroke-width="2"/>'+title('More, smaller shapes in a selected region',280,253,13,'middle');
  }
 }
 s+=title('Concept diagram · not a measured guide map',280,301,10,'middle','#657471');$('guideDemo').innerHTML=s;
}
document.querySelectorAll('.method-button').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('.method-button').forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',String(x===b));});drawGuide(b.dataset.method);}));drawGuide('weight');

segmented('protocolSwitch','reconstruction',p=>{
 const observed=p==='reconstruction';$('protocolTitle').textContent=observed?'Task A: recreate pictures the model has seen.':'Task B: predict pictures the model has not seen.';
 $('protocolText').textContent=observed?'All 100 images are training inputs. We then render the designated validation views. This measures how well the learned scene can reproduce observed pictures.':'Only the 85 context images are training inputs. The 5 validation and 10 reporting images are kept out of both student and teacher. This tests missing-view prediction.';
 $('poolViz').innerHTML=Array.from({length:100},(_,i)=>`<span class="${i<85?'context':i<90?'validation':'reporting'} ${!observed&&i>=85?'excluded':''}" title="${i<85?'Context image':i<90?'Validation-designated image':'Reporting image'} · ${observed||i<85?'included in training':'excluded from student and teacher'}"></span>`).join('');
 $('studentBox').innerHTML=observed?'Train on <strong>100 photos</strong><br><small>85 context + all 15 targets<br>Teacher input pool includes the targets</small>':'Train on <strong>85 photos</strong><br><small>Context images only<br>Teacher input pool also excludes targets</small>';
 $('taskAnswer').textContent=observed?'Question answered: can the scene recreate an observed view? This is intentional fitting, not independent held-out validation.':'Question answered: can the scene predict a held-out view? The target photographs were not used for student or teacher training.';
});
let avg='';[.08,.10,.09,.11,.62].forEach((v,i)=>{const x=35+i*91;avg+=`<rect x="${x}" y="${150-v*170}" width="46" height="${v*170}" rx="4" fill="${i===4?'#b75f34':'#759d88'}"/>`+title('View '+(i+1),x+23,177,11,'middle');});avg+=title('One severely corrupted view can dominate the mean.',250,204,11,'middle','#657471');$('averageDemo').innerHTML=avg;

function metricsRows(rows,extra=false){return rows.map(r=>[`${r.seed} · ${T[r.protocol]} · ${N[r.arm]||r.arm}`,r.status, f(metric(r)),f(metric(r,'psnr'),2),f(metric(r,'ssim')),f(metric(r,'lpips')),num(r.count),...(extra?[r.updates??'—',Number.isFinite(r.seconds)?f(r.seconds/60,1)+' min':'—']:[])]);}
function heatmap(rows){
 const W=900,H=365,L=272,top=50,cw=105,rh=45,stems=rows[0].per_image.map(i=>i.image_stem);
 let s=title('Reference view →',L-16,27,12,'end','#657471');
 stems.forEach((stem,j)=>{s+=title(stem.slice(-3),L+j*cw+cw/2,27,13,'middle');});
 rows.forEach((r,i)=>{
  s+=title(`Seed ${r.seed} · ${r.arm==='native'?'native':'guidance disabled'}`,L-16,top+i*rh+25,13,'end');
  stems.forEach((stem,j)=>{const v=perView(r,stem),t=Math.max(0,Math.min(1,v)),rgb=[234,237,220].map((a,k)=>Math.round(a+([158,62,28][k]-a)*t));
   s+=`<rect x="${L+j*cw+2}" y="${top+i*rh}" width="${cw-5}" height="${rh-5}" rx="4" fill="rgb(${rgb.join(',')})"><title>${esc(stem)}, seed${r.seed}, ${esc(N[r.arm])}: ${f(v,6)}</title></rect>`+title(f(v,3),L+j*cw+cw/2,top+i*rh+25,13,'middle',v>.65?'#fffefa':'#173a39');
  });
 });
 s+=title('Every one of the five validation-designated views is retained.',L,351,11,'start','#657471');
 $('viewHeatmap').innerHTML=svgWrap(s,W,H,'Per-view DreamSim for six baseline runs. Every scored validation image is included; lower is better.');
}
segmented('baselineProtocol','reconstruction',p=>{
 const rows=D.baselines.filter(r=>r.protocol===p).sort((a,b)=>a.seed-b.seed||(['native','disabled'].indexOf(a.arm)-['native','disabled'].indexOf(b.arm)));
 bars('baselineChart',rows.map(r=>({label:`Seed ${r.seed} · ${r.arm==='native'?'native':'guidance disabled'}`,value:metric(r),color:C[r.arm]})),{max:.40,label:`Baseline repeats: mean DreamSim, ${T[p]}, seeds42,43,44. Lower is better.`});
 $('baselineFinding').innerHTML=p==='reconstruction'?'<strong>The ordering reverses.</strong> Native is better at seed 42; guidance-disabled is better at seeds 43 and 44. Those two new native runs both fail badly on image 061. Neither arm has active FSGR guidance.':'<strong>Guidance-disabled has the lower mean in all three seeds.</strong> The gap is much larger in seeds 43 and 44. Because guidance is off in both controls, this is not evidence for a proposed FSGR ingredient.';
 table('baselineTable',['Seed / task / arm','Status','DreamSim ↓','PSNR ↑','SSIM ↑','LPIPS ↓','Gaussians'],metricsRows(rows));
 heatmap(rows);
});
function baselineImages(){
 const protocol=$('baselineImageProtocol').value,seed=+$('baselineImageSeed').value,stem=$('baselineImageView').value;
 const rows=['native','disabled'].map(arm=>D.baselines.find(r=>r.protocol===protocol&&r.seed===seed&&r.arm===arm));
 compare('nativeCompare',rows[0],stem,'Native Splatfacto');compare('disabledCompare',rows[1],stem,'Guidance disabled');
 $('nativeImageScore').textContent='DreamSim '+f(perView(rows[0],stem));$('disabledImageScore').textContent='DreamSim '+f(perView(rows[1],stem));
 $('baselineImageNote').textContent=protocol==='reconstruction'&&seed===44&&stem==='image_000061'?'In this observed training view, native collapses into broad blur while guidance-disabled preserves the facade, parking lines and car. This large difference contributes strongly to the average; it is not a feature-guidance gain.':`${T[protocol]}, seed ${seed}, ${stem}. ${protocol==='reconstruction'?'This target is included in training.':'This target is excluded from both student and teacher.'} Inspect the image as well as the score; these are separate trained trajectories.`;
}
['baselineImageProtocol','baselineImageSeed','baselineImageView'].forEach(id=>$(id).addEventListener('change',baselineImages));baselineImages();

let componentProtocol='reconstruction';
function statusBox(r){
 const state=r.status==='complete'?`Complete · ${num(r.updates)} updates`:r.status==='resource_failure'?'Resource stop · no 30k score':'No completed endpoint in this snapshot';
 return `<div class="status-item"><strong>${esc(N[r.arm])}</strong><span class="status ${r.status==='complete'?'complete':''}">${esc(state)}</span>${r.status==='resource_failure'?'Requested more than 5M Gaussians at update '+num(r.failure?.statistics?.resource_trigger?.step)+'.':r.status==='complete'?'DreamSim '+f(metric(r)):'Check recorded job states for execution status.'}</div>`;
}
function componentGallery(){const stem=$('componentView').value,rows=D.components.filter(r=>r.protocol===componentProtocol&&r.status==='complete');$('componentGallery').innerHTML=photo(rows[0],stem,'Reference photograph',true)+rows.map(r=>photo(r,stem,N[r.arm])).join('');}
segmented('componentProtocol',componentProtocol,p=>{
 componentProtocol=p;const rows=D.components.filter(r=>r.protocol===p);
 bars('componentChart',rows.filter(r=>r.status==='complete').map(r=>({label:N[r.arm],value:metric(r),color:C[r.arm]})),{max:.42,label:`Original FSGR component ablations at30k updates, ${T[p]}, t02 seed42, mean DreamSim lower is better.`});
 $('componentStatus').innerHTML=rows.filter(r=>['feature','full'].includes(r.arm)).map(statusBox).join('');
 $('componentFinding').textContent=p==='reconstruction'?'Native has the best mean in this seed. Saliency L1 is slightly better than disabled but much worse than native. Guided densification is worse than both. The native/disabled reversal in later seeds prevents a simple causal reading of these single-seed differences.':'Native and disabled are close in this seed. Saliency L1 and guided densification both worsen mean DreamSim. Guided densification ends with about 2.23M Gaussians versus 1.27M for native—more shapes, worse score.';
 table('componentTable',['Seed / task / arm','Status','DreamSim ↓','PSNR ↑','SSIM ↑','LPIPS ↓','Gaussians','Updates','Training time'],metricsRows(rows,true));componentGallery();
});$('componentView').addEventListener('change',componentGallery);
bars('screenChart',D.screens.filter(r=>r.status==='complete').map(r=>({label:N[r.arm],value:metric(r),color:C[r.arm]||(r.arm.startsWith('adc')?C.sal_adc:r.arm.startsWith('l1')?C.sal_l1:C.feature)})),{max:.45,label:'Short3k held-out tuning screen, mean DreamSim lower is better. Incomplete feature runs do not receive a score.'});
$('featureScreenStatus').innerHTML=D.screens.filter(r=>r.arm.startsWith('feature')).map(statusBox).join('');
table('screenTable',['Seed / task / arm','Status','DreamSim ↓','PSNR ↑','SSIM ↑','LPIPS ↓','Gaussians','Updates','Training time'],metricsRows(D.screens,true));

let budgetProtocol='reconstruction';
function budgetGallery(){
 const stem=$('budgetView').value,rows=D.budgets.filter(r=>r.protocol===budgetProtocol).sort((a,b)=>b.budget-a.budget);
 $('budgetGallery').innerHTML=photo(rows[0],stem,'Reference photograph',true)+rows.map(r=>photo(r,stem,`${r.budget}% context · ${r.training_count} total training images`)).join('');
}
function budgets(){
 const rows=D.budgets.filter(r=>r.protocol===budgetProtocol).sort((a,b)=>b.budget-a.budget),key=$('budgetMetric').value;
 const labels={dreamsim:'DreamSim ↓',psnr:'PSNR ↑',ssim:'SSIM ↑',lpips:'LPIPS ↓'},max={dreamsim:.4,psnr:35,ssim:1,lpips:.7};
 $('budgetDirection').textContent=`${labels[key]} · t02 seed42 · native Splatfacto · 30k updates`;
 bars('budgetChart',rows.map(r=>({label:`${r.budget}% context · ${r.training_count} training images`,value:metric(r,key),display:f(metric(r,key),key==='psnr'?2:4),color:budgetProtocol==='reconstruction'?'#287367':'#83669b'})),{max:max[key],tickFormat:v=>f(v,key==='psnr'?0:2),label:`Native Splatfacto context budgets, ${T[budgetProtocol]}, ${labels[key]}. All targets and updates fixed.`});
 $('budgetCounts').innerHTML=rows.map(r=>`<div class="count-card"><b>${r.budget}% context pool</b><strong>${r.training_count} photos</strong><span>${r.context_count} context${budgetProtocol==='reconstruction'?' + 15 fixed targets':' · targets excluded'}</span></div>`).join('');
 $('budgetFinding').innerHTML=budgetProtocol==='reconstruction'?'<strong>Recreation improves as context shrinks in this pilot.</strong> DreamSim changes 0.0624 → 0.0296 → 0.0257. The target photos remain in training and receive more updates per image. This is a native baseline result, not a demonstrated FSGR advantage.':'<strong>Held-out performance is nonmonotonic.</strong> DreamSim changes 0.2934 → 0.2795 → 0.3441. Half the context slightly improves the mean; a quarter worsens it. This one-seed result does not establish a general law about image budgets.';
 table('budgetTable',['Context pool','Context images','Total training images','DreamSim ↓','PSNR ↑','SSIM ↑','LPIPS ↓','Gaussians'],rows.map(r=>[r.budget+'%',r.context_count,r.training_count,f(metric(r)),f(metric(r,'psnr'),2),f(metric(r,'ssim')),f(metric(r,'lpips')),num(r.count)]));budgetGallery();
}
segmented('budgetProtocol',budgetProtocol,p=>{budgetProtocol=p;budgets();});$('budgetMetric').addEventListener('change',budgets);$('budgetView').addEventListener('change',budgetGallery);
bars('exposureChart',[{label:'100 training photos',value:300,display:'300 updates / image',color:'#9bb09a'},{label:'58 training photos',value:30000/58,display:'≈517 updates / image',color:'#659b80'},{label:'37 training photos',value:30000/37,display:'≈811 updates / image',color:'#287367'}],{max:1100,tickFormat:v=>Math.round(v).toString(),label:'Recreation average training exposure at30k updates:300,517,811 updates per image. This is not a measured causal effect.'});

function paired(){
 const p=$('pairedProtocol').value,seed=+$('pairedSeed').value,rows=D.paired.filter(r=>r.protocol===p&&r.seed===seed);
 const label=a=>a==='disabled'?'Zero-weight control A':N[a];
 bars('pairedChart',rows.map(r=>({label:label(r.arm),value:metric(r),color:C[r.arm]})),{max:.35,label:`Shared-prefix empty-space branches, ${T[p]}, seed${seed}, mean DreamSim lower is better.`});
 const a=rows.find(r=>r.arm==='disabled'),b=rows.find(r=>r.arm==='disabled_repeat'),guided=rows.find(r=>r.arm==='free_001'),g=metric(guided),best=Math.min(metric(a),metric(b));
 const txt=g<best?`Weight 0.001 has a lower mean than both zero-weight repeats in this case (${f(g)} versus ${f(metric(a))} / ${f(metric(b))}).`:`Weight 0.001 does not beat both zero-weight repeats (${f(g)} versus ${f(metric(a))} / ${f(metric(b))}).`;
 $('pairedFinding').textContent=txt+' Across both seeds, weight 0.001 improves recreation means; held-out interpretation depends on seed and control repeat. No setting passes all original paired per-view checks.';
 const stem='image_000061';$('pairedGallery').innerHTML=photo(a,stem,'Reference photograph',true)+[a,b,guided].map(r=>{const paths=r.images[stem];return `<figure class="photo-card"><a href="${paths.pred}" target="_blank" rel="noopener"><img src="${paths.pred}" loading="lazy" width="1008" height="756" alt="${esc(label(r.arm))}, shared-prefix ${esc(T[p])}, seed${seed}, image061"></a><figcaption><strong>${esc(label(r.arm))}</strong><span class="photo-score">Case mean DreamSim ${f(metric(r))}<br>Caption score is the five-view mean, not this image’s score.</span></figcaption></figure>`;}).join('');
}
['pairedProtocol','pairedSeed'].forEach(id=>$(id).addEventListener('change',paired));paired();
table('pairedTable',['Seed / task / arm','DreamSim ↓','PSNR ↑','SSIM ↑','LPIPS ↓','Gaussians'],D.paired.map(r=>[`${r.seed} · ${T[r.protocol]} · ${r.arm==='disabled'?'Zero-weight A':r.arm==='disabled_repeat'?'Zero-weight B':N[r.arm]}`,f(metric(r)),f(metric(r,'psnr'),2),f(metric(r,'ssim')),f(metric(r,'lpips')),num(r.count)]));
const skipHist=['Shared-state empty-space validation study','Canonical original-component full-training discovery'];
$('historicalTables').innerHTML=D.historical_tables.filter(x=>!skipHist.includes(x.title)).map(x=>`<details><summary>${esc(x.title)}</summary><div class="table-scroll"><table><thead><tr>${x.headers.map(h=>`<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${x.rows.map(r=>`<tr>${r.map((v,i)=>i===0?`<th scope="row">${esc(v)}</th>`:`<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div></details>`).join('');
const resources=D.components.filter(r=>r.arm==='feature'&&r.status==='resource_failure');
bars('resourceChart',resources.map(r=>({label:`${T[r.protocol]} · update 3,200`,value:r.failure.statistics.resource_trigger.requested,display:f(r.failure.statistics.resource_trigger.requested/1e6,2)+'M requested',color:r.protocol==='reconstruction'?'#287367':'#83669b'})),{max:6500000,tickFormat:v=>f(v/1e6,1)+'M',reference:5000000,referenceLabel:'Shared 5M resource limit',label:'Feature-only original beta0.1 requested5.88M/5.27M Gaussians atstep3200, exceeding the shared5M stop. These are resource failures, not final quality results.'});

const navLinks=[...document.querySelectorAll('.sidebar nav a')];
const observer=new IntersectionObserver(entries=>{
 const visible=entries.filter(e=>e.isIntersecting).sort((a,b)=>a.boundingClientRect.top-b.boundingClientRect.top);
 if(visible.length){const id=visible[0].target.id;navLinks.forEach(a=>{const active=a.hash==='#'+id;a.classList.toggle('active',active);if(active)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current');});}
},{rootMargin:'-8% 0px -65% 0px',threshold:0});
document.querySelectorAll('main>.section').forEach(s=>observer.observe(s));
function readingProgress(){const max=document.documentElement.scrollHeight-innerHeight;$('progress').style.width=(max>0?scrollY/max*100:0)+'%';}
addEventListener('scroll',readingProgress,{passive:true});readingProgress();
window.PAPER2_READY=true;
