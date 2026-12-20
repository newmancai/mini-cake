// H200 refit. Only forced-schedule calibration records from run A enter this file.
// All configuration comparisons use out-of-fold predictions, grouped by (G,T,D).
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),assert=require("node:assert/strict");
const root=path.join(__dirname,"..");
const read=p=>fs.readFileSync(path.join(root,p),"utf8").replaceAll("\r","");
const json=p=>JSON.parse(read(p));
const hash=x=>crypto.createHash("sha256").update(x).digest("hex");
const dataFile="data/calibration.json";
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const gm=a=>Math.exp(mean(a.map(Math.log)));
const quant=(a,p)=>a.toSorted((x,y)=>x-y)[Math.ceil(p*a.length)-1];
const median=a=>{const x=a.toSorted((u,v)=>u-v);return (x[x.length>>1]+x[(x.length-1)>>1])/2};
const key=([b,n,k,d])=>[b*Math.ceil(n/128),Math.ceil(k/128),d].join(",");
const parts=[1,2,4,8];
function codes(q,extended=true,budget=4194304){
  const [b,n,k,d]=q,t=Math.ceil(k/128);
  const fam=d<=128?["cp","tma2","tma3"]:["slab2","slab3"];
  const list=parts.filter(p=>p===1||p<=t&&b*n*p*8<=Math.min(4194304,budget)).flatMap(p=>fam.map(f=>f+"/"+p));
  if(extended&&k<=128)list.push("one/1");
  return list;
}
function sampleSet(){
  const body=read(dataFile);
  const digest=hash(body);
  assert.equal(digest,"9b6560ce4b2b99354663ba65e57142d3faa5d28a6ec4c17a3a236ca5c5ad02c2");
  const rows=JSON.parse(body).map(([q,records])=>{
    const tiny=q[2]<=128;
    // The extra device sweep also covered 192 neighboring cases above K=128.
    const small=records[0][3]!==null;
    assert(!tiny||small);
    const fold=parseInt(hash(key(q)).slice(0,6),16)%4;
    assert.deepEqual(records.map(v=>v[0]),codes(q,true));
    const points=records.map(([code,graph,live,span])=>{
      const valid=x=>Number.isFinite(x)&&x>0;
      assert(valid(graph)&&valid(live)&&(small?valid(span):span===null));
      return {...terms(q,code),code,graph,live,span};
    });
    return {q,fold,points,tiny,wide:q[3]>128,small};
  });
  assert.equal(rows.length,5888);
  assert.equal(rows.length,new Set(rows.map(r=>key(r.q))).size);
  assert.equal(rows.reduce((n,r)=>n+r.points.length,0),46010);
  return {rows,digests:{calibration:digest}};
}
// The launch is K-partitioned. Each block owns the ceiling or floor number of K tiles.
// The single-tile schedule's CTA covers only 64 points, without any merge.
function terms(q,code){
  const [b,n,k,d]=q,[f,ps]=code.split("/"),p=Number(ps),one=f==="one";
  const g=b*Math.ceil(n/(one?64:128)),t=Math.ceil(k/128),u=g*p/132,extra=Math.ceil(u)-1;
  const width=f==="cp"?d:Math.ceil(d/64)*64;
  const bank=f+"/"+width+(one?"/"+(k<=64?64:128):"");
  const path=f==="cp"?"cp":"tma",abi=path+(p===1?"":"_split");
  const l=Math.ceil(t/p),avg=t/p,waste=l-avg,r=Number(p>1);
  const partial=r*b*n*p/(128*132);
  const chunks=Math.ceil(u/2)-1;
  const x=[1,l,extra,extra*l,r,partial,u,u*avg,
     chunks,chunks*l,Math.min(u,1),Math.min(u,1)*l,+(k%128!==0),+(n%128!==0),
     +(p===4),+(p===8),Math.max(0,u-1),extra*avg,
     Math.min(u,2),Math.min(u,2)*avg,waste,u*waste,Math.ceil(b*n/33792)*r,
     Math.max(0,u-2)*avg,Math.max(0,l-1),Math.max(0,l-2),Math.max(0,l-4),
     +(p===2),+(t%p===0),+(t===1),+(l===1),+(l===2)];
  return {bank,abi,x};
}
// Non-negative least squares by a pivoted active set on a small Gram matrix.
// Scale against runtime, normalize columns, discard zero terms and avoid fitting
// any intercept by clipping an invalid prediction after training.
function fit(group,cols,target,relative=2){
  const m=cols.length;
  const a=Array.from({length:m},()=>new Float64Array(m+1));
  for(const v of group){
    const y=v[target],x=v.x;
    const w=relative===2?1/(y*y):1/y;
    for(let i=0;i<m;i++){
      const row=a[i],z=x[cols[i]]*w;
      if(!z)continue;
      for(let j=i;j<m;j++)row[j]+=z*x[cols[j]];
      row[m]+=z*y;
    }
  }
  const scale=a.map((r,i)=>Math.sqrt(r[i])||1);
  for(let i=0;i<m;i++){
    for(let j=i;j<m;j++)a[j][i]=a[i][j]=a[i][j]/(scale[i]*scale[j]);
    a[i][i]+=1e-6;a[i][m]/=scale[i];
  }
  let b=Array(m).fill(0),set=[];
  for(let step=0;step<4*m+6;step++){
    let k=-1,benefit=1e-8;
    for(let i=0;i<m;i++)if(!set.includes(i)){
      let v=a[i][m];
      for(const j of set)v-=a[i][j]*b[j];
      if(v>benefit){benefit=v;k=i}
    }
    if(k===-1)break;
    set.push(k);
    for(let iter=0;iter<=m;iter++){
      const n=set.length,sys=set.map(i=>[...set.map(j=>a[i][j]),a[i][m]]);
      for(let h=0;h<n;h++){
        let pivot=h;
        for(let i=h+1;i<n;i++)if(Math.abs(sys[i][h])>Math.abs(sys[pivot][h]))pivot=i;
        [sys[h],sys[pivot]]=[sys[pivot],sys[h]];
        const div=sys[h][h];assert(Math.abs(div)>1e-13);
        for(let j=h;j<=n;j++)sys[h][j]/=div;
        for(let i=0;i<n;i++)if(i!==h){
          const v=sys[i][h];
          for(let j=h;j<=n;j++)sys[i][j]-=v*sys[h][j];
        }
      }
      const z=Array(m).fill(0);let alpha=1;
      set.forEach((k,r)=>{
        z[k]=sys[r][n];
        if(z[k]<=0)alpha=Math.min(alpha,b[k]/(b[k]-z[k]||1));
      });
      if(alpha>=1){b=z;break}
      for(const j of set)b[j]+=alpha*(z[j]-b[j]);
      set=set.filter(j=>b[j]>1e-9);
      for(let j=0;j<m;j++)if(!set.includes(j))b[j]=0;
    }
  }
  const result=[];
  for(let i=0;i<m;i++)if(b[i]>1e-9)result.push([cols[i],b[i]/scale[i]]);
  assert(result.length&&result.every(([i,v])=>Number.isFinite(v)&&v>0));
  return result;
}
function price(x,coef){let y=0;for(const [k,w] of coef)y+=w*x[k];return y}
function device(points,cols,relative=2,target="graph"){
  const groups=Object.groupBy(points,v=>v.bank);
  return Object.fromEntries(Object.entries(groups).map(([f,group])=>[f,fit(group,cols,target,relative)]));
}
function score(p,model){
  const g=price(p.x,model.kernel[p.bank]);
  if(!model.host)return g;
  const [a,b,c,d]=model.host[p.abi];
  return Math.max(a+b*g,c+d*g);
}
// Host-limited enqueue and device-limited execution are measured separately.
// Use two positive lines, fitted on actual forced graph + eager pairs from training.
// The larger line determines the projected cost for rotating addresses.
function host(points,regime="paired"){
  const grouped=Object.groupBy(points,v=>v.abi),models={};
  for(const [family,rows] of Object.entries(grouped)){
    const low=rows.filter(v=>v.graph<8);
    const floor=median((low.length>=8?low:rows.toSorted((a,b)=>a.graph-b.graph).slice(0,24)).map(v=>v.live));
    let a=floor,b=0,c=0,d=1;
    function positiveLine(items,def){
      if(items.length<10)return def;
      const [x,y]=[0,0],co=[x,y];
      for(const [j,v] of fit(items.map(r=>({x:[1,r.graph],live:r.live})),[0,1],"live"))co[j]=v;
      return co;
    }
    for(let i=0;i<4;i++){
      const split=(a-c)/(d-b);
      if(!Number.isFinite(split)||split<=0)break;
      const light=rows.filter(v=>v.graph<split),heavy=rows.filter(v=>v.graph>=split);
      if(regime==="floor")break;
      [a,b]=positiveLine(light,[a,b]);
      if(regime==="paired")[c,d]=positiveLine(heavy,[c,d]);
      if(regime==="scaled"&&heavy.length)d=median(heavy.map(v=>v.live/v.graph));
    }
    models[family]=[a,b,c,d];
    assert(a>0&&d>0&&[a,b,c,d].every(v=>Number.isFinite(v)&&v>=0));
  }
  return models;
}
const seq=n=>Array.from({length:n},(_,i)=>i);
const bases={simple:seq(8),resident:seq(12),tails:seq(14),merge:seq(18),fill:seq(24),phase:seq(32)};
function reconstruct(rows,fitData){
  return rows.map(r=>{
    const x=r.points.map(p=>score(p,fitData));
    const order=seq(x.length).sort((j,k)=>x[j]-x[k]);
    return {x,order};
  });
}
function groupOf(r){
  return r.tiny?"small":r.wide?"wide":"narrow";
}
function stats(rows,pred,target){
  const top=[[],[],[]],error=[];
  let hit=0,bad=0;
  const misses=[];
  for(let i=0;i<rows.length;i++){
    const r=rows[i],{x,order}=pred[i];
    if(x.some(v=>!Number.isFinite(v)||v<=0))bad++;
    const y=r.points.map(t=>t[target]),best=Math.min(...y);
    error.push(median(x.map((v,j)=>Math.abs(v/y[j]-1))));
    hit+=+(y[order[0]]===best);
    let z=Infinity;
    for(let k=0;k<3;k++){
      if(k<order.length)z=Math.min(z,y[order[k]]);
      top[k].push(z/best);
    }
    misses.push(y[order[0]]/best-1);
  }
  return {n:rows.length,hit,bad,ratio:top.map(gm),p95:quant(top[0],.95),
     over10:misses.filter(v=>v>.10).length,worst:Math.max(...top[0]),medianAPE:median(error)};
}
const folds=[0,1,2,3];
function cross(rows,options={}){
  const results={},hold=folds.flatMap(i=>rows.filter(r=>r.fold===i));
  const cohorts=Object.groupBy(hold.map((r,j)=>j),j=>groupOf(hold[j]));
  const splits=folds.map(i=>{
    const train=rows.filter(r=>r.fold!==i).flatMap(r=>r.points);
    return {train,test:rows.filter(r=>r.fold===i),cpu:Object.fromEntries(["floor","paired","scaled"].map(m=>[m,host(train,m)]))};
  });
  const push=(spec,cache,mode)=>{
    const target=spec.target;
    const pred=splits.flatMap(({test,cpu},i)=>reconstruct(test,{kernel:cache[i],host:mode&&cpu[mode]}));
    const record={...spec,byGroup:{}};
    for(const [name,idx] of Object.entries(cohorts)){
      record.byGroup[name]=stats(idx.map(j=>hold[j]),idx.map(j=>pred[j]),target);
    }
    record.all=stats(hold,pred,target);
    (results[target]??=[]).push(record);
  };
  for(const [name,cols] of Object.entries(bases))for(const weight of [2,1]){
    const graph=splits.map(({train})=>device(train,cols,weight));
    push({name,weight,target:"graph"},graph);
    for(const mode of ["floor","paired","scaled"])push({name,weight,target:"live",mode},graph,mode);
    if(!options.fast)push({name,weight,target:"live",mode:"direct"},splits.map(({train})=>device(train,cols,weight,"live")));
  }
  return results;
}
function print(results){
  for(const [key,options] of Object.entries(results)){
    for(const g of ["narrow","wide","small","all"]){
      const v=a=>g==="all"?a.all:a.byGroup[g];
      if(!v(options[0]))continue;
      const fmt=r=>[r.name,r.weight,r.mode||"-",v(r).bad,...v(r).ratio.map(x=>+((x-1)*100).toFixed(3)),
        +((v(r).p95-1)*100).toFixed(3),v(r).over10,v(r).hit];
      console.log(key,g,JSON.stringify(options.slice().sort((a,b)=>v(a).ratio[0]-v(b).ratio[0]).slice(0,4).map(fmt)));
    }
  }
}
module.exports={root,hash,read,json,gm,quant,median,key,codes,terms,sampleSet,fit,device,host,score,price,cross,stats,bases,print};
if(require.main===module){
  const {rows,digests}=sampleSet();
  console.log(rows.length,digests);
  const results=cross(rows);
  print(results);
}
