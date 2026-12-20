// Select on the calibration folds only. Freeze the coefficients used in both node predictions.
const assert=require("node:assert/strict");
const {root,hash,read,gm,median,quant,key,codes,terms,score,device,host,cross,stats,bases,sampleSet}=require("./evolve-fit.cjs");
const foldIds=[0,1,2,3],modes=["graph","live","cold"];
function coldFits(rows){
  const items=rows.filter(r=>r.tiny),ordered=foldIds.flatMap(i=>items.filter(v=>v.fold===i));
  const fits=[];
  for(const [name,cols] of Object.entries(bases))for(const weight of [2,1]){
    const pred=[];
    for(const i of foldIds){
      const train=items.filter(r=>r.fold!==i).flatMap(r=>r.points);
      const model={kernel:device(train,cols,weight,"span")};
      for(const r of items.filter(r=>r.fold===i)){
        const x=r.points.map(p=>score(p,model));
        pred.push({x,order:x.map((v,j)=>j).sort((a,b)=>x[a]-x[b])});
      }
    }
    const byGroup={small:stats(ordered,pred,"span")};
    fits.push({name,weight,target:"cold",byGroup});
  }
  return fits;
}
// Every legal candidate has at least one nonempty tile and a positive load.
// All remaining terms are nonnegative. The following bound covers all integer shapes,
// including unseen tails and lowered workspace limits, without post-fit clamping.
function certificate(model,strict=true){
  const floor=[];
  for(const [name,terms] of Object.entries(model.kernel)){
    let low=0;
    for(const [i,w] of terms){
      assert(w>0&&Number.isFinite(w));
      if([0,1].includes(i))low+=w;
      if([6,7,10,11,18,19].includes(i))low+=w/132;
    }
    if(!(low>0)&&!strict)return {unsafe:name};
    assert(low>0,"missing strict lower bound for "+name);
    floor.push(low);
  }
  if(model.host){
    const values=Object.values(model.host);
    for(const a of values)assert(a.every(x=>Number.isFinite(x)&&x>=0)&&a[0]>0);
    return {buckets:floor.length,modelMin:Math.min(...floor),hostMin:Math.min(...values.map(x=>x[0]))};
  }
  return {buckets:floor.length,modelMin:Math.min(...floor)};
}
function make(){
  const {rows,digests}=sampleSet();
  // Compare pooled and bounded fits on identical fold IDs. New one-CTA basis is K<=128 only.
  const cv=cross(rows);
  for(const options of Object.values(cv))for(const o of options)o.scope="pooled";
  for(const tiny of [false,true]){
    const split=cross(rows.filter(r=>r.tiny===tiny));
    for(const mode of ["graph","live"])for(const option of split[mode])
      cv[mode].push({...option,scope:tiny?"K<=128":"K>128"});
  }
  cv.cold=coldFits(rows).map(x=>({...x,scope:"K<=128"}));
  const reports={},table={};
  for(const mode of modes){
    const groups=mode==="cold"?["small"]:["narrow","wide","small"];
    table[mode]={};reports[mode]={};
    for(const group of groups){
      const sortCost=q=>q.byGroup[group].ratio[0];
      const choices=cv[mode].filter(x=>x.byGroup[group]?.bad===0).sort((x,y)=>sortCost(x)-sortCost(y));
      const rejected=[];
      for(const opt of choices){
        const points=(opt.scope==="pooled"?rows:rows.filter(r=>r.tiny===(group==="small"))).flatMap(r=>r.points);
        const target=mode==="cold"?"span":opt.mode==="direct"?"live":"graph";
        const model={kernel:device(points,bases[opt.name],opt.weight,target)};
        if(mode==="live"&&target==="graph")model.host=host(points,opt.mode);
        const proof=certificate(model,false);
        if(proof.unsafe){
          rejected.push({scope:opt.scope,method:opt.name,weight:opt.weight,transform:opt.mode||"device",bucket:proof.unsafe});
          continue;
        }
        table[mode][group]=model;
        reports[mode][group]={scope:opt.scope,method:opt.name,weight:opt.weight,transform:opt.mode||"device",proof,validation:opt.byGroup[group],rejected};
        break;
      }
      assert(table[mode][group],"no certified calibration for "+group);
    }
  }
  const out={version:1,digests,n:rows.length,reports,cv};
  return {out,table};
}
function predict(q,mode,table,limit=4194304){
  const group=q[2]<=128?"small":q[3]<=128?"narrow":"wide";
  const model=table[mode][group];
  if(!model)return [];
  return codes(q,true,limit).map(c=>[c,score(terms(q,c),model)]).sort((a,b)=>a[1]-b[1]);
}
function compile(){
  const {out,table}=make();
  const expected='"""H200 calibration. Refit with tools/evolve-refit.cjs."""\nTABLE = '+JSON.stringify(table)+"\n";
  assert.equal(read("minicake_evolve/_prices.py"),expected,"Published priors differ from the calibration replay");
  if (process.argv.includes("--report")) process.stderr.write(JSON.stringify(out,null,2)+"\n");
  for(const [mode,groups] of Object.entries(out.reports))for(const [name,r] of Object.entries(groups))
    console.log(mode,name,r.scope,r.method,r.weight,r.transform,r.validation.n,...r.validation.ratio.map(x=>+((x-1)*100).toFixed(4)),"p95",+((r.validation.p95-1)*100).toFixed(3),r.validation.over10);
  console.log("training-only models verified",out.n);
}
module.exports={certificate,make,predict,compile};
if(require.main===module)compile();
