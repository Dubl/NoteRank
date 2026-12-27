'use strict';
// Fixed, pooled features. The first vector represents the note. Remaining vectors
// follow primary.json order. Each unit-length branch is preweighted by sqrt(0.5).
function primaryStudy(data,buffer){
 const size=7168;
 if(data.method!=='noterank-primary-two_view_50-v1'||data.gallery.length!==657||
    data.specimens.length!==9||buffer.byteLength!==10*size*8)throw Error('Unexpected study version');
 const view=new DataView(buffer);
 const v=Float64Array.from({length:size*10},(_,i)=>view.getFloat64(8*i,true));
 function compare(a,b){
  if(![a,b].every(i=>Number.isInteger(i)&&i>=0&&i<10))throw RangeError('Unknown document');
  let edge=0,shape=0;
  for(let i=0;i<size;i++){
   const product=v[a*size+i]*v[b*size+i];
   if(i<1024)edge+=product;
   else shape+=product;
  }
  const score=edge+shape;
  if(!Number.isFinite(score))throw Error('Invalid study data');
  const rank=(a===0||b===0)&&a!==b ? 1+data.gallery.filter(x=>x>score).length : null;
  return {score,rank,contour:2*edge,local:2*shape};
 }
 data.specimens.forEach((s,i)=>{
  const r=compare(i+1,0);
  if(Math.abs(r.score-s.score)>1e-6||r.rank!==s.rank)throw Error('Study replay mismatch');
 });
 return compare;
}
if(typeof module!=='undefined')module.exports=primaryStudy;
