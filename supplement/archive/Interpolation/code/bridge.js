async function probe({src,ref,w,h,dw,dh,s,p,q,thresholds,methods}){
 const c=await window.cv;
 const decode=str=>Uint8Array.from(atob(str),x=>x.charCodeAt(0));
 const raw=decode(src),a=c.matFromArray(h,w,c.CV_8UC1,raw);
 const output={};
 for(const method of methods){
  let m=new c.Mat();
  if(method==='q14'||method==='frozen'){
    const obj=method==='q14'?nrResize(raw,w,h,p,q):{bytes:decode(ref),width:dw,height:dh};
    m.delete(); m=c.matFromArray(obj.height,obj.width,c.CV_8UC1,obj.bytes);
  }else{
    c.resize(a,m,method==='fx'?new c.Size(0,0):new c.Size(dw,dh),s,s,c.INTER_CUBIC);
  }
  let str='';
  for(let i=0;i<m.data.length;i+=16384)str+=String.fromCharCode(...m.data.subarray(i,i+16384));
  output[method]={bytes:btoa(str),shape:[m.rows,m.cols],bins:thresholds.map(t=>encode(c,m,t).bins)};
  m.delete();
 }
 a.delete();return output;
}
function browserRanks({rows,features,gallery,method}){
 return rows.map(r=>{
  const target=new Array(512).fill(0);
  for(const i of r.target.split('+')){
    const h=features[[method,'page '+i,'1',0].join('|')];
    for(let k=0;k<512;k++)target[k]+=h[k];
  }
  const d=distance(target,features[[method,r.id,r.scale_factor,r.threshold_delta].join('|')]);
  return [d,1+gallery[r.target][r.gallery].filter(x=>x<d).length];
 });
}
