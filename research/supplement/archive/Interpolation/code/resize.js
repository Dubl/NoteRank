// NR-Q14-1. Use in a classic script or worker. No Canvas or native resize calls.
(function(root){
 "use strict";
 const Q=16384;
 function round(n,d){
  const k=Math.floor(n/d),r=n-k*d;
  return k+Number(2*r>d||(2*r===d&&k%2!==0));
 }
 function coefficient(n,d){
  const negative=n<0n;
  if(negative)n=-n;
  let t=n/d, r=2n*(n%d);
  if(r>d||(r===d&&t%2n!==0n))t++;
  return Number(negative?-t:t);
 }
 function weights(rem,den){
  const r=BigInt(rem),d=BigInt(den),U=BigInt(Q),D=4n*d**3n;
  const a=coefficient(-3n*r*(d-r)**2n*U,D);
  const b=coefficient((D-9n*r*r*d+5n*r**3n)*U,D);
  const e=coefficient(-3n*r*r*(d-r)*U,D);
  return [a,b,Q-a-b-e,e];
 }
 function axis(n,p,q,cache){
  const out=round(n*p,q), taps=[];
  for(let j=0;j<out;j++){
   if(p>=q){
    const v=(2*j+1)*q-p,i=Math.floor(v/(2*p)),r=v-2*p*i;
    if(!cache.has(r))cache.set(r,weights(r,2*p));
    taps.push(cache.get(r).map((w,k)=>[Math.min(n-1,Math.max(0,i+k-1)),w]));
   }else{
    const l=j*q,u=l+q,items=[];
    for(let k=Math.floor(l/p);k*p<u;k++)items.push([Math.min(k,n-1),Math.min(u,(k+1)*p)-Math.max(l,k*p)]);
    taps.push(items);
   }
  }
  return taps;
 }
 function resize(bytes,w,h,p,q){
  const width=round(w*p,q),height=round(h*p,q);
  if(![p,q].every(x=>Number.isInteger(x)&&x>0&&x<=65535)||
   ![width,height,w,h].every(x=>Number.isInteger(x)&&x>0&&x<=16384)||
   Math.max(w*h,width*height,width*h)>16777216||!(bytes instanceof Uint8Array)||bytes.length!==w*h)throw RangeError('Invalid NR-Q14-1 input');
  if(p===q)return {bytes:bytes.slice(),width,height};
  const cache=new Map(),cols=axis(w,p,q,cache),rows=axis(h,p,q,cache);
  const tmp=new Int32Array(width*h),out=new Uint8Array(width*height),d=(p>=q?Q:q)**2;
  for(let x=0;x<width;x++)for(const [k,c] of cols[x])
    for(let y=0;y<h;y++)tmp[y*width+x]+=bytes[y*w+k]*c;
  const row=new Float64Array(width);
  for(let y=0;y<height;y++){
   row.fill(0);
   for(const [k,c] of rows[y])for(let i=0;i<width;i++)row[i]+=tmp[k*width+i]*c;
   for(let i=0;i<width;i++)out[y*width+i]=Math.max(0,Math.min(255,round(row[i],d)));
  }
  return {bytes:out,width,height};
 }
 root.nrResize=resize;
})(globalThis);

globalThis.nrGrayRGBA=function(rgba){
 if(!(rgba instanceof Uint8Array||rgba instanceof Uint8ClampedArray)||rgba.length%4)throw TypeError('expected RGBA8');
 const gray=new Uint8Array(rgba.length/4);
 for(let i=0;i<gray.length;i++){
  const k=i*4,a=rgba[k+3],rgb=299*rgba[k]+587*rgba[k+1]+114*rgba[k+2];
  gray[i]=Math.floor((a*rgb+(255-a)*255000+127500)/255000);
 }
 return gray;
};
globalThis.nrOtsu=function(a){
 if(!(a instanceof Uint8Array))throw TypeError('expected Gray8');
 const hist=new Uint32Array(256),n=BigInt(a.length);
 let total=0;
 for(const x of a){hist[x]++;total+=x}
 let best=-1n,den=1n,threshold=0,count=0n,acc=0n;
 for(let i=0;i<256;i++){
  const h=BigInt(hist[i]);count+=h;acc+=h*BigInt(i);
  if(count===0n||count===n)continue;
  const score=(BigInt(total)*count-acc*n)**2n,divisor=count*(n-count);
  if(score*den>best*divisor){best=score;den=divisor;threshold=i}
 }
 return threshold;
};
