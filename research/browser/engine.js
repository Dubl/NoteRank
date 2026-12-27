// Port of study/features.py. Each connected outline contributes two angle histograms.
function encode(c, gray, threshold) {
 const bag=[], own=m=>(bag.push(m),m);
 try {
  const ink=own(new c.Mat()), cross=own(c.getStructuringElement(c.MORPH_CROSS,new c.Size(3,3)));
  const t=c.threshold(gray,ink,threshold??0,1,c.THRESH_BINARY_INV | (threshold==null?c.THRESH_OTSU:0));
  c.medianBlur(ink,ink,3);
  const a=ink.data,w=ink.cols;
  let edges=0,count=0;
  for(let i=0;i<a.length;i++){
   count+=a[i];
   if(i%w && a[i]!=a[i-1])edges++;
   if(i>=w && a[i]!=a[i-w])edges++;
  }
  if(count && count/Math.max(edges,1)<1.15)c.dilate(ink,ink,cross);
  c.morphologyEx(ink,ink,c.MORPH_OPEN,cross);
  const contours=own(new c.MatVector()),h=own(new c.Mat());
  c.findContours(ink,contours,h,c.RETR_LIST,c.CHAIN_APPROX_NONE);
  const bins=new Array(512).fill(0);
  let size=0,parts=0;
  for(let j=0;j<contours.size();j++){
   const line=contours.get(j);
   try {
    const p=line.data32S,len=p.length/2;
    if(len<24)continue;
    parts++;
    const angle=(i,k)=>Math.floor(Math.atan2(p[2*k+1]-p[2*i+1],p[2*k]-p[2*i])*8/Math.PI+.5)&15;
    for(const n of [4,9])for(let i=n;i<len-n;i++){
     bins[(n===4?0:256)+16*angle(i-n,i)+angle(i,i+n)]++;size++;
    }
   }finally{line.delete()}
  }
  return {bins,size,parts,t,coverage:count/a.length};
 } finally {for(const m of bag.reverse())m.delete()}
}
function distance(a,b){
 let sum=0;
 for(let offset of [0,256]){
  let sa=0,sb=0;
  for(let i=offset;i<offset+256;i++){sa+=a[i];sb+=b[i]}
  if(!sa||!sb)throw Error('Too few pen strokes. Try a fuller page.');
  for(let i=offset;i<offset+256;i++)sum+=(Math.sqrt(a[i]/sa)-Math.sqrt(b[i]/sb))**2;
 }
 return Math.sqrt(sum)/2;
}
function analyze(c,bytes,w,h){
 const original=c.matFromArray(h,w,c.CV_8UC1,bytes);
 try{
  const variants=[];
  for(let scale of [1,.8,1.2]){
   const m=new c.Mat();
   try{
    c.resize(original,m,new c.Size(Math.round(850*scale),Math.round(h/w*850*scale)),0,0,w>850*scale?c.INTER_AREA:c.INTER_CUBIC);
    const main=encode(c,m);
    if(main.coverage>.27||main.coverage<.004||main.parts<45||main.size<2200)throw Error('Try a full page of dark handwriting on plain white paper, with even lighting and no background.');
    variants.push(main.bins);
    for(let off of [-15,15]) {
     const test=encode(c,m,Math.max(1,Math.min(254,main.t+off)));
     if(test.size<1000||test.coverage>.35)throw Error('The ink is hard to isolate. Try a brighter, evenly lit scan.');
     variants.push(test.bins);
    }
   }finally{m.delete()}
  }
  return variants;
 }finally{original.delete()}
}
