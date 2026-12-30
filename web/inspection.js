/* RoadIntel extension: pure, testable inspection and timing functions. */
(function(root){
  'use strict';
  function severity(box,w,h){
    if(!Number.isFinite(w)||!Number.isFinite(h)||w<=0||h<=0||box.length!==4||!box.every(Number.isFinite)) throw new Error('Invalid geometry');
    const [a,b,c,d]=box;
    const ratio=100*Math.max(0,Math.min(w,c)-Math.max(0,a))*Math.max(0,Math.min(h,d)-Math.max(0,b))/(w*h);
    return {ratio,level:ratio>=5?'High':ratio>=2?'Moderate':'Low'};
  }
  function summarize(values){
    if(!values.length)return null;
    const a=[...values].sort((x,y)=>x-y), n=a.length;
    return {count:n,median:(a[Math.floor((n-1)/2)]+a[Math.floor(n/2)])/2,p95:a[Math.ceil(.95*n)-1],fps:1000*n/a.reduce((x,y)=>x+y,0)};
  }
  function report(dets,w,h,names){return dets.map((d,i)=>({id:i+1,type:names[d.cls],confidence:d.score,...severity(d.box,w,h)}));}
  function csv(rows){return ['id,type,confidence,area_percent,visual_severity',...rows.map(r=>[r.id,r.type,r.confidence.toFixed(4),r.ratio.toFixed(4),r.level].join(','))].join('\r\n');}
  function iou(a,b) {
    const overlap = Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0])) *
                    Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
    const area = r => (r[2]-r[0])*(r[3]-r[1]);
    return overlap/(area(a)+area(b)-overlap);
  }
  // Filter before sorting. Stable sorting preserves input order on equal scores.
  function nms(detections, threshold=0.45) {
    const eligible = detections.filter(({box,score,cls}) =>
      box.length===4 && box.every(Number.isFinite) && Number.isFinite(score) &&
      Number.isFinite(cls) && box[2]>box[0] && box[3]>box[1]);
    eligible.sort((a,b)=>b.score-a.score);
    const keep=[];
    for(const d of eligible) {
      if(!keep.some(k=>k.cls===d.cls && iou(k.box,d.box)>threshold)) keep.push(d);
    }
    return keep;
  }
  const api={severity,summarize,report,csv,nms};
  if(typeof module!=='undefined')module.exports=api;else root.RoadInspection=api;
})(globalThis);
