const {test}=require('node:test');const assert=require('node:assert/strict');const r=require('../web/inspection.js');
for(const [name,box,ratio,level] of [['zero',[0,0,0,0],0,'Low'],['low',[0,0,10,10],1,'Low'],['moderate boundary',[0,0,20,10],2,'Moderate'],['high boundary',[0,0,50,10],5,'High'],['clipping',[-10,-10,10,10],1,'Low'],['outside',[110,110,120,120],0,'Low'],['full',[0,0,100,100],100,'High'],['reversed',[20,20,10,10],0,'Low']])test(name,()=>assert.deepEqual(r.severity(box,100,100),{ratio,level}));
test('invalid dimensions',()=>assert.throws(()=>r.severity([0,0,1,1],0,100)));
test('nonfinite coordinates',()=>assert.throws(()=>r.severity([0,0,Infinity,1],100,100)));
test('empty timing',()=>assert.equal(r.summarize([]),null));
test('even median and p95',()=>assert.deepEqual(r.summarize([4,1,3,2]),{count:4,median:2.5,p95:4,fps:400}));
test('nearest rank p95',()=>assert.equal(r.summarize(Array.from({length:20},(_,i)=>i+1)).p95,19));
test('report class mapping',()=>assert.deepEqual(r.report([{box:[0,0,50,10],cls:0,score:.9}],100,100,['pothole']),[{id:1,type:'pothole',confidence:.9,ratio:5,level:'High'}]));
test('CSV empty',()=>assert.equal(r.csv([]),'id,type,confidence,area_percent,visual_severity'));
test('CSV numeric precision',()=>assert.match(r.csv([{id:1,type:'pothole',confidence:.9,ratio:5,level:'High'}]),/1,pothole,0.9000,5.0000,High/));

// The browser calls this same NMS function. Fixtures are also used by Python.
const cases = require('../benchmarks/nms_cases.json');
for (const {name,rows,expected} of cases) {
  test('NMS: '+name, () => {
    const dets=rows.map(row=>({box:row.slice(0,4),score:row[4]==='NaN'?NaN:row[4],cls:row[5]}));
    assert.deepEqual(r.nms(dets,.5).map(d=>dets.indexOf(d)),expected);
  });
}
