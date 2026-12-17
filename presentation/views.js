const state={page:'digits',digit:8,example:'error',task:'ionosphere',fmt:'q8',cap:4,bits:64,limit:20,slack:0,fold:0};
const brand=()=>T('Kernel Lab','核方法实验室');
const subtitle=()=>T('Support vectors  /  Model compression','支持向量  /  模型压缩');
const tabs=()=>[['digits',T('Try the model','试用模型')],['storage',T('File size','文件大小')],['choice',T('Model selection','模型选择')],['maps',T('Randomness','随机性')]];
const footer=()=>T('Data from UCI Ionosphere, Banknote Authentication, WDBC and Optical Recognition of Handwritten Digits. CC BY 4.0. See data/README.md for credits and transformations.','数据来自 UCI 雷达、纸币、WDBC 和手写数字数据集，遵循 CC BY 4.0。来源及转换见 data/README.md。');
const tasks=()=>[['ionosphere',T('Ionosphere','电离层雷达')],['banknote',T('Banknote','纸币')],['wdbc','WDBC']];
const taskOptions=()=>options('task',T('Dataset','数据集'),tasks());
const modelNames=()=>({linear:T('Linear','线性'),rbf:T('Exact RBF','精确 RBF'),fourier32:'RFF 32',fourier128:'RFF 128',fourier512:'RFF 512',nystrom16:'Nyström 16',nystrom64:'Nyström 64',nystrom128:'Nyström 128'});
const model=(name,bits=64)=>D.models.find(x=>x.task===state.task&&x.bits===bits&&x.name===name);
const fmtBytes=x=>fmt(x,Number.isInteger(x)?0:1)+' B';
const scoreLabel=()=>T('Balanced accuracy','平衡准确率');
const splitNote=()=>T('Mean of 20 outer folds. Each record returns in four repeats. Identical feature vectors stay together. The ranges describe these splits and cannot establish equivalence.','20 个外折的均值，每条记录参与 4 轮。相同特征向量分在同一折。范围反映这些划分的波动，无法证明方法等效。');
const bases=()=>[1,2,4,8,16];
function decode(octets){
 const data=new DataView(new Uint8Array(octets).buffer);
 const d=data.getUint8(5),n=data.getUint16(6,true);
 if(data.getUint32(0,false)!==0x4b524231||data.getUint8(4)!==2||d!==64||n!==49||data.byteLength!==4056)throw Error('Unexpected model');
 let k=8;const floats=n=>Array.from({length:n},()=>{const x=data.getFloat32(k,true);k+=4;return x});
 const mu=floats(d),sd=floats(d),[bias,gamma]=floats(2),alpha=floats(n),s=floats(n);
 const centers=s.map(v=>Array.from({length:d},()=>Math.fround(v*data.getInt8(k++))));
 return input=>{
  const x=input.map((u,j)=>(u-mu[j])/sd[j]);
  let v=bias;
  centers.forEach((a,i)=>{let r=0;for(let j=0;j<d;j++)r+=(a[j]-x[j])**2;v+=alpha[i]*Math.exp(-gamma*r)});
  return v;
 };
}
const classify=decode(D.demo.octets);
let pixels,edited=false;
function useSample(){
 const v=D.demo.examples.find(r=>r.kind===state.example&&r.digit===state.digit);
 pixels=v.pixels.slice();edited=false;
}
useSample();
function adjust(k){if(k==='example'||k==='digit')useSample()}
function pixelColor(x){return 'rgb('+[40,53,105].map((b,i)=>Math.round(b+( [193,235,255][i]-b)*x/16)).join(',')+')'}
function scoreText(){
 const m=classify(pixels),odd=m>0,match=odd===(state.digit%2===1);
 const note=edited?T('Edited input. No reference label.','已编辑输入，没有参考标签。'):T('Digit '+state.digit+' · '+(match?'Correct':'Incorrect'),'数字 '+state.digit+' · '+(match?'预测正确':'预测错误'));
 return '<div class="label">'+T('Model predicts','模型预测')+'</div><div class="showLabel">'+(odd?T('Odd','奇数'):T('Even','偶数'))+'</div><div class="'+(edited?'small':match?'good':'bad')+'">'+note+'</div><div class="meter"><i style="left:'+Math.max(0,Math.min(50,50+25*m))+'%;width:'+Math.min(50,Math.abs(m)*25)+'%"></i></div><div class="spread small"><span>'+T('Even','偶数')+'</span><span>0</span><span>'+T('Odd','奇数')+'</span></div><div class="mono">'+T('Margin ','决策值 ')+signed(m,3)+'</div><div class="small">'+T('Positive scores predict odd. The score is not a probability.','决策值大于 0 时预测为奇数。它不代表概率。')+'</div>';
}
function digits(){
 const choices=D.demo.examples.filter(e=>e.kind===state.example).map(e=>e.digit);
 const sampleButtons='<div class="samples">'+Array.from({length:10},(_,k)=>'<button aria-pressed="'+(state.digit===k)+'" data-key="digit" data-val="'+k+'" '+(!choices.includes(k)?'disabled':'')+'>'+k+'</button>').join('')+'</div>';
 const grid='<div class="digit" role="group" aria-label="'+T('8 by 8 editable pixel image','可编辑的 8×8 图案')+'">'+pixels.map((x,i)=>'<button class="pixel" data-i="'+i+'" style="background:'+pixelColor(x)+'" aria-label="'+T('Pixel ','像素 ')+(i+1)+', '+x+'"></button>').join('')+'</div>';
 const left=panel('<div class="viewTitle"><h2>'+T('Edit a test image','编辑测试图像')+'</h2>'+options('example',T('Example per digit','每个数字的示例'),[['first',T('First','首个样本')],['error',T('First error','首次出错')]])+'</div>'+sampleButtons+'<div class="digitArea">'+grid+'<div id="readout" class="readout" aria-live="polite">'+scoreText()+'</div></div>'+cap(T('Select any cell to switch its intensity. The same 49-centre classifier reruns in this browser. Edited images can fall outside the training distribution.','点选格子就能改变亮度，浏览器会用同一个 49 中心模型重新计算。编辑后的图案可能超出训练分布。'))+
 divider+'<div class="flex tight"><button id="reset">'+T('Restore image','恢复图片')+'</button><button id="clear">'+T('Clear grid','清空')+'</button><button class="primary" id="modelDownload">'+T('Save 4,056-byte model','保存 4,056 字节模型')+'</button></div>');
 const full=D.transfer.find(r=>r.name==='rbf'),tiny=D.transfer.find(r=>r.name==='greedy0_q8'),linear=D.transfer.find(r=>r.name==='linear');
 const right=panel(heading(T('What fits in 4 KiB?','4 KiB 能装下什么？'))+stats(stat(scoreLabel(),pct(tiny.ba),T('1,797 test images','1,797 张测试图片'),'accent'),stat(T('Storage saved','节省存储'),pct(1-tiny.bytes/full.bytes),T('vs exact RBF file','与完整核文件相比')))+
 table([T('Method','方法'),T('Bytes','字节'),T('Errors','错误数'),T('Bal. acc.','平衡准确率')],[[T('Linear*','线性*'),fmt(linear.bytes,0),linear.fp+linear.fn,pct(linear.ba)],[T('Packed','压缩核'),fmt(tiny.bytes,0),tiny.fp+tiny.fn,pct(tiny.ba)],[T('Exact RBF','精确核'),fmt(full.bytes,0),full.fp+full.fn,pct(full.ba)]],1)+cap(T('*Linear counts numeric arrays. Both kernel files include an 8-byte header. Compressed size excludes the runtime and working memory.','*线性模型按数值数组计。两个核文件都含 8 字节文件头。文件大小不含运行环境和工作内存。'))+
 note(T('<b>Where it failed.</b> Of 75 mistakes, 29 came from handwritten eights. The example on the left defaults to the first such error.','<b>错在哪里？</b> 75 个错误中，29 个来自手写的 8。默认图像是其中首个出错样本。'))+
 cap(T('The training set has 3,823 images from 30 writers. The test set comes from 13 other writers.','训练集含 30 人书写的 3,823 个图像，测试集由另外 13 人书写。')));
 downloadRows=D.digits;
 return intro(T('01   /   Transfer test','01   /   迁移检验'),T('Can a small kernel model tell odd from even?','压缩核模型还能分清奇偶吗？'),T('A support vector machine compressed from 489 centres to 49. Explore real errors on unseen writers, then compare storage and accuracy on three other tasks.','把支持向量机从 489 个中心压缩到 49 个。先查看新书写者的真实错例，再对比另三项任务的存储与精度。'))+
 layout(left,right,'equal')+panel(heading(T('Errors by written digit','按手写数字拆分错误'),exportLink())+
 table([T('Digit','数字'),T('Images','图像'),T('Linear','线性'),T('Compact','压缩核'),T('Exact RBF','精确核'),T('Compact error rate','压缩核错误率')],D.digits.map(r=>[r.digit,r.n,r.linear_errors,r.compact_errors,r.rbf_errors,pct(r.compact_errors/r.n,1)]),state.digit)+cap(T('A positive margin means odd. Editing a sample leaves the benchmark table unchanged. The compact model corrects 122 linear mistakes and introduces 34 others.','正决策值表示奇数。编辑图像不会改动测试结果。压缩核纠正了线性模型 122 个错误，也增加了 34 个新错误。')));
}
function enhance(){
 if(state.page!=='digits')return;
 function change(btn,v){
  const i=+btn.dataset.i;pixels[i]=v;edited=true;
  btn.style.background=pixelColor(v);btn.setAttribute('aria-label',T('Pixel ','像素 ')+(i+1)+', '+v);
  $('readout').innerHTML=scoreText();
 }
 document.querySelectorAll('.pixel').forEach(btn=>{btn.onclick=()=>change(btn,pixels[+btn.dataset.i]>=8?0:16)});
 $('reset').onclick=()=>{useSample();refresh()};
 $('clear').onclick=()=>{pixels.fill(0);edited=true;refresh()};
 $('modelDownload').onclick=()=>download('digit-parity.krb',new Uint8Array(D.demo.octets),'application/octet-stream');
}
function storage(){
 const b=bases(),idx=b.indexOf(state.cap);
 const rows=D.compact.filter(r=>r.task===state.task&&r.fmt===state.fmt);
 const at=(c,k='greedy')=>rows.find(r=>r.method===k&&r.cap===c);
 const r=at(state.cap),q=at(state.cap,'random');
 const serie=[{label:T('Exact RBF','精确 RBF'),color:'var(--soft)',dash:true,values:b.map(()=>model('rbf').ba)},
 {label:T('Linear','线性'),color:'#8e6683',dash:true,values:b.map(()=>model('linear').ba)},
 {label:T('Random','随机'),color:'var(--alt)',values:b.map(c=>at(c,'random').ba)},
 {label:T('Greedy','贪心'),color:'var(--accent)',values:b.map(c=>at(c).ba)}];
 const ymin=Math.min(...serie.flatMap(s=>s.values));
 const lo=Math.max(0,Math.min(.96,Math.floor((ymin-.005)*20)/20));
 downloadRows=rows;
 const desc=T('Fit the full RBF, choose centres using training margins, then store the reduced score. Every limit includes the 8-byte header. The dashed lines are uncapped references.','拟合完整 RBF 后，用训练集决策值选中心，再存成压缩模型。每个上限都包含 8 字节的文件头，虚线为无存储限制的参照。');
 return intro(T('02   /   Storage','02   /   存储约束'),T('How many centres can the file hold?','设定文件上限，还能放多少个中心？'),desc)+
 tools(taskOptions(),options('fmt',T('Centre storage','中心存储格式'),[['f64','Float64'],['f32','Float32'],['q8',T('Int8 + scale','Int8 + 缩放')]]),options('cap',T('Limit in KiB','限制（KiB）'),b.map(v=>[v,v])))+
 layout(panel(heading(T('Balanced accuracy by file limit','各存储上限的平衡准确率'),exportLink())+
 stats(stat(T('Greedy','贪心'),pct(r.ba),T('Mean','均值'),'accent'),stat(T('Random','随机'),pct(q.ba),T('5 draws per fold','每折随机 5 次')),stat(T('Gap to exact','相对精确核'),signed((r.ba-model('rbf').ba)*100)+T(' pp',' 点'),T('Percentage points','百分点')))+
 trend(scoreLabel(),b.map(x=>x),serie,lo,1,v=>pct(v,lo>=.96?1:0),idx,lo>=.96?4:5)+cap(T('Storage doubles at each step (KiB). Overlapping lines have the same or very similar scores.','横轴每格存储容量翻倍（KiB）。曲线重合表示得分相同或极接近。'))),
 panel(heading(T('Inside the greedy file','贪心模型文件'))+stats(stat(T('Median size','文件大小中位数'),fmtBytes(r.size),T('Cap ','上限 ')+fmtBytes(state.cap*1024)),stat(T('Median centres','中心数中位数'),fmt(r.centres,Number.isInteger(r.centres)?0:1),state.fmt==='q8'?T('Float32 weights','Float32 权重'):state.fmt.toUpperCase()))+
 mini(T('File used','文件占比'),r.size/(state.cap*1024),pct(r.size/(state.cap*1024),1))+
 mini(T('Agreement','与精确核一致'),1-r.disagreements/r.n,pct(1-r.disagreements/r.n))+
 note(T('When all support vectors fit, both methods keep the exact basis. Int8 compresses only centre coordinates. They are expanded to float32 before scoring.','全部支持向量能放下时，两种选点都保留完整中心。Int8 只压缩中心坐标，计算前要还原成 Float32。'))+cap(splitNote())))+
 panel(heading(T('All limits','全部容量'))+table(['KiB',T('Greedy','贪心'),T('Random','随机'),T('Median bytes','字节中位数'),T('Agreement','与精确核一致')],b.map(c=>[c,pct(at(c).ba),pct(at(c,'random').ba),fmtBytes(at(c).size),pct(1-at(c).disagreements/at(c).n)]),idx)+cap(T('For a random selection, each fold is first averaged across five draws. The agreement column uses the greedy predictions.','随机对照先在每折平均 5 次。最后一列以贪心模型预测为准。')));
}
function choice(){
 const p=D.policy.find(r=>r.task===state.task&&r.bits===state.bits&&r.cap===state.limit&&r.slack===state.slack);
 const names=modelNames(),pick=Object.fromEntries(p.picks.split(' ').map(s=>s.split('=')));
 const m=D.models.filter(r=>r.task===state.task&&r.bits===state.bits);
 const us=(name,n)=>D.timing.find(r=>r.task===state.task&&r.bits===state.bits&&r.name===name&&r.batch===n).median_us;
 downloadRows=m.map(r=>({...r,cap_KiB:state.limit,slack:state.slack,chosen:Number(pick[r.name]||0),us1:us(r.name,1),us64:us(r.name,64)}));
 return intro(T('03   /   Nested validation','03   /   嵌套验证'),T('Which model would the training folds choose?','只看训练折，应该选哪种模型？'),T('Select the smallest candidate within the allowed gap of the best feasible inner score. Outer labels are used only for evaluation. This panel counts numeric arrays before file encoding.','在容量以内，先找内层验证得分最高的模型，再从容许分差内选最小的。外层标签只用于评价。本页按编码前的数值数组计量。'))+
 tools(taskOptions(),options('bits',T('Array precision','数组精度'),[[64,'64-bit'],[32,'32-bit']]),menu('limit',T('Budget','容量'),[1,4,8,16,20,32,48,64,96].map(v=>[v,v+' KiB'])),options('slack',T('Allowed gap','容许分差'),[0,.01,.02].map(v=>[v,(v*100)+T(' pp',' 点')])))+
 panel(heading(T('Performance of the selection rule','选择规则表现'),exportLink())+stats(stat(scoreLabel(),pct(p.ba),T('Test mean','外折均值'),'accent'),stat(T('Lowest fold','最低折'),pct(p.min_ba),T('20 outer folds','20 个外折')),stat(T('Median size','大小中位数'),fmtBytes(p.median_bytes)),stat(T('Maximum size','最大占用'),fmtBytes(p.max_bytes)))+
 table([T('Fixed candidate','固定候选'),T('Picks','选中次数'),T('Outer BA','外折均值'),T('Median bytes','字节中位数'),T('1 row, µs','单行 µs'),T('64 rows, µs','64 行 µs')],m.map(r=>[names[r.name],pick[r.name]||0,pct(r.ba),fmt(r.median_bytes,0),fmt(us(r.name,1),1),fmt(us(r.name,64),1)]),m.flatMap((r,i)=>pick[r.name]?[i]:[]))+
 cap(T('Fixed candidate scores use all 20 outer folds, including folds where the model exceeded the limit. RFF uses paired Fourier features. Nyström uses sampled landmarks.','固定候选的分数以所有 20 个外折计算，含超过预算的折。RFF 使用配对傅里叶特征，Nyström 取样本作为地标。'))+
 note(T('Timing is for a warmed CPU on the first split. Each value is the median of 21 block means per call, including scaling. A smaller stored model may take longer to score.','耗时来自首个划分在 CPU 预热后的实测。数值为 21 批平均单次耗时的中位数，含标准化。更小的模型也可能花更长时间。'))+cap(splitNote()));
}
function maps(){
 const names=modelNames(),m=Object.keys(names).slice(2);
 const group=(key,i)=>take(D.redraws.filter(r=>r.fold===i&&r.name===key),'ba');
 const band=a=>Math.max(...a)-Math.min(...a),folds=[0,1,2,3,4];
 downloadRows=D.redraws.filter(r=>r.fold===state.fold);
 const selected=m.map(k=>group(k,state.fold));
 const series=m.map((k,i)=>({label:names[k],color:['#b86028','#ac7723','#6b5b42','#096d65','#3f549c','#29295d'][i],values:folds.map(f=>band(group(k,f)))}));
 return intro(T('04   /   Sensitivity','04   /   随机性检验'),T('Change the random basis. Keep the data fixed.','固定数据，只改变随机基底。'),T('On each Ionosphere split we hold C and the kernel width fixed, then redraw each approximation 12 times. This isolates one source of variation.','在每个雷达数据划分里，固定惩罚系数 C 和核宽，再为每个近似模型重抽 12 次。由此单独观察随机基底带来的波动。'))+
 tools(options('fold',T('Ionosphere split, first repeat','雷达数据划分，第一轮'),folds.map(f=>[f,T('Fold ','第 ')+(f+1)+T('',' 折')])))+
 layout(panel(heading(T('Score range across 12 draws','12 次得分的极差'),exportLink())+cap(T('Difference between the highest and lowest balanced accuracy, in percentage points.','最高与最低平衡准确率之差，单位为百分点。'))+divider+selected.map((a,i)=>mini(names[m[i]],band(a)/.2,fmt(100*band(a),2),series[i].color)).join('')+cap(T('Bars share a scale of 0 to 20 percentage points.','条形图统一使用 0 至 20 个百分点的刻度。'))),
 panel(heading(T('Best and worst draws','得分最高与最低的随机基底'))+table([T('Basis','基底'),T('Min','最低'),T('Mean','均值'),T('Max','最高')],selected.map((a,i)=>[names[m[i]],pct(Math.min(...a),1),pct(mean(a),1),pct(Math.max(...a),1)]))+
 note(T('The mean range over five splits is 8.43 points for RFF 128 and 4.19 for Nyström 64. The split order has no time meaning. These are descriptive ranges, not confidence intervals.','五个划分中，RFF 128 极差均值为 8.43 点，Nyström 64 为 4.19 点。划分顺序没有时间含义，极差也不是置信区间。'))),'equal');
}
function page(){return ({digits,storage,choice,maps})[state.page]()}
