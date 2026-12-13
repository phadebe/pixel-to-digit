const $=s=>document.querySelector(s),nav=$('nav'),links=[...nav.children],input=$('.search input'),active=$('.active')
$('#menu').onclick=()=>document.body.classList.toggle('open')
$('main').onclick=()=>document.body.classList.remove('open')
function marks(){links.forEach(a=>a.classList.toggle('saved',!!localStorage[a.pathname]));$('#mark').setAttribute('aria-pressed',active.classList.contains('saved'))}
$('#mark').onclick=()=>{localStorage[active.pathname]=localStorage[active.pathname]?'':'1';marks()};marks()
const data=fetch('search.json').then(r=>r.json())
input.oninput=async()=>{let all=await data,v=input.value.trim().toLowerCase();links.forEach((a,i)=>{a.hidden=!all[i].slice(1).join(' ').toLowerCase().includes(v);a.style.display=a.hidden?'none':'';a.href=all[i][0]+(v?'?find='+encodeURIComponent(v)+'#:~:text='+encodeURIComponent(v):'')});$('h4').textContent=links.every(a=>a.hidden)?'No results':v?'Matching chapters':'Contents'}
document.onkeydown=e=>{if(e.key=='/'&&e.target!==input){e.preventDefault();document.body.classList.add('open');input.focus()}if(e.key=='Escape'){input.value='';input.oninput();input.blur();document.body.classList.remove('open')}if(e.key=='Enter'&&e.target===input)links.find(a=>!a.hidden)?.click()}
document.querySelectorAll('pre button').forEach(b=>b.onclick=async()=>{await navigator.clipboard.writeText(b.nextElementSibling.textContent);b.textContent='Copied';setTimeout(()=>b.textContent='Copy',1300)})
const f=(x,n=2)=>x.toFixed(n),pct=x=>f(x*100,1)+'%',seq=n=>Array.from({length:n},(_,i)=>i)
function graph(fn,l,r,max,x,extra=''){
 const X=u=>20+440*(u-l)/(r-l),Y=u=>180-165*u/max
 return '<svg viewBox="0 0 480 205" role="img"><path stroke="#bcbcca" fill="none" d="M20 10V180H460"/><polyline fill="none" stroke="#6852bf" stroke-width="2.6" points="'+seq(201).map(i=>{let u=l+i*(r-l)/200;return X(u)+','+Y(fn(u))}).join(' ')+'"/>'+ (x==null?'':'<circle fill="#e38035" cx="'+X(x)+'" cy="'+Y(fn(x))+'" r="5"/>')+extra+'<g font-size="12" text-anchor="middle"><text x="20" y="199">'+l+'</text><text x="460" y="199">'+r+'</text></g></svg>'
}
function lab(id,title,items,calc){
 let el=$('#lab'+id);if(!el)return
 el.innerHTML='<h3>'+title+'</h3>'+items.map(([name,min,max,step,v])=>'<label>'+name+'<input type=range min="'+min+'" max="'+max+'" step="'+step+'" value="'+v+'"><output></output>'+(id===238?'<meter min="0" max="1"></meter><b style="width:55px"></b>':'')+'</label>').join('')+'<div></div><button>Reset example</button>'
 let sliders=[...el.querySelectorAll('input')]
 function update(){el.querySelector('div').innerHTML=calc(...sliders.map(x=>{x.nextSibling.textContent=x.value;return +x.value}))}
 el.oninput=update;el.querySelector('button').onclick=()=>{sliders.forEach(x=>x.value=x.defaultValue);update()};update()
}
lab(156,'Understanding statistical dispersion',[['Standard deviation',.5,3,.1,1]],s=>graph(x=>Math.exp(-x*x/(2*s*s))/(s*Math.sqrt(2*Math.PI)),-6,6,.81,0)+'Illustrative normal distribution. The mean stays constant as the data becomes more or less dispersed.')
lab(172,'Interactive standardisation',[['Original value (x)',0,255,1,150],['Feature mean (μ)',0,255,1,100],['Standard deviation (σ)',1,120,1,50]],(x,m,s)=>'<p>z = ('+x+' − '+m+') / '+s+' = <b>'+f((x-m)/s)+'</b></p>'+(x===m?'The value equals the mean.':'The value is '+f(Math.abs(x-m)/s)+' standard deviations '+(x>m?'above':'below')+' the mean.'))
const sigmoid=x=>1/(1+Math.exp(-x))
lab(224,'The sigmoid function',[['Linear score',-8,8,.1,0]],z=>graph(sigmoid,-8,8,1,z)+'Estimated probability <b>'+f(sigmoid(z)*100)+'%</b> · Class at threshold 0.5 <b>'+Number(z>=0)+'</b>')
lab(238,'How your classifier chooses a digit',[0,1,0,1,0,1,0,4,0,2].map((x,i)=>['Digit '+i,-5,8,.1,x]),(...z)=>{let sum=z.reduce((s,x)=>s+Math.exp(x),0);document.querySelectorAll('meter').forEach((m,i)=>{m.value=Math.exp(z[i])/sum;m.nextSibling.textContent=pct(m.value)});return 'Predicted digit (first maximum in a tie) <b>'+z.indexOf(Math.max(...z))+'</b><p>Adjust any class score to see the competing probabilities change.</p>'})
lab(266,'Cross-entropy loss',[['True class probability',.01,1,.01,.5]],p=>graph(x=>-Math.log(x),.01,1,5,p)+'Loss = −log('+p+') = <b>'+f(-Math.log(p))+'</b>')
lab(282,'Why the learning rate matters',[['Learning rate (α)',0,1.25,.01,.2]],a=>{let J=i=>6.25*(1-2*a)**(2*i);return graph(x=>J(Math.floor(x))+(J(Math.ceil(x))-J(Math.floor(x)))*(x%1),0,8,Math.max(6.25,J(8)),8)+'Initial loss 6.250 · Loss after 8 updates <b>'+f(J(8),3)+'</b><p>'+(a>1?'The updates diverge.':a===1||!a?'Loss stays constant.':a>.5?'The parameter oscillates towards the minimum.':'The parameter approaches the minimum.')+'</p>Demonstration using J(w) = w², not the actual MNIST optimiser.'})
lab(390,'MNIST memory calculator',[['Data type index',0,3,1,3]],i=>{let bytes=54880000*2**i;return '70,000 × 784 = 54,880,000 feature values<p>'+['uint8','float16','float32','float64'][i]+' · '+2**i+' bytes per value</p><b>'+f(bytes/1048576)+' MiB</b><p>'+bytes.toLocaleString('en-US')+' bytes, excluding labels, metadata and temporary arrays.</p>'})
lab(449,'Classification threshold',[['Threshold',0,1,.01,.5]],v=>{let tp=[.1,.34,.6,.76,.94].filter(x=>x>=v).length,fp=[.19,.43,.51,.64,.83].filter(x=>x>=v).length;return '<table><tr><th>Actual</th><th>Predicted positive</th><th>Predicted negative</th></tr><tr><td>Positive</td><td>TP '+tp+'</td><td>FN '+(5-tp)+'</td></tr><tr><td>Negative</td><td>FP '+fp+'</td><td>TN '+(5-fp)+'</td></tr></table><p>Precision <b>'+(tp+fp?pct(tp/(tp+fp)):'undefined')+'</b> · Recall <b>'+pct(tp/5)+'</b></p>Cases at or above the threshold are predicted positive. These ten scores are illustrative.'})
if($('#lab211')){
 let el=$('#lab211'),ys=[8,6,8,5,7,4,5,3,5,2],drag=-1
 el.innerHTML='<h3>Linear regression</h3><select aria-label="Fit"><option>Intercept</option><option>Through origin</option></select> <select aria-label="Focus"><option>Residuals</option><option>Data</option><option>Line</option><option>Predictions</option></select><div style="touch-action:none"></div>Drag a point vertically to refit the line.<br><button>Generate new data</button>'
 let plot=el.querySelector('div'),[fit,focus]=el.querySelectorAll('select')
 function render(){
 let sum=fn=>ys.reduce((s,y,i)=>s+fn(i+1,y),0),avg=sum((x,y)=>y)/10,m=fit.selectedIndex?0:5.5,k=sum((x,y)=>(x-m)*y)/sum(x=>(x-m)**2),b=m?avg-k*m:0,line=x=>b+k*x,r=1-sum((x,y)=>(y-line(x))**2)/sum((x,y)=>(y-avg)**2),mode=focus.selectedIndex
 plot.innerHTML=graph(line,0,11,10,null,ys.map((y,i)=>{let x=60+40*i,Y=180-y*16.5,p=180-line(i+1)*16.5;return (mode===0?'<path stroke="#dc8553" d="M'+x+' '+Y+'V'+p+'"/>':mode===3?'<circle cx="'+x+'" cy="'+p+'" r="5" fill="orange"/>':'')+'<circle data-index="'+i+'" cx="'+x+'" cy="'+Y+'" r="7" fill="#247e87" style="cursor:ns-resize"/>'}).join(''))+'ŷ = '+f(b)+(k<0?' − ':' + ')+f(Math.abs(k))+'x · R² = '+f(r)
 if(mode===1)plot.querySelector('polyline').remove()
 }
 plot.onpointerdown=e=>{if(e.target.dataset.index!=null){drag=+e.target.dataset.index;plot.setPointerCapture(e.pointerId)}}
 plot.onpointermove=e=>{if(drag<0)return;let mat=plot.firstChild.getScreenCTM();ys[drag]=Math.min(10,Math.max(0,(180-(e.clientY-mat.f)/mat.d)/16.5));render()}
 plot.onlostpointercapture=()=>drag=-1;el.onchange=render;el.querySelector('button').onclick=()=>{ys=seq(10).map(i=>6-i*.35+Math.random()*3);render()};render()
}
