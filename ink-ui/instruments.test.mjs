// SPDX-License-Identifier: AGPL-3.0-or-later
import test from 'node:test'
import assert from 'node:assert/strict'
import width from 'string-width'
import {Telemetry, Braille, plotSamples, series, particles, TRAIL} from './telemetry.mjs'
import {scopeHeight,scopeRows,frameClock} from './instruments.mjs'
import {Session} from './session.mjs'
import {QuantProgress,layerAt} from './quant-progress.mjs'
import {layerRows} from './layer-field.mjs'
import {Screen,tabAt} from './view.mjs'
import {translator,languages} from './i18n.mjs'

const G=2**30
const sample={gpu:60,cpu:45,vram:[13*G,24*G],ram:[30*G,64*G],temp:53,watts:84,limit:95,mhz:1734,memoryBusy:37}
const now=30000
const uiForTest=()=>{
  const ui=new Session()
  ui.tools.refresh=()=>{}
  ui.ready=true
  ui.stats={formats:[{profile:'IQ2_S',rco:true,bpw:2.75,sub:'IQ2_S'}],sources:[],ggufs:[],limits:[90,90]}
  ui.tools.format='IQ2_S'
  ui.study.scores=Array.from({length:80},(_,i)=>[i+1,(100-i)+'/314',i/1000])
  for(let i=0;i<=60;i++)ui.telemetry.sample({...sample,gpu:(i*11)%101},now-(60-i)*250)
  return ui
}
const txt=row=>row.spans.map(s=>s.text).join('')
const lines=(ui,columns=140,rows=38)=>Screen({ui,columns,rows,frameTime:now}).props.children.map(x=>txt(x.props.data))

test('hardware and event streams stay bounded and do not infer missing sensors',()=>{
  const bus=new Telemetry()
  for(let n=0;n<1000;n++){
    bus.sample({cpu:0},n*250)
    for(let i=0;i<10;i++)bus.pulse('log',n*250)
  }
  assert.ok(bus.samples.length<=96 && bus.packets.length<=16)
  const last=bus.samples.at(-1)
  assert.equal(last.gpu,null)
  assert.equal(last.cpu,0)
  assert.equal(last.power,null)
  assert.equal(particles(bus.packets,last.at,75).total,160)
  assert.equal(particles(bus.packets,last.at+TRAIL,75).total,0)
  const p=particles([{at:100,count:1,kind:'progress'}],300,80)
  assert.ok(p.text.trim())
  assert.notEqual(p.text,particles([{at:100,count:1,kind:'progress'}],1200,80).text)
})

test('Braille layout, real time interpolation, cold start and sample gaps',()=>{
  const plot=new Braille(1,1)
  for(let x=0;x<2;x++)for(let y=0;y<4;y++)plot.dot(x,y)
  assert.equal(plot.row(0),'⣿')
  const bus=new Telemetry()
  bus.sample({gpu:20},10000)
  bus.sample({gpu:80},10250)
  assert.equal(plotSamples(bus.samples,10425,4).at(-1).gpu,.5)
  assert.equal(plotSamples(bus.samples,10200,4).at(-1),null)
  bus.sample({gpu:95},17500)
  assert.equal(plotSamples(bus.samples,15900,4).at(-1),null)
  const blank=series([null,null,null,null],'gpu',2)
  assert.equal(blank.strip,'  ')
  assert.equal(blank.raster.row(1),'  ')
})

test('frame clock skips backlogs and cancels its timer on unmount',()=>{
  let t=0,next,count=0
  const stop=frameClock(()=>count++,()=>t,(fn,delay)=>{next={fn,delay};return next},h=>{assert.equal(h,next);next=null})
  while(t+next.delay<=1000){t+=next.delay;next.fn()}
  assert.ok(count===29 || count===30)
  const before=count
  t+=900;next.fn()
  assert.equal(count,before+1)
  stop()
  assert.equal(next,null)
})

test('calibration and holdout metrics stay separate, including across jobs',()=>{
  const ui=uiForTest(), q=ui.tools.progress=new QuantProgress({quality:'refine'})
  ui.tab=4;ui.tools.job={};ui.tools.selectedQuality='refine'
  q.status='running'
  const take=line=>q.observe(line,d=>ui.telemetry.quant(d))
  take('GGUF · scale KL 1/8 · calibration loss (pre-update) 1.153284 nats · 32,000 positions / 512,000 tokens')
  take('Refine · round-1-scale · selection KL 1.2456337 · keep previous')
  assert.equal(ui.telemetry.comparison,null)
  take('Refine · round-1-scale · report KL 1.5700000 nats · P95 7.20 · Top-1 65.300% (8,105/12,400) · mean layer NMSE 5.25e-2')
  take('HERETIC-QUANT {"phase":"Refine","done":4,"total":8,"detail":"BWD 1-4/500 · 35/60"}')
  assert.equal(ui.telemetry.loss.loss,1.153284)
  assert.equal(ui.telemetry.comparison.nmse,.0525)
  const text=lines(ui,165,49).join('\n')
  for(const s of ['1.15328','1.57000','65.30%','0.05250','35/60','BWD ←','◆'])assert.ok(text.includes(s),s)
  ui.telemetry.resetJob()
  assert.equal(ui.telemetry.loss,null)
  assert.equal(ui.telemetry.comparison,null)
})

test('the header follows model metadata even when the study does not change',()=>{
  const ui=uiForTest()
  ui.study.precision='BF16'
  const path='D:\\Heretic\\models'
  for(const modelLabel of ['Gemma 4 31B IT','Qwen4 35B A3B','—']){
    ui.accept({...ui.stats,model:path,modelLabel})
    for(const [columns,rows] of [[140,38],[80,26],[59,15]]){
      const header=lines(ui,columns,rows).slice(0,rows<20?1:4).join('\n')
      assert.ok(header.includes(modelLabel),header)
      assert.ok(header.includes('BF16'),header)
      assert.equal(header.includes('Gemma'),modelLabel.startsWith('Gemma'))
      assert.ok(!header.includes(path))
    }
  }
  ui.accept({...ui.stats,modelLabel:'테스트 모델 '.repeat(24)})
  assert.equal(width(lines(ui,100,26)[0]),99)
  assert.ok(lines(ui,100,26)[0].includes('…'))
})

test('seven screens and navigation remain aligned in all locales and compact mode',()=>{
  const ui=uiForTest()
  ui.bank.refresh=async()=>{}
  for(const lang of languages){
    ui.t=translator(lang)
    for(const [columns,rows] of [[59,15],[64,23],[80,26],[100,29],[120,30],[122,36],[151,45],[210,62]]){
      for(let i=0;i<7;i++){
        ui.setTab(i)
        ui.telemetry.mode=0
        const text=lines(ui,columns,rows)
        assert.equal(text.length,rows-1)
        assert.ok(text.every(v=>width(v)===columns-1),lang+' '+columns+' '+rows+' '+i)
        const nav=text.findIndex(v=>/^\s+0.*1.*2.*3.*4.*5.*6.*7/u.test(v))
        assert.ok(nav>=0)
        assert.equal(tabAt(ui,columns,rows,3,nav+1),0)
        if(rows>=36 && i!==6){
          assert.match(text.join(''),/[\u2801-\u28ff]/u)
          assert.ok(text.join('').includes('95W'))
        }
      }
    }
  }
  ui.setTab(0)
  ui.telemetry.mode=1
  assert.equal(scopeHeight(ui,140,45),1)
  ui.telemetry.mode=2
  assert.equal(scopeHeight(ui,140,45),0)
  ui.telemetry.mode=0
  ui.tools.exportPrompt={disk:true}
  assert.equal(scopeHeight(ui,140,45),0)
})

test('active high quality job keeps the full stage list, current layer and both progress values',()=>{
  const ui=uiForTest()
  ui.setTab(4)
  ui.tools.selectedQuality='high'
  ui.tools.job={}
  const q=ui.tools.progress=new QuantProgress({quality:'high',mixed:true})
  q.status='running'
  q.observe('GSQ · joint 36/60 · cuda × 1')
  for(const language of languages){
    ui.t=translator(language)
    for(const [w,h] of [[59,15],[74,21],[80,24],[98,26],[120,30],[166,50]]){
      const text=lines(ui,w,h).join('\n')
      for(const name of q.steps)assert.ok(text.includes(ui.t('qp'+name)),language+' '+w+' '+name)
      for(const value of ['60%','36/60','73.3%'])assert.ok(text.includes(value),language+' '+w+' '+value)
    }
  }
})

test('batched positions advance one layer at a time, without predicting unreported work',()=>{
  const q=new QuantProgress({quality:'refine'})
  const visit=(phase,window,layer,at)=>q.observe('HERETIC-QUANT '+JSON.stringify(
    {phase:'Refine',done:1,total:8,detail:phase+' '+window+'/500 · '+layer+'/60'}),null,at)
  visit('FWD','1-4',1,100)
  visit('FWD','1-4',10,1000)
  const seen=new Set()
  for(let i=0;i<40;i++)seen.add(Math.floor(layerAt(q.motion,1000+i*1000/30)))
  assert.deepEqual([...seen],[1,2,3,4,5,6,7,8,9,10])
  assert.equal(layerAt(q.motion,50000),10)
  assert.equal(q.count,'1/8 · FWD 1-4/500 · 10/60')
  visit('FWD','1-4',20,3000)
  const cursor=layerAt(q.motion,3100)
  visit('FWD','1-4',22,3100)
  assert.equal(layerAt(q.motion,3100),cursor)
  visit('BWD','1-4',1,3120)
  assert.equal(layerAt(q.motion,3120),1)
  assert.deepEqual(q.pulses,[3120])
  visit('BWD','1-4',45,3200)
  visit('BWD','5-8',2,3350)
  assert.equal(layerAt(q.motion,3350),2)
  assert.equal(q.fraction,.125)
  q.finish(130)
  assert.equal(q.motion,null)
})

test('the layer orb follows worker signals and fresh hardware, and leaves the logs in place',()=>{
  const ui=uiForTest()
  ui.setTab(4)
  const q=ui.tools.progress=new QuantProgress({quality:'refine'})
  ui.tools.job={}
  ui.tools.selectedQuality='refine'
  q.status='running'
  q.observe('HERETIC-QUANT {"phase":"Refine","done":1,"total":8,"detail":"BWD 5-8/500 · 10/60"}',null,now-290)
  const area=(time,bus=ui.telemetry)=>layerRows(q,bus,28,14,time).map(spans=>txt({spans})).join('\n')
  const noWires=new Telemetry()
  const dots=s=>s.split('\n').slice(5).join('\n')
  assert.notEqual(dots(area(now)),dots(area(now,noWires)))
  assert.equal(dots(area(now+1100)),dots(area(now+1100,noWires)))
  assert.equal(area(now+4000),area(now+4000,noWires))
  assert.match(area(now),/◆■■■■■■■■■/u)
  ui.logs.add('unchanged log','TUI')
  for(const lang of languages){
    ui.t=translator(lang)
    for(const [w,h] of [[59,15],[80,26],[120,30],[138,38],[166,50],[212,70]]){
      const rows=lines(ui,w,h)
      assert.equal(rows.length,h-1)
      assert.ok(rows.every(row=>width(row)===w-1))
      assert.ok(rows.join('').includes('unchanged log'))
      if(h>=30)assert.match(rows.join('\n'),/│.*CPU 45%.*VRAM 54%/u)
    }
  }
  ui.telemetry.mode=2
  assert.doesNotMatch(lines(ui,140,50).join('\n'),/│.*CPU 45%.*VRAM 54%/u)
})

test('RCO layer updates leave step counts intact and limit overlapping pulses',()=>{
  const q=new QuantProgress({quality:'high',mixed:true})
  q.move('Kl',.25,'8/32')
  for(let i=1;i<=60;i++)
    assert.equal(q.observe('HERETIC-QUANT '+JSON.stringify({layer:['BWD',i,60]}),null,now+25*i),true)
  assert.equal(q.fraction,.25)
  assert.equal(q.count,'8/32')
  assert.equal(q.motion.target,60)
  assert.ok(q.pulses.length>1 && q.pulses.length<=8)
  q.observe('HERETIC-QUANT {"layer":["FWD",1,60]}',null,now+2000)
  assert.equal(q.motion.target,1)
  assert.equal(q.pulses.length,1)
})

test('the calibration step stays separate from the labelled baseline and candidate metrics',()=>{
  const ui=uiForTest(), bus=ui.telemetry
  ui.tab=4
  ui.tools.job={}
  ui.tools.progress=new QuantProgress({quality:'refine'})
  bus.quant({calibration:{step:2,loss:1.15866}},now)
  for(const [i,tag] of ['baseline','round-1-scale','round-1-iq-scale'].entries()){
    bus.quant({report:{tag,kl:1.630205,top1:64.3352,nmse:.06193}},now)
    for(const lang of languages){
      ui.t=translator(lang)
      for(const w of [68,80,98,142,192]){
        const rows=scopeRows(ui,w,8,now).map(txt)
        assert.equal(rows.length,8)
        assert.ok(rows.every(s=>width(s)===w))
        const loss=rows.find(s=>s.includes('1.15866'))
        assert.ok(loss?.includes(ui.t('scopeLoss')) && loss.includes('#2'))
        assert.ok(!loss.includes(tag))
        const report=rows.find(s=>s.includes(ui.t('scopeReport')+' #'+(i+1)))
        assert.ok(report?.includes(tag),lang+' '+w+' '+report)
        assert.match(report,/KL 1\.630.*Top-1 64\.34%.*NMSE 0\.06/)
        assert.ok(!report.includes(ui.t('scopeLoss')))
      }
    }
  }
})

test('fixed-set rollback and calibration do not replace the benchmark point',()=>{
  const ui=uiForTest(),bus=ui.telemetry
  ui.tab=4;ui.tools.job={}
  ui.tools.progress=new QuantProgress({quality:'refine'})
  bus.quant({report:{tag:'baseline',kl:1.23,top1:67,nmse:.02}},now)
  for(const accepted of [false,true]){
    const data={calibration:{step:1,loss:.46},guard:{step:1,kl:.78,accepted}}
    ui.tools.progress.observe('HERETIC-QUANT '+JSON.stringify(data),e=>bus.quant(e,now),now)
    for(const language of languages){
      ui.t=translator(language)
      const rows=scopeRows(ui,142,8,now).map(txt)
      assert.ok(rows.some(r=>r.includes(ui.t('scopeGuard')) && r.includes('0.78000') &&
        r.includes(ui.t(accepted?'scopeKeep':'scopeRevert'))))
      for(const w of [68,80,98,142,192])assert.ok(scopeRows(ui,w,8,now).map(txt).every(s=>width(s)===w))
    }
  }
  assert.equal(bus.reports.length,1)
  assert.equal(bus.comparison.tag,'baseline')
  bus.resetJob()
  assert.equal(bus.guard,null)
})

test('only report points feed sparklines, with no log duplicates and no cross-job history',()=>{
  const ui=uiForTest(),bus=ui.telemetry
  ui.tab=4;ui.tools.job={}
  const p=ui.tools.progress=new QuantProgress({quality:'refine'})
  p.status='running'
  const consume=text=>p.observe(text,event=>bus.quant(event,now),now)
  consume('HERETIC-QUANT {"report":{"tag":"baseline","kl":0.8567,"top1":69.32,"nmse":0.113}}')
  consume('Refine · baseline · report KL 0.8567000 nats · P95 3 · Top-1 69.320% (100/145) · mean layer NMSE 0.113')
  consume('GGUF · scale KL 2/8 · calibration loss (pre-update) 1.567 nats')
  consume('GGUF · first · selection KL 0.001 · top-1 97.3%')
  consume('HERETIC-QUANT {"report":{"tag":"block_joint","kl":0.76,"top1":70.01,"nmse":0.111}}')
  assert.equal(bus.reports.length,2)
  const chart=scopeRows(ui,142,8,now).map(txt).find(v=>v.includes('NMSE'))
  assert.match(chart,/KL 0.76000 ↘ █▁.*Top-1 70.01% ↗ ▁█.*NMSE 0.11100 ↘ █▁/u)
  for(let i=0;i<70;i++)bus.quant({report:{tag:'trial-'+i,kl:.5,top1:75,nmse:.1}})
  assert.equal(bus.reports.length,64)
  bus.resetJob()
  assert.equal(bus.reports.length,0)
})

test('idle globe, worker orbit reversal, checkpoint wave, memory warning and completion',()=>{
  const ui=uiForTest(),bus=ui.telemetry
  ui.setTab(4)
  const idle=lines(ui,142,42).map(s=>s.split('│').at(-1))
  assert.ok(idle.some(s=>s.includes('CPU 45%') && s.includes('VRAM 54%')))
  assert.ok(idle.some(s=>/[\u2801-\u28ff]/u.test(s)))
  const q=new QuantProgress({quality:'high',mixed:true})
  q.status='running'
  const view=(when,limit=90)=>layerRows(q,bus,32,16,when,limit)
  q.observe('HERETIC-QUANT {"layer":["FWD",1,60]}',null,now-400)
  const angle=q.angle(now)
  assert.ok(angle>0)
  q.observe('HERETIC-QUANT {"layer":["BWD",1,60]}',null,now)
  assert.equal(q.angle(now),angle)
  assert.ok(q.angle(now+100)<angle)
  const withoutWave=view(now+250)
  q.observe('HERETIC-QUANT {"checkpoint":true}',data=>bus.quant(data,now),now)
  assert.equal(bus.savedAt,now)
  assert.notDeepEqual(view(now+250),withoutWave)
  assert.ok(bus.pressure(now,50))
  assert.ok(view(now,50).flat().some(s=>s.text==='! VRAM '))
  assert.ok(!bus.pressure(now+3000,50))
  bus.sample({...sample,pcieTx:5e6,pcieRx:2e6},now+1)
  assert.match(scopeRows(ui,177,8,now+10).map(txt).join('\n'),/PCIe RX 2.00 GB\/s  TX 5.00 GB\/s/u)
  q.finish(0)
  assert.equal(q.status,'done')
  assert.deepEqual(view(now+1350),view(now+1666))
  assert.ok(view(now+1666).slice(1).flat().some(s=>s.color==='#54DFC2'))
})

test('stale values drop out and charts move without mutating history or progress',()=>{
  const ui=uiForTest(), initial=JSON.stringify(ui.telemetry)
  const render=t=>scopeRows(ui,140,9,t).map(txt).join('\n')
  assert.match(render(now).split('\n').at(-1),/▁+▂+▃+▄+▅+▆+▇+█+/u)
  assert.notEqual(render(now),render(now+130))
  assert.ok(!render(now+3000).includes('95W'))
  assert.equal(JSON.stringify(ui.telemetry),initial)
  ui.tab=5
  ui.tools.fileId='f'
  ui.stats.ggufs=[{id:'f',layerNmse:[0,0.01,0.03,0.05]}]
  assert.match(render(now).split('\n').at(-1),/▁▂▅█/u)
  assert.ok(render(now).includes('0.05000'))
})
