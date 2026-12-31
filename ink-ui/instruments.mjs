// SPDX-License-Identifier: AGPL-3.0-or-later
import {createElement as h, useCallback, useEffect, useState} from 'react'
import widthOf from 'string-width'
import {bg,panel,ink,soft,line,gold,mint,violet,blue,red,
  clamp,title,muted,sub,piece,split,inset,row,size,parts,chip,trim} from './cells.mjs'
import {SPAN,channels,particles,plotSamples,series,STALE} from './telemetry.mjs'

export const FPS=30
const valid=Number.isFinite
const pc=v=>valid(v)?Math.round(v*100)+'%':'—'
const metric=(v,s)=>valid(v)?Math.round(v)+s:'—'
const decimal=(v,n)=>valid(v)?v.toFixed(n):'—'
const shades=[blue,mint,gold,violet,red]
const names=['GPU','VRAM','CPU','RAM','GPU W']
const sampleLabel=(s,k)=>k==='power'?metric(s?.watts,'W'):pc(s?.[k])

// Keep the six tab targets and every form at their original terminal coordinates.
// Reserve log and control rows before fitting charts to the remaining height.
export function scopeHeight(ui,w,space){
  if(ui.tab===6)return 0
  if(!ui.telemetry?.samples.length || ui.telemetry.mode===2 || ui.tools.exportPrompt || ui.trialSave ||
     ui.editing || ui.stopping || ui.question || ui.tools.editing || ui.tools.confirming ||
     (ui.stats.missingModel && ui.tab===0)) return 0
  const reserve=[12,13,10,15,ui.tools.job?ui.tools.progress.steps.length+10:17,13][ui.tab]
  const available=space-reserve
  if(available<1)return 0
  if(ui.telemetry.mode===1 || available<5)return 1
  return Math.min(available,space>=35?10:8)
}

function compact(w,s,t){
  const metrics=channels.slice(0,w>=77?5:4).map((k,i)=>[
    sub(names[i]+' '),title(sampleLabel(s,k),shades[i]),'  '])
  if(w>=99)metrics.push(sub(metric(s?.temp,'°C')+'   '+metric(s?.mhz,' MHz')))
  const tail=s?muted('F4 '+t('scopeView')):title(t('scopeWait'),gold)
  return inset(w,panel,split(w-4,metrics,tail))
}

function heading(w,s,t,pressure){
  const start=[title('● '+t(s?'scopeLive':'scopeWait'),s?mint:gold),
    w>90?muted('  '+t('scopeRecent')):'','   ',title(metric(s?.temp,'°C'),gold)]
  const details=[[title(metric(s?.mhz,' MHz'),blue)],
    ...(w>=121?[]:[[sub('GPU '),title(metric(s?.watts,'W'),mint)]]),
    [sub(t('scopeLimit')+' '),title(metric(s?.limit,'W'),soft)],
    [sub(t('scopeBus')+' '),title(pc(s?.memory),violet)]]
  if(valid(s?.rx) && valid(s?.tx)){
    const rate=v=>v>=1e6?(v/1e6).toFixed(2)+' GB/s':(v/1e3).toFixed(1)+' MB/s'
    details.push([sub('PCIe '),piece('RX '+rate(s.rx),blue),piece('  TX '+rate(s.tx),mint)])
  }
  const end=pressure?title('! VRAM',red):muted('F4 '+t('scopeView'))
  for(const fields of details){
    if(size(parts(start,fields,end))+9>w)break
    start.push('   ',fields)
  }
  return inset(w,bg,split(w-4,start,end))
}

const ramps=new Map()
function shade(color,level){
  if(!ramps.has(color)){
    const ramp=Array.from({length:8},(_,i)=>{
      const mix=.16+i*.12
      return '#'+[1,3,5].map(j=>Math.round(parseInt(panel.slice(j,j+2),16)*(1-mix)+
        parseInt(color.slice(j,j+2),16)*mix).toString(16).padStart(2,'0')).join('')
    })
    ramps.set(color,ramp)
  }
  return ramps.get(color)[level]
}

// Merge neighboring cells with the same style before handing them to Ink.
function paint(text,colors){
  const spans=[]
  for(let i=0;i<text.length;i++){
    const c=colors[i]||line
    if(spans.at(-1)?.color===c)spans.at(-1).text+=text[i]
    else spans.push(piece(text[i],c))
  }
  return spans
}
function heat(strip,color){
  return paint(strip.replace(/[^ ]/gu,'▄'),Array.from(strip,g=>g===' '?line:shade(color,'▁▂▃▄▅▆▇█'.indexOf(g))))
}

function charts(w,h,samples,s,now,limits){
  const count=w>=121?5:4, gap=1
  const inner=w-2-gap*(count-1)
  const lines=Array.from({length:h},()=>[])
  const chartHeight=h-2
  const tables=new Map()
  for(let i=0;i<count;i++){
    const key=channels[i]
    const width=Math.floor((i+1)*inner/count)-Math.floor(i*inner/count)-2
    const amount=s?.[key+'Size']
    const target=key==='vram'?limits?.[0]:key==='ram'?limits?.[1]:undefined
    const color=valid(target) && s?.[key]*100>target?gold:shades[i]
    const label=sampleLabel(s,key)
    const extra=amount && amount[1]>0 ? (amount[0]/2**30).toFixed(1)+'/'+(amount[1]/2**30).toFixed(1)+'G'
      : key==='power' && s?.limit ? '/ '+Math.round(s.limit)+'W':''
    const showAmount=extra && width>=extra.length+label.length+names[i].length+2
    const values=[title(label,color),showAmount?sub(' '+extra):'']
    const n=width*2
    if(!tables.has(n))tables.set(n,plotSamples(samples,now,n))
    const {raster,strip}=series(tables.get(n),key,chartHeight)
    for(let y=0;y<h;y++){
      const body=y===0 ? split(width,title(names[i],soft),values)
        : y===h-1 ? heat(strip,color) : piece(raster.row(y-1),color)
      if(i)lines[y].push(piece(' ',bg,false,bg))
      lines[y].push(' ',body,' ')
    }
  }
  return lines.map(content=>row(w,panel,' ',content,' '))
}

function events(ui,w,now,trend){
  const t=ui.t, bus=ui.telemetry
  const color={alert:red,save:gold,progress:mint,log:blue}
  const loss=ui.tools.job && bus.loss
  const report=ui.tools.job && bus.comparison
  const tail=[]
  const head=[]
  if(loss && trend){
    head.push(chip(t('scopeCalibration')+' #'+loss.step,gold),sub(' '+t('scopeLoss')+' '),
      title(decimal(loss.loss,5),gold),piece('   '))
  }else if(loss)tail.push(muted(t('scopeLoss')+' #'+loss.step+' '),title(decimal(loss.loss,5),gold))
  if(!trend && report && (w>110 || !loss)){
    tail.push(sub('  '+t('scopeReport')+' '+report.tag+'  '),title('KL '+decimal(report.kl,5),violet))
    if(w>=90)tail.push(title('  Top-1 '+decimal(report.top1,2)+'%',mint))
    if(w>=140)tail.push(sub('  NMSE '+decimal(report.nmse,5)))
  }
  if(!trend && !tail.length && ui.worker && ui.speed)tail.push(title(ui.speed,mint))
  if(!trend && !tail.length && w>82)tail.push(piece('● '+t('logs'),blue),piece('   ● '+t('scopeTraffic'),mint),
    piece('   ● '+t('save'),gold),piece('   ● '+t('warn'),red))
  const key=t('scopeEvents')+' / 4s'
  const guard=ui.tools.job && bus.guard
  if(trend && guard && loss?.step===guard.step){
    const extra=[sub(t('scopeGuard')+' '),title(decimal(guard.kl,5)+' '+
      t(guard.accepted?'scopeKeep':'scopeRevert'),guard.accepted?mint:red),piece('   ')]
    if(w-size(head)-size(extra)-widthOf(key)>=22)head.push(...extra)
  }
  if(w-4-widthOf(key)-11-size(tail)<8 && report && loss)tail.length=2
  if(w-4-widthOf(key)-11-size(tail)<8)tail.length=0
  const width=w-4-widthOf(key)-11-size(tail)-size(head)
  const plot=particles(bus.packets,now,Math.max(1,width))
  const stream=paint(plot.text.replaceAll(' ','·'),plot.kinds.map(k=>color[k]))
  return inset(w,bg,split(w-4,[head,sub(key),title(String(plot.total).padStart(6),ink),'  ',stream],tail))
}

// Bins contain observed values only. A narrower terminal takes the maximum
// in each bin so a single error spike remains visible after a resize.
function mapRow(w,label,values,range,color,end){
  const n=Math.min(values.length,w-8-size(parts(label,end)))
  if(n<4)return inset(w,panel,split(w-4,label,end))
  let strip=''
  const colors=[]
  for(let i=0;i<n;i++){
    const a=Math.floor(i*values.length/n), b=Math.floor((i+1)*values.length/n)
    let peak=null
    for(let j=a;j<b;j++)if(valid(values[j]))peak=Math.max(peak??0,values[j])
    const v=peak===null ? null : clamp(peak/range,0,1)
    strip+=v===null?'·':'▁▂▃▄▅▆▇█'[Math.round(v*7)]
    colors.push(v===null?line:shade(color,Math.round(v*5)+2))
  }
  return inset(w,panel,split(w-4,[label,'  ',paint(strip,colors)],end))
}

// One measured point per candidate. Sparklines are independently scaled.
export function qualityTrack(w,history,t){
  const groups=[['KL','kl',violet],['Top-1','top1',mint],['NMSE','nmse',blue]]
  const latest=history.at(-1)
  const badge=chip(t('scopeReport')+' #'+history.length,violet)
  // Reserve the numbers first. Drop sparklines and arrows before shortening a tag.
  const available=w-4-size([badge])-3-4
  const fields=groups.map(([label,key,color])=>{
    const value=latest[key]
    const text=key==='top1'?decimal(value,2)+'%':decimal(value,w>=80?5:3)
    return [sub(label+' '),title(text,color)]
  })
  const spare=available-size(fields.flat())
  const tag=trim(latest.tag,spare)
  const extra=Math.floor((spare-widthOf(tag))/groups.length)
  const lineParts=[badge,' ',title(tag,violet),'  ']
  for(const [i,[,key,color]] of groups.entries()){
    const value=latest[key]
    const previous=history.at(-2)?.[key]
    const change=valid(previous)?Math.sign(value-previous):0
    const arrow=change>0?'↗':change<0?'↘':'→'
    const better=key==='top1'?change>0:change<0
    const spans=fields[i]
    if(valid(previous) && extra>=2)spans.push(piece(' '+arrow,change?(better?mint:gold):soft))
    const room=Math.min(32,extra-3)
    if(room>=2 && history.length>1){
      const values=history.slice(-room).map(item=>item[key])
      const lo=Math.min(...values),hi=Math.max(...values)
      const spark=values.map(v=>hi===lo?'▄':'▁▂▃▄▅▆▇█'[Math.round(7*(v-lo)/(hi-lo))]).join('')
      spans.push(' ',piece(spark,color))
    }
    if(i)lineParts.push('  ')
    lineParts.push(spans)
  }
  return inset(w,panel,lineParts)
}

function context(ui,w,now){
  const tool=ui.tools,t=ui.t
  if(tool.job && tool.progress){
    const p=tool.progress
    const label=title(t('qp'+p.phase)+'  ',mint)
    const suffix=title('  '+Number((100*p.fraction).toFixed(1))+'%',gold)
    const count=p.count || ''
    const cells=w-4-size(parts(label,suffix))-widthOf(count)-3
    const fill=clamp(Math.floor(cells*p.fraction),0,Math.max(0,cells))
    const bar=[]
    const age=now-(p.activity??-Infinity)
    if(fill>=3 && age>=0 && age<3400){
      const head=Math.floor(((now%2100)/2100)*(fill+5))-3
      for(let x=0;x<fill;x++){
        const d=Math.abs(x-head)
        const color=d===0?ink:d<3?'#AAFFEA':mint
        if(bar.at(-1)?.color===color)bar.at(-1).text+='━'
        else bar.push(piece('━',color))
      }
    }else bar.push(piece('━'.repeat(fill),mint))
    return inset(w,panel,split(w-4,[label,sub(count),'  ',bar,
      piece('─'.repeat(Math.max(0,cells-fill)),line)],suffix))
  }
  const file=ui.tab===4?tool.repair:ui.tab===5?tool.file:null
  if(file?.layerNmse?.length){
    const peak=Math.max(...file.layerNmse)
    return mapRow(w,title(t('scopeLayers'),blue),file.layerNmse,peak||1,mint,sub('max '+decimal(peak,5)))
  }
  const scores=ui.study.scores
  if((ui.tab===0 || ui.tab===1) && scores.length){
    const subset=scores.slice(-Math.min(120,w-36))
    const values=subset.map(r=>r[2])
    const max=Math.max(...values)
    return mapRow(w,title('KL  #'+subset[0][0]+'–'+subset.at(-1)[0],violet),values,max||1,violet,
      sub('max '+decimal(max,5)))
  }
  return null
}

export function scopeRows(ui,w,height,now=performance.now()){
  if(height<=0)return []
  const list=ui.telemetry.samples
  const sample=list.at(-1)
  const current=sample && now-sample.at<=STALE?sample:null
  if(height<5)return [compact(w,current,ui.t)]
  const history=ui.telemetry.reports
  const showHistory=ui.tab===4 && height>=7 && history.length>0 && w>=68 &&
    (ui.tools.job || ui.tools.progress && ui.tools.displayedProgress===ui.tools.progress)
  const bottom=height>=6?[events(ui,w,now,showHistory)]:[]
  if(showHistory)bottom.push(qualityTrack(w,history,ui.t))
  const detail=height>=7 && context(ui,w,now)
  if(detail)bottom.push(detail)
  const limits=ui.safe||ui.stats.limits
  return [heading(w,current,ui.t,ui.telemetry.pressure(now,limits?.[0])),
    ...charts(w,height-bottom.length-1,list,current,now,limits),...bottom]
}

// Separate clock for the instrumentation island. Deadlines are monotonic.
// Skip missed frames under backpressure instead of replaying them on the console.
export function frameClock(draw,clock=()=>performance.now(),schedule=setTimeout,cancel=clearTimeout){
  const step=1000/FPS
  let due=clock()+step, timer, active=true
  function arm(){
    timer=schedule(()=>{
      if(!active)return
      const now=clock()
      if(now>=due-.5){
        draw(now)
        due+=step*Math.max(1,1+Math.floor((clock()-due)/step))
      }
      if(active)arm()
    },Math.max(1,Math.ceil(due-clock())))
  }
  arm()
  return ()=>{active=false;cancel(timer)}
}

// Both animated regions share a deadline so Ink can flush them in one frame.
const listeners=new Set()
let stopClock
function useFrame(quiet){
  const [now,setNow]=useState(()=>performance.now())
  useEffect(()=>{
    let lastPaint=0
    const tick=time=>{
      if(!quiet(time) || time-lastPaint>=240){
        lastPaint=time
        setNow(time)
      }
    }
    listeners.add(tick)
    if(!stopClock)stopClock=frameClock(time=>{
      if(!process.stdout.writableNeedDrain)for(const callback of listeners)callback(time)
    })
    return ()=>{
      listeners.delete(tick)
      if(!listeners.size){stopClock();stopClock=null}
    }
  },[quiet])
  return now
}

export function LiveLayers({canvas,Line}){
  const now=useFrame(canvas.quiet)
  return canvas.draw(now).map((data,i)=>h(Line,{key:i,data}))
}

export function LiveScope({ui,w,height,Line}){
  const now=useFrame(useCallback(time=>{
    const last=ui.telemetry.samples.at(-1)
    return height===1 || !last || time-last.at>SPAN+STALE
  },[ui,height]))
  return scopeRows(ui,w,height,now).map((data,i)=>h(Line,{key:i,data}))
}
