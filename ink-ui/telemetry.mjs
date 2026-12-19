// SPDX-License-Identifier: AGPL-3.0-or-later
// Time in this file is monotonic milliseconds, independent of the wall clock in the header.
const finite = Number.isFinite
const clamp = v => Math.min(1,Math.max(0,v))
const ratio = pair => finite(pair?.[0]) && finite(pair[1]) && pair[1]>0 ? pair[0]/pair[1] : null
const pct = value => finite(value) && value>=0 && value<=100 ? value/100 : null
const reading = value => finite(value) && value>=0 ? value : null
export const STALE = 2500, SPAN = 12000, TRAIL = 4000
export const channels = ['gpu','vram','cpu','ram','power']

export class Telemetry {
  samples = []
  packets = []
  mode = 0
  loss = null
  guard = null
  comparison = null
  reports = []
  savedAt = -Infinity
  pressureAt = -Infinity

  sample(data, at=performance.now()){
    const watts=reading(data.watts), limit=reading(data.limit)
    const s={at, gpu:pct(data.gpu), cpu:pct(data.cpu), vram:ratio(data.vram), ram:ratio(data.ram),
      vramSize:data.vram, ramSize:data.ram, memory:pct(data.memoryBusy), watts, limit,
      tx:reading(data.pcieTx),rx:reading(data.pcieRx),
      power:watts!=null && limit>0 ? watts/limit : null, temp:reading(data.temp), mhz:reading(data.mhz)}
    const list=this.samples
    if(list.length && list.at(-1).at>=at)return
    list.push(s)
    while(list.length>96 || list[0].at < at-SPAN-STALE)list.shift()
  }

  // One short-lived particle per event type per 50 ms. The multiplicity is
  // preserved even during log bursts. Only category and time are retained.
  pulse(kind, at=performance.now()){
    const list=this.packets
    while(list.length && at-list[0].at>=TRAIL)list.shift()
    for(let i=list.length-1;i>=0 && at-list[i].at<50;i--){
      if(list[i].kind===kind){list[i].count++;return}
    }
    list.push({kind,at,count:1})
  }

  resetJob(){
    this.loss=null
    this.guard=null
    this.comparison=null
    this.reports=[]
    this.savedAt=this.pressureAt=-Infinity
  }

  pressure(now,target){
    const last=this.samples.at(-1)
    return now-this.pressureAt<4000 || !!(last && now-last.at<=STALE && finite(last.vram)
      && finite(target) && target>0 && last.vram*100>=target)
  }

  quant(event,at=performance.now()){
    if(event.checkpoint){
      this.savedAt=at
      this.pulse('save',at)
    }
    if(event.phase || event.status || event.layer)this.pulse('progress',at)
    const {calibration,report,guard}=event
    if(guard && finite(guard.kl) && guard.kl>=0 && Number.isInteger(guard.step)
       && typeof guard.accepted==='boolean')this.guard={...guard}
    if(calibration && finite(calibration.loss) && Number.isInteger(calibration.step))
      this.loss={...calibration}
    if(report && typeof report.tag==='string' && /^[\w.+-]{1,48}$/.test(report.tag)
       && [report.kl,report.top1,report.nmse].every(finite)
       && report.kl>=0 && report.nmse>=0 && report.top1>=0 && report.top1<=100){
      // A structured report may be followed by a rounded copy in the log.
      if(event.fromLog && this.comparison?.tag===report.tag)return
      const point={tag:report.tag,kl:report.kl,top1:report.top1,nmse:report.nmse}
      const prior=this.reports.findIndex(r=>r.tag===point.tag)
      if(prior>=0)this.reports.splice(prior,1)
      this.reports.push(point)
      if(this.reports.length>64)this.reports.shift()
      this.comparison=point
    }
  }
}

// The only delay is in the curves. Numeric labels always use the last raw
// reading. No extrapolation across missing readings or an interrupted stream.
export function plotSamples(samples,now,count){
  const end=now-300
  const columns=[]
  let i=0
  for(let x=0;x<count;x++){
    const time=end-SPAN*(count-1-x)/Math.max(1,count-1)
    while(i+1<samples.length && samples[i+1].at<=time)i++
    const a=samples[i], b=samples[i+1]
    if(!a || time<a.at || time-a.at>750 || (b && b.at-a.at>750 && time!==a.at)){
      columns.push(null)
      continue
    }
    if(!b || a.at===time){columns.push(a);continue}
    const t=(time-a.at)/(b.at-a.at)
    const col={}
    for(const id of channels)col[id]=finite(a[id]) && finite(b[id]) ? a[id]+(b[id]-a[id])*t : null
    columns.push(col)
  }
  return columns
}

// Two columns and four rows of addressable dots per terminal cell.
const bits=[[1,2,4,64],[8,16,32,128]]
export class Braille {
  constructor(w,h){
    this.width=w
    this.height=h
    this.cells=new Uint8Array(w*h)
  }
  dot(x,y){
    if(x<0 || y<0 || x>=this.width*2 || y>=this.height*4)return
    this.cells[(y>>2)*this.width+(x>>1)] |= bits[x&1][y&3]
  }
  row(i){
    let text=''
    for(let x=0;x<this.width;x++){
      const cell=this.cells[i*this.width+x]
      text+=cell ? String.fromCharCode(0x2800+cell) : ' '
    }
    return text
  }
}

export function series(points,field,h){
  const raster=new Braille(points.length/2,h)
  const heat=[]
  let last=null
  for(let x=0;x<points.length;x++){
    const v=points[x]?.[field]
    if(!finite(v)){last=null; continue}
    const y=Math.round((1-clamp(v))*(4*h-1))
    raster.dot(x,y)
    if(last!=null){
      const sign=Math.sign(y-last), distance=Math.abs(y-last)
      for(let i=1;i<distance;i++)raster.dot(i*2<distance?x-1:x,last+sign*i)
    }
    last=y
    heat[x>>1]=Math.max(heat[x>>1]??0,v)
  }
  // Darkness denotes missing measurements, not zero utilization.
  const glyphs='▁▂▃▄▅▆▇█'
  let strip=''
  for(let x=0;x<raster.width;x++)strip+=heat[x]==null?' ':glyphs[Math.round(clamp(heat[x])*7)]
  return {raster,strip}
}

export function particles(events,now,width){
  const raster=new Braille(width,1)
  let total=0
  const kinds=[]
  for(const pulse of events){
    const age=(now-pulse.at)/TRAIL
    if(age<0 || age>=1)continue
    total+=pulse.count
    const x=Math.round((1-age)*(width*2-1))
    const lane={progress:0,log:1,save:2,alert:3}[pulse.kind]
    raster.dot(x,lane)
    if(pulse.count>1)raster.dot(x-1,lane)
    if(pulse.count>4)raster.dot(x-2,lane)
    kinds[x>>1]=pulse.kind
  }
  return {text:raster.row(0),kinds,total}
}
