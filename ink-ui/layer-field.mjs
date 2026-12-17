// SPDX-License-Identifier: AGPL-3.0-or-later
import {Braille,STALE} from './telemetry.mjs'
import {layerAt} from './quant-progress.mjs'
import {clamp,fit,split,sub,title,piece,blue,mint,faint,gold,line,ink,violet,red} from './cells.mjs'

const tau=2*Math.PI
const pct=v=>Number.isFinite(v)?Math.round(100*v)+'%':'—'
const {sin,cos}=Math
const tone=(a,b,t)=>'#'+[1,3,5].map(i=>Math.round(
  parseInt(a.slice(i,i+2),16)*(1-t)+parseInt(b.slice(i,i+2),16)*t
).toString(16).padStart(2,'0')).join('')
const ramp=c=>Array.from({length:7},(_,i)=>i===6?c:i===0?line:tone(line,c,i/6))
const forward=ramp(blue),reverse=ramp(violet),visited=ramp(mint),fire=ramp(gold)
const cpuColors=[line,faint,blue,ink],vramColors=[line,faint,mint,ink]

// A single raster with depth and emissive highlights per terminal cell.
// Keep palette sizes fixed so long jobs never grow the Ink style cache.
function globe(w,h,pos,phase,pulses,now,sample,fx){
  const screen=new Braille(w,h)
  const colors=new Array(w*h),priority=new Uint8Array(w*h)
  const cx=w-.5,cy=h*2-.5
  const r=Math.min(cy*.86,w*.53)
  const {active,complete,idle,warning,wave,back}=fx
  const palette=complete?visited:back?reverse:forward
  const accent=complete?mint:back?violet:blue
  function dot(x,y,color,depth){
    x=Math.round(x);y=Math.round(y)
    if(x<0 || y<0 || x>=2*w || y>=4*h)return
    screen.dot(x,y)
    const k=(y>>2)*w+(x>>1)
    if(depth>=priority[k]){colors[k]=color;priority[k]=depth}
  }
  const a=cos(.38),b=sin(.38),c=cos(-.20),d=sin(-.20)
  const shells=idle || r<5?[1]:r<9?[.52,1]:[.33,.65,1]
  for(const radius of shells){
    const bands=Math.max(3,Math.round(r*radius*.78))
    const sweep=Math.round(pos*bands)
    for(let i=0;i<=bands;i++){
      const y=2*i/bands-1,rad=Math.sqrt(Math.max(0,1-y*y))
      const n=Math.max(1,Math.round(tau*r*radius*rad/(idle?4.4:2.9)))
      for(let j=0;j<n;j++){
        const theta=tau*(j+i*.37)/n+phase*(1.7-.7*radius)
        const x=rad*cos(theta),z=rad*sin(theta)
        const dy=a*y-b*z,depth=(b*y+a*z)*radius
        const hot=active && radius===1 && sweep===i && depth>0
        const level=clamp(Math.round(2+depth*4),0,6)
        const color=hot?gold:idle?(depth>.55?faint:line):palette[level]
        dot(cx+r*radius*(c*x-d*dy),cy+r*radius*(d*x+c*dy),color,hot?10:level+1)
      }
    }
  }
  // Three inclined orbits. The back halves pass behind the point cloud.
  for(let i=0;i<(idle?1:3);i++){
    const angle=[.05,-.60,.60][i]+.09*sin(phase+i)
    const u=cos(angle),v=sin(angle)
    const count=Math.round(r*6)+12
    const orbital=(phase*(.47+.16*i)/tau+i*.34+2)%1
    for(let j=0;j<count;j++){
      const t=j/count,x=1.46*cos(t*tau),z=sin(t*tau),y=z*(.24+i*.05)
      const dx=x*u-y*v,dy=x*v+y*u
      if(z<0 && (dx*dx+dy*dy<.96 || j%2))continue
      const gap=((back?t-orbital:orbital-t)+1)%1
      const head=active && gap<1.2/count
      const trail=active && gap<.11
      const color=head?ink:trail?[mint,gold,accent][i]:z<0 || idle?line:palette[3]
      const xx=cx+r*dx,yy=cy+r*dy
      dot(xx,yy,color,head?13:trail?9:z>0?5:1)
      if(head)dot(xx+1,yy+1,color,13)
    }
  }

  // Cubic Bézier paths from CPU and VRAM to the two sides of the globe.
  // Device-wide RX/TX determine the density and speed of each event trail.
  function link(side,value,rate,colors,age){
    if(!Number.isFinite(value) || age<0 || age>=1050)return
    const load=Number.isFinite(rate)?clamp(Math.log10(1+rate/1024)/4.2,0,1):null
    const start=cx+side*(w-6),end=cx+side*r*.92
    const y1=cy+side*r*(.18*sin(phase)+.12*(pos-.5))
    const head=age/(800-435*(load??.4))
    const count=1+Math.round((load??0)*3)
    const length=2*w
    for(let i=0;i<=length;i++){
      const t=i/length,inv=1-t
      if(t>age/155 || t<(age-700)/350)continue
      const x=start*(inv**3+3*inv*inv*t)+(end+side*2)*3*inv*t*t+end*t**3
      const y=y1*(1.95*inv*inv*t+3*inv*t*t+t**3)
      const gap=head-t
      const bead=clamp(Math.round(gap/.28),0,count-1)
      const tail=gap-bead*.28
      const level=Math.abs(tail)<.035?3:tail>0 && tail<.07+.09*value?2:age<700?1:0
      dot(x,y,colors[level],level+5)
      if(level===3)dot(x+side,y+1,colors[2],8)
    }
  }
  for(const at of pulses){
    link(-1,sample?.cpu,sample?.rx,cpuColors,now-at)
    link(1,sample?.vram,sample?.tx,vramColors,now-at)
  }
  if(wave>=0 && wave<1){
    const radius=(.12+wave*1.75)*r
    for(let i=0;i<100;i++){
      const theta=tau*i/100
      dot(cx+radius*cos(theta),cy+radius*sin(theta),fire[Math.round(6*(1-wave))],14)
    }
  }
  if(warning){
    const color=sin(now/400)>.1?red:'#AA5E6A'
    for(const x of [0,2*w-1])for(let y=0;y<h*4;y++)dot(x,y,color,15)
  }
  return Array.from({length:h},(_,y)=>{
    const text=screen.row(y),out=[]
    for(let x=0;x<w;x++){
      const color=colors[y*w+x]||line
      if(out.at(-1)?.color===color)out.at(-1).text+=text[x]
      else out.push(piece(text[x],color))
    }
    return out
  })
}

export function layerRows(p,bus,w,h,now,limit){
  const m=p.motion,back=m?.kind==='BWD'
  const age=Math.max(0,now-(m?.at??p.activity??-Infinity))
  const cursor=m?layerAt(m,now):0
  const progress=m?cursor/m.total:p.fraction
  const pos=back?1-progress:progress
  const last=bus.samples.at(-1)
  const sample=last && now-last.at<=STALE?last:null
  const complete=p.status==='done'
  const warning=bus.pressure(now,limit)
  const wave=(now-bus.savedAt)/1200
  const active=p.status==='running' && age<3400
  const idle=!complete && !active && !m
  const accent=back?violet:blue
  const rows=[]
  if(m){
    const n=Math.floor(cursor+1e-6)
    rows.push(split(w,title(m.kind+(back?' ←':' →'),accent),[title('◆ ',gold),sub(n+'/'+m.total)]))
    const across=Math.min(w,20)
    const lines=Math.ceil(m.total/across)
    // Small consoles keep a single moving marker. On a larger console give
    // every layer its own dot and keep the physical orientation fixed.
    if(lines+1<=h && (h<5 || h-lines>=5)){
      const pad=' '.repeat(Math.floor((w-across)/2))
      for(let k=0;k<m.total;k+=across){
        const spans=[pad]
        for(let j=k;j<Math.min(k+across,m.total);j++){
          const order=back?m.total-j:j+1
          const delta=order-cursor
          const heat=back?reverse:forward
          const color=delta<0?visited[clamp(Math.round(6+delta*.13),3,6)]:heat[clamp(Math.round(5-delta*.38),1,5)]
          spans.push(order===n?title('◆',gold):piece(order<n?'■':'·',color))
        }
        rows.push(fit(w,spans))
      }
    }else if(h>=2 && (h<5 || h>=6)){
      const head=Math.round((w-1)*pos)
      rows.push([piece('─'.repeat(head),back?accent:mint),title('◆',gold),
        piece('─'.repeat(w-1-head),back?mint:accent)])
    }
  }
  const room=h-rows.length
  if(room>=4){
    const indicator=warning?title('! VRAM ',red):title('VRAM ',mint)
    rows.push(split(w,[title('CPU ',blue),sub(pct(sample?.cpu))],
      [indicator,warning?title(pct(sample?.vram),red):sub(pct(sample?.vram))]))
    const phase=p.angle(now)
    rows.push(...globe(w,room-1,pos,phase,p.pulses??[],now,sample,
      {active,complete,idle,warning,wave,back}))
  }
  while(rows.length<h)rows.push([])
  return rows
}
