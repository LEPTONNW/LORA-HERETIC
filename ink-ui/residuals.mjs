// SPDX-License-Identifier: AGPL-3.0-or-later
import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import {clean} from './logs.mjs'
import {panel,raised,ink,gold,mint,violet,blue,red,clamp,piece,sub,muted,title,chip,rule,
        fileTail,inset,meter,split} from './cells.mjs'

export class Residuals {
  constructor(ui,python,options){
    Object.assign(this,{ui,python,options,folder:'models',paired:false,proc:null})
    this.clear()
  }
  clear(){
    Object.assign(this,{rows:[],error:'',file:'',cursor:null,mode:0,total:0,n:0,cancelled:false})
  }
  get sources(){return (this.ui.stats.sources||[]).filter(x=>x.qwenNvfp4||x.architecture==='gemma4'&&!x.portable)}
  get source(){return this.sources.find(x=>x.folder===this.folder) || this.sources[0]}
  input(c,key){
    if(c==='x'){this.stop();return}
    if(key.upArrow||key.downArrow||key.home||key.end){
      const last=this.rows.length-1
      if(last<0)return
      const next=clamp((this.cursor??last)+(key.upArrow?-1:1),0,last)
      this.cursor=key.home?0:key.end||next===last?null:next
    }
    if(c==='m')this.mode=(this.mode+1)%(Object.keys(this.rows[0]?.groups||{}).length||1)
    if(this.proc)return
    if(key.leftArrow||key.rightArrow){
      const items=this.sources
      if(!items.length)return
      const i=items.indexOf(this.source)
      this.folder=items[(i+items.length+(key.leftArrow?-1:1))%items.length].folder
      this.clear()
    } else if(c==='p'){this.paired=!this.paired;this.clear()}
    else if(key.return)this.run()
  }
  stop(){
    if(this.proc){this.cancelled=true;this.proc.kill()}
  }
  run(launch=spawn){
    const ui=this.ui, source=this.source
    if(!source){ui.notice=ui.t('analysisNone');return}
    if(this.proc||ui.worker||ui.observer||ui.tools.job||ui.tools.preparing||ui.trialSave){
      ui.notice=ui.t('qBusy');return
    }
    this.clear()
    this.folder=source.folder
    this.total=source.layers
    const cmd=['-u','-m','heretic.residual_analysis','--source',source.folder]
    if(this.paired)cmd.push('--pairs')
    const p=this.proc=launch(this.python,cmd,{...this.options,env:{...this.options.env,HF_HUB_OFFLINE:'1'}})
    p.stdin.end()
    ui.logs.add('Residuals · '+source.name,'STAGE')
    createInterface({input:p.stdout,crlfDelay:Infinity}).on('line',line=>{
      ui.dirty=true
      let msg
      try{msg=JSON.parse(line)}catch{if(line)ui.logs.add(clean(line),'INFO');return}
      if(msg.event==='layer'){
        this.rows.push(msg.row)
        this.n=msg.samples
        this.total=msg.total
      }else if(msg.event==='done'){
        this.file=msg.file
        ui.logs.add(msg.file,'SAVE')
      }else if(msg.event==='error')this.error=clean(msg.message)
    })
    createInterface({input:p.stderr,crlfDelay:Infinity}).on('line',line=>{
      if(line)ui.logs.add(clean(line),'WARN')
    })
    p.once('error',err=>{this.error=err.message})
    p.once('close',code=>{
      this.proc=null
      if(this.cancelled)this.error=ui.t('analysisStopped')
      else if(code!==0||!this.file)this.error=this.error||ui.t('exitCode',code)
      if(this.error)ui.logs.add(this.error,'ERROR')
      ui.dirty=true
    })
  }
}

const fmt=x=>Number.isFinite(x)?x.toFixed(4):'—'
const heat=(v,max)=>' ▏▎▍▌▋▊▉█'[clamp(Math.round(v*8/(max||1)),0,8)]
export function analysisView(ui,w,h){
  const a=ui.residuals,t=ui.t,out=[],W=w-4
  const line=(...parts)=>out.push(inset(w,panel,...parts))
  const header=(...parts)=>out.push(inset(w,raised,...parts))
  const source=a.source, pos=a.cursor??a.rows.length-1
  const row=a.rows[pos], total=a.total||source?.layers||0
  const label=(a.rows.length||a.proc)?a.folder:source?.folder
  header(title(t('analysis'),mint),sub('   /   '),title(fileTail(label||t('analysisNone'),W-20),ink))
  line(title(a.paired?'KO + EN  ·  resources/residual-pairs.json':'ARA  ·  32 + 32',blue),
       sub(a.paired?'':'    train    '),!a.paired&&source?.qwenNvfp4?title('OFF / ON',violet):'')
  if(a.error)line(title(a.error,red))
  if(a.proc||a.rows.length)line(meter(W-17,a.rows.length/(total||1)),title('  '+a.rows.length+' / '+total,gold))
  if(!row){
    line(rule(W))
    line(title(a.proc?t('toolWorking'):source?t('analysisRun'):t('analysisNone'),gold))
    line(sub(t('analysisHint')))
    line(sub(t('analysisGuard')))
    line()
    line(title('01   ',mint),piece('L2   /   cosine   /   silhouette'))
    line(title('02   ',blue),piece('PCA   /   A & B'))
    line(title('03   ',violet),piece('Attention   /   MLP   /   MoE'))
    if(h>13)line(muted('checkpoints_layerwise/analysis/'))
    return out.slice(0,h)
  }
  const keys=Object.keys(row.groups), key=keys[a.mode]||keys[0], m=row.groups[key]
  header(split(W,[chip('L'+row.layer,gold),title('  '+row.attention,blue)],title(key+'  ·  '+a.n+' × 2',mint)))
  const vals=a.rows.map(r=>r.groups[key].delta)
  const width=Math.min(W-8,Math.max(1,vals.length))
  const begin=clamp(pos-Math.floor(width/2),0,vals.length-width)
  line(sub('‖Δ‖    '),vals.slice(begin,begin+width).map((v,j)=>
    pos===j+begin?chip(heat(v,Math.max(...vals)),gold):title(heat(v,Math.max(...vals)),mint)))
  line(sub('Cos  '),title(fmt(m.cos),blue),sub('   Sil  '),title(fmt(m.silhouette),mint),sub('   ‖Δ‖  '),title(fmt(m.delta),gold))
  const comparisons=Object.entries(row.comparisons).filter(([k])=>k.split(' / ').includes(key))
  for(const [k,v] of comparisons)line(sub('cos Δ   '+k+'   '),title(fmt(v),violet))
  line(sub('L2  A  '),piece(fmt(m.norm_a)),sub('   B  '),piece(fmt(m.norm_b)))
  line(sub('Median   cos  '),piece(fmt(m.median_cos)),sub('   ‖Δ‖  '),piece(fmt(m.median_delta)))
  line(sub('Attn  '),piece(fmt(m.attn)),sub('    MLP  '),piece(fmt(m.mlp)))
  if(m.experts){
    for(const [i,counts] of m.experts.entries()){
      const max=Math.max(...counts)
      const top=counts.map((v,j)=>[j,v]).sort((a,b)=>b[1]-a[1]).slice(0,4)
      line(title(i?'MoE B  ':'MoE A  ',i?violet:blue),piece(top.map(([j,v])=>'#'+j+' ×'+v).join('  ')))
      if(w>=78 && h>=28)line('       ',Array.from({length:64},(_,k)=>
        piece(heat(Math.max(...counts.slice(k*4,k*4+4)),max),i?violet:blue)))
    }
  }
  if(h-out.length>=10){
    header(title('PCA  ',gold),sub((100*m.variance).toFixed(1)+'%    '),title('● A    ',blue),title('● B    ',violet),title('◆ A+B',gold))
    const [aa,bb]=m.pca
    for(let y=7;y>=0;y--){
      const cells=Array.from({length:32},(_,x)=>{
        const i=32*y+x
        const v=aa[i]+bb[i]
        return piece(v===0?'·':aa[i]&&bb[i]?'◆':v>1?'●':'•',!v?'#33455D':aa[i]&&bb[i]?gold:aa[i]?blue:violet)
      })
      line(' '.repeat(Math.floor((W-32)/2)),cells)
    }
  }
  if(a.file){
    out.length=Math.min(out.length,h-1)
    line(muted(fileTail(a.file,W)))
  }
  return out.slice(0,h)
}
