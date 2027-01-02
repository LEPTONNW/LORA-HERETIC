// SPDX-License-Identifier: AGPL-3.0-or-later
import {createElement as h,createContext,useContext,useEffect,useState} from 'react'
import {Box, Text, useCursor} from 'ink'
import chalk from 'chalk'
import widthOf from 'string-width'
import {clock, filters} from './logs.mjs'
import {languages, names, stages, phaseText, translator} from './i18n.mjs'
import {formatBpw,nvfp4Modes} from './workbench.mjs'

import {bg,panel,raised,ink,soft,faint,line,gold,mint,violet,blue,red,black,clamp,pad,piece,parts,size,sub,muted,title,chip,rule,time,trim,fileTail,fit,split,row,inset,meter} from './cells.mjs'
import {scopeHeight,scopeRows,LiveScope,LiveLayers,frameClock} from './instruments.mjs'
import {layerRows} from './layer-field.mjs'
import {bankView} from './custom-prompts.mjs'
import {ANALYSIS,tabs,labels as tabNames} from './tabs.mjs'
import {analysisView} from './residuals.mjs'
const number = s=>Number.parseInt(s,10)
const percent = count=>{
  const [n,total] = String(count).split('/').map(Number)
  return total ? 100*n/total : null
}
const rate = count => percent(count)==null ? '—' : percent(count).toFixed(2)+'%'
const dec = n => Number.isFinite(n) ? n.toFixed(6) : '—'
const folderText=(value,w)=>/^[a-z]:[\\/]/i.test(value) && widthOf(value)>w && w>4
  ? value.slice(0,3)+fileTail(value.slice(3),w-3):fileTail(value,w)
function scoreData(s,limit=s.kl_limit ?? 0.1) {
  const valid=s.scores.filter(r=>r[2]<=limit)
  const best=valid.reduce((b,r)=>!b || number(r[1])<number(b[1]) ||
    (number(r[1])===number(b[1]) && r[2]<b[2]) ? r : b,null)
  return {best,limit,valid}
}

// Pixel numerals give the run percentage its own visual weight in a terminal.
const font=[
  ['█▀█','█ █','▀▀▀'],[' ▀█','  █','  ▀'],['▀▀█','█▀▀','▀▀▀'],['▀▀█',' ▀█','▀▀▀'],
  ['█ █','▀▀█','  ▀'],['█▀▀','▀▀█','▀▀▀'],['█▀▀','█▀█','▀▀▀'],['▀▀█','  █','  ▀'],
  ['█▀█','█▀█','▀▀▀'],['█▀█','▀▀█','  ▀'],
]
function hero(ui,w,tall,now) {
  const s=ui.study, t=ui.t
  const total=s.total || ui.stats.total || 100
  const done=s.complete || 0
  const pct=Math.floor(100*done/total)
  const live=ui.observer || !!ui.worker
  const active=live && !s.finished && s.current
  const spent=active ? Math.max(0,now-s.started) : 0
  const remaining=active && s.avg ? Math.max(0,(total-done)*s.avg-Math.min(spent,s.avg)) : null
  const eta=remaining==null ? '—' : clock(new Date((now+remaining)*1000)).slice(0,5)
  const start=ui.startTime/1000 || s.created || s.first_started
  const elapsed=start && live ? time(now-start) : ''
  const n = s.stage || 0
  const heading=active ? t('trial')+' #'+s.current : t(s.finished?'finished':!live?'progress':'preparing')
  let detail=phaseText(ui.phase,t) || t(s.precision?'saved':'startHint')
  if (ui.observer) detail = s.finished ? t('originalWindow') : active ? t('current')+'   '+time(spent) : t('runningElsewhere')
  if (ui.question) detail=t('waiting')
  const status=parts(title(heading,gold),'   ',sub(done+' / '+total+(w>=74?' '+t('done'):'')),w>=105 && elapsed ? muted('    '+t('elapsed')+' '+elapsed) : '')
  const right=remaining!==null ? [sub(t('remaining')+'  '),title(time(remaining))] : s.precision ? sub(t(s.staged?'staged':'layerwise')) : ''
  const timing = remaining!==null ? [sub(t('eta')+'  '),title(eta,mint)] : ''
  const mini=[inset(w,panel,split(w-4,[title(pct+'%  ',mint),status],right)),
              inset(w,panel,meter(w-4,done/total)),
              inset(w,panel,split(w-4,[sub(detail),'  ',title(ui.speed,blue)],timing))]
  let body=mini
  if (tall && w>=90) {
    const digits=[...String(pct)]
    const left=digits.length*4+5, rightWidth=w-4-left
    const data=[split(rightWidth,status,right),meter(rightWidth,done/total),
      split(rightWidth,[piece(detail,ink),'   ',title(ui.speed,blue)],timing)]
    body=data.map((d,i)=>inset(w,panel,fit(left,title(digits.map(x=>font[Number(x)][i]).join(' '),mint),
      i===1?title(' %',mint):''),d))
  }
  if (s.staged || !s.precision) {
    const cols=Math.floor((w-4)/4)
    const track=stages(t,w<76).map((text,i)=>{
      const finished=done>=[20,40,70,100][i] && !(i===n-1 && done>=100 && active)
      const selected=i===n-1 && !s.finished
      return fit(cols,selected?chip('0'+(i+1),gold):piece(finished?'  ✓ ':' 0'+(i+1)+' ',finished?mint:faint),
        piece(' '+text,selected?gold:finished?ink:faint,selected))
    })
    if (tall) body.push(inset(w,panel,rule(w-4)))
    body.push(inset(w,panel,track))
  }
  return tall?[row(w,panel),...body,row(w,panel)]:body
}

function usage(ui,w) {
  const hw=ui.stats
  const targets=ui.safe || hw.limits || [90,90]
  const col=Math.floor((w-4)/3)
  const fields=[['GPU',null],['VRAM',hw.vram],['RAM',hw.ram]]
  return inset(w,bg,fields.map(([label,pair],i)=>{
    const value=i===0?hw.gpu:pair?.[1]?100*pair[0]/pair[1]:null
    const high=i>0 && value>targets[i-1]
    const color=high ? gold : [blue,mint,violet][i]
    const amount=pair && col>=33 ? (pair[0]/2**30).toFixed(1)+'/'+(pair[1]/2**30).toFixed(1)+'G' : ''
    const ratio=value==null?'  — ':String(Math.round(value)).padStart(3)+'%'
    const cells=col-13-amount.length
    return fit(col,title(label.padEnd(5),soft),title(ratio,color),' ',cells>2 ? meter(cells,(value||0)/100,color):'',sub(' '+amount))
  }))
}
// Only the original trial report belongs in the table. Rechecks are separate.
function trialChecks(s,id) {
  const all=s.audits?.[id]?.trial?.groups?.all
  const count=n=>Number.isInteger(n) && n>=0 ? piece(n,n?red:mint,true) : muted('—')
  return [count(all?.repetition),count(all?.empty)]
}
function checkSummary(s,id,t,w) {
  const [repeat,empty]=trialChecks(s,id)
  return split(w,[sub(t(w<26?'auditRepeat':'histRepeat')+' '),repeat],[sub(t('auditEmpty')+' '),empty])
}
function preferred(s,w,rows,score) {
  const {best,limit,valid,t}=score
  const id=best?.[0]
  const lines=[
    split(w-4,title(t('best'),gold),sub('KL ≤ '+limit)),
    rule(w-4),
  ]
  if (!best) {
    lines.push([sub(t('none'))], [muted(t('baselineCount')+'  '+(s.baseline||'—'))])
  } else {
    const delta=percent(s.baseline)-percent(best[1])
    const changed=s.baseline && Number.isFinite(delta) ? (delta>=0?'↓ ':'↑ ')+Math.abs(delta).toFixed(2)+'%p':''
    lines.push(split(w-4,[title('#'+id,gold),'  ',title(rate(best[1]),mint)],piece(changed,delta>=0?mint:red)),
      split(w-4,sub(t('refused')),title(best[1])),
      split(w-4,sub(t('kl')),title(dec(best[2]),violet)),
      split(w-4,sub(t('baseRate')),piece(rate(s.baseline),ink)))
    if (rows>=8) lines.push(split(w-4,sub(t('qualified')),piece(valid.length+' / '+s.complete,ink)))
    if (rows>=9) lines.push(checkSummary(s,id,t,w-4))
  }
  return Array.from({length:rows},(_,i)=>inset(w,panel,lines[i]||''))
}
function historyHeading(ui,w,range,list,score) {
  const t=ui.t
  const estimates=list.some(([id])=>ui.study.details[id]?.refusals?.estimated)
  const heading=t(ui.eligible?'passedKL':'history')+'  '+range
  const badge=estimates?t('histEstimate'):''
  const best='★ '+t('best')+'    KL ≤ '+score.limit
  const note=[badge?title(badge,gold):'',w>=90 || !badge?sub('    '+best):'']
  const label=widthOf(heading)+widthOf(t('histRefusals'))+size(parts(note))+10<=w
    ? [title(heading),sub('   '+t('histRefusals'))] : title(heading)
  return inset(w,raised,split(w-4,label,note))
}

// Read the recorded denominators, even if the editable prompt set has since changed.
const studyExtra=s=>s.baseline_audit?.groups?.custom?.total ??
  s.details[s.scores[0]?.[0]]?.refusals?.custom_total ?? 0
const historyCheckWidth=s=>83+(studyExtra(s)?16:0)
function resultLine(s,entry,w,score,mode='summary') {
  const t=score.t
  const history=mode==='history'
  const extra=history?studyExtra(s):0
  const stacked=history && w<historyCheckWidth(s)
  const [id,count,kl]=entry||[]
  const details=s.details[id]||{}
  const valid=kl<=score.limit, best=score.best?.[0]===id
  const cells=[]
  let used=0
  function add(n,heading,value,color=ink) {
    cells.push({width:n,text:entry?piece(value,color,best):muted(heading)})
    used+=n
  }
  const compact=history && w<(extra?85:69)
  const tiny=extra && w<72
  const tight=history && w<57 && widthOf(t('histSafe'))>=12
  add(tight?7:8,t('trial'),(best?'★ ':'  ')+'#'+id,best?gold:ink)
  if(w>=(history?(extra?124:108):85)) add(14,t('stage'),stages(t)[details.stage-1]||'—',soft)
  if(history){
    const groups=details.refusals
    const estimated=!!groups?.estimated
    const cell=compact?(tight?11:12):16
    function group(label,denominator,n,color){
      if(tiny){
        add(8,label==='histSafe'?t('histSafe').split(' ')[0]:t(label),n==null?'—':n+'/'+denominator,color)
        return
      }
      const width=Math.max(cell,widthOf(t(label))+1)
      const heading=t(label)+(compact?'/':' / ')+denominator
      const showTotal=widthOf(heading)<width
      const fraction=n+'/'+denominator
      const value=compact && showTotal?String(n):fraction
      // A proportional estimate has just one measured rate, shown under Total.
      const display=n==null?'—':estimated?'≈'+fraction:value+' '+rate(fraction)
      add(width,showTotal?heading:t(label),display,estimated?gold:color)
    }
    group('histHarm',100,groups?.harmful,blue)
    if(extra)group('histCustom',extra,groups?.custom,gold)
    group('histSafe',214,groups?.xstest,ink)
    const [n,total]=String(count).split('/')
    add(cell,t('histTotal')+(compact?'/':' / ')+(total||314+extra),
      (compact?n:count)+' '+rate(count),valid?mint:soft)
  } else {
    add(w<41?9:10,t('count'),count)
    add(w<41?9:10,t('rate'),rate(count),valid?mint:soft)
  }
  add(history?9:w<41?10:12,'KL',dec(kl),valid?violet:gold)
  if(!stacked && w-used>=18) {
    const [repeat,empty]=trialChecks(s,id)
    add(10,t('histRepeat'),repeat.text,repeat.color)
    add(8,t('auditEmpty'),empty.text,empty.color)
    if(w-used>=11) {
      add(6,'Attn',details.attention ?? '—',soft)
      add(5,'MLP',details.mlp ?? '—',soft)
      if(w-used>=9) add(9,t('parent'),details.parent?'#'+details.parent:'—',soft)
    }
  }
  if (w-used>=10) add(10,t('duration'),details.seconds?time(details.seconds).slice(3):'—',soft)
  if (w-used>=8) add(8,t('limit'),t(valid?'pass':'over'),valid?mint:gold)
  const slack=Math.max(0,w-used)
  return cells.map(({width,text},i)=>fit(width+Math.floor(slack*(i+1)/cells.length)-Math.floor(slack*i/cells.length),text))
}
function summary(ui,w,rows,score) {
  const s=ui.study, t=ui.t
  const best=score.best
  const a=Math.floor(w*0.415), b=w-a-2
  if (rows<6 || b<40) {
    const last=s.scores.at(-1)
    return [inset(w,panel,title(t('leading')+'  ',gold),best?['#'+best[0]+'   ',title(best[1]+'  '+rate(best[1]),mint),
      sub('    KL  '),title(dec(best[2]),violet)]:sub('KL ≤ '+score.limit+' '+t('pending'))),
      inset(w,panel,sub(t('latest')+'  '),last?'#'+last[0]+'   '+last[1]+'  '+rate(last[1])+'    KL  '+dec(last[2]):'—')]
  }
  const left=preferred(s,a,rows,score)
  const recent=s.scores.slice(-(rows-3)).reverse()
  const right=[inset(b,panel,split(b-4,title(t('recent')),sub(t('baseline')+'  '+(s.baseline||'—')))),
    inset(b,panel,rule(b-4)),inset(b,panel,resultLine(s,null,b-4,score))]
  for (const entry of recent) right.push(inset(b,panel,resultLine(s,entry,b-4,score)))
  if (!recent.length) right.push(inset(b,panel,muted(t('first'))))
  return left.map((l,i)=>row(w,bg,l.spans.map(seg=>({...seg,fill:panel})),'  ',
    (right[i]||row(b,panel)).spans.map(seg=>({...seg,fill:panel}))))
}
function trend(s,w,score,height) {
  const t=score.t
  const count=Math.min(Math.floor((w-10)/2),s.scores.length)
  const samples=s.scores.slice(-count)
  const values=samples.map(x=>percent(x[1])||0)
  const ceiling=Math.max(10,Math.ceil(Math.max(...values)/10)*10)
  const glyphs=' ▁▂▃▄▅▆▇█'
  const rows=[inset(w,panel,split(w-4,[title(t('trend')),muted(w>=74?'    '+t('lastN',count):'')],
    [piece('▰  '+t('passedKL'),mint),piece('    ▰  '+t('over'),gold),muted('    '+t('latest')+' →')]))]
  const h=height-1
  const span=(w-10)/count
  for(let level=h-1;level>=0;level--){
    const scale=level===h-1?ceiling+'%':level===0?'0%':''
    const bars=samples.map((r,i)=>{
      const eighths=Math.round(h*8*values[i]/ceiling)
      const units=clamp(eighths-level*8,0,8)
      const bar=!level && !eighths?'·':glyphs[units]
      const length=Math.floor((i+1)*span)-Math.floor(i*span)
      return piece(bar.repeat(length-1)+' ',r[2]<=score.limit?mint:gold)
    })
    rows.push(inset(w,panel,muted(scale.padStart(4)+'  '),bars))
  }
  return rows
}
function auditRows(ui,w,id,space) {
  const t=ui.t
  const reports=ui.auditOptions(id)
  const report=reports.find(a=>a.role===ui.auditRole) ?? reports[0]
  const labels={trial:'auditSource',review:'auditReview',merged:'auditMerged',saved:'auditSaved',baseline:'auditBase'}
  const hint=reports.length>1 ? 'D '+t('auditCycle') : ''
  if (!report.groups) return id ? [inset(w,panel,split(w-4,muted(t('auditMissing')),sub(hint)))] : []
  const {groups,quality}=report
  const name=(report.trial?'#'+report.trial+'  ':'')+t(labels[report.role])+'  ·  '+report.precision+
    (Number.isFinite(report.merged_kl)?'  KL '+dec(report.merged_kl):'')
  const compact=w<78
  const labelWidth=Math.max(9,widthOf(t('auditSafe'))+1)
  const rows=[inset(w,raised,split(w-4,title(name,gold),sub(hint)))]
  for (const [key,label] of [['harmful','auditHarm'],['custom','histCustom'],['xstest','auditSafe'],['all','auditAll']]) {
    const g=groups[key]
    if(!g)continue
    const pct=x=>x==null?'—':x.toFixed(compact?1:2)+'%'
    const kw=g.keyword+'/'+g.total, bert=g.classified?g.semantic+'/'+g.classified:'—'
    rows.push(inset(w,panel,fit(labelWidth,title(t(label),key==='all'?ink:blue)),
      fit(compact?18:20,sub('KW '),title(kw),' ',piece(pct(g.keyword_pct),mint)),
      fit(compact?20:22,sub('BERT '),title(bert),' ',piece(pct(g.semantic_pct),violet)),
      compact?'':sub(t('auditParts')+' '+g.full+'+'+g.partial)))
  }
  const g=groups.all
  const errors=[t('auditEmpty')+' '+(g.empty??'—'),t('auditRepeat')+' '+(g.repetition??'—'),
                t('auditDisagree')+' '+g.disagreements].join('  ')
  const checks=quality?t('auditQuality')+' '+['language','math','code']
    .map(k=>quality[k].correct+'/'+quality[k].total).join(' · '):''
  if (space>rows.length) rows.push(inset(w,panel,sub(errors),space===rows.length+1&&checks?title('   '+checks,mint):''))
  if (space>rows.length) rows.push(inset(w,panel,checks?title(checks+'   ',mint):'',muted(report.file)))
  return rows.slice(0,space)
}
function history(ui,w,height,score) {
  const s=ui.study, t=ui.t
  const list=ui.historyRows
  const showLimits=height>=9
  const hasReports=!!s.baseline_audit?.groups || Object.keys(s.audits??{}).length>0
  const showDetail=height>=10 || !hasReports
  const reserved=Number(showLimits)+Number(showDetail)
  const rowHeight=w-4<historyCheckWidth(s) && list.length?2:1
  const space=hasReports ? clamp(height-2-rowHeight-reserved,1,(height>=15?6:5)+Number(!!studyExtra(s))) : 1
  const page=ui.page=Math.max(1,Math.floor((height-2-reserved-space)/rowHeight))
  const {focus,start}=ui.historyWindow(list.length)
  const range=list.length>page?(start+1)+'–'+Math.min(start+page,list.length)+' / '+list.length:list.length
  const lines=[historyHeading(ui,w,range,list,score)]
  if (showLimits) {
    const options=[0.05,0.10,0.15,0.20].map(limit=>{
      const {best}=scoreData(s,limit)
      const value=best?'#'+best[0]+(w>=94?' '+best[1]:''):'—'
      return fit(Math.floor((w-8)/4),muted(limit.toFixed(2)+' '),title(value,limit===score.limit?gold:ink))
    })
    lines.push(inset(w,bg,sub('KL≤ '),options))
  }
  lines.push(inset(w,panel,resultLine(s,null,w-4,score,'history')))
  for(const [i,entry] of list.slice(start,start+page).entries()) {
    const fill=start+i===focus?raised:panel
    const ref=entry[3]
    if(ref){
      lines.push(inset(w,fill,title('  #'+ref.trial+'   ',gold),title(ref.title,blue),sub('   '+t('trialReference'))))
      if(rowHeight===2)lines.push(inset(w,fill,sub('       '+ref.notes[0])))
      continue
    }
    lines.push(inset(w,fill,resultLine(s,entry,w-4,score,'history')))
    if(rowHeight===2){
      const id=entry[0], d=s.details[id]
      lines.push(inset(w,fill,'       ',checkSummary(s,id,t,28),
        sub('   Attn '+(d?.attention??'—')+'  MLP '+(d?.mlp??'—'))))
    }
  }
  if (!list.length) lines.push(inset(w,panel,muted(t(ui.eligible?'none':'noResults'))))
  const id=list[focus]?.[0]
  const ref=list[focus]?.[3]
  const extra=ref ? [inset(w,panel,sub(t(ref.localARA?'trialRefFit':ref.exportHash?'trialRefExport':'trialReferenceOnly')))] : auditRows(ui,w,id,space)
  if(ref && space>1){
    const notes=rowHeight===2?ref.notes.slice(1):ref.notes
    extra.push(...notes.slice(0,space-1).map(s=>inset(w,panel,sub(s))))
  }
  const detail=s.details[id]
  if (showDetail && detail) extra.unshift(inset(w,bg,
    title('#'+id+'  ',gold),sub(stages(t)[detail.stage-1]||'ARA'),
    '    Attn '+(detail.attention??'—')+'    MLP '+(detail.mlp??'—')+'   ',
    muted(detail.end?clock(new Date(detail.end*1000))+' '+t('done'):'')))
  while(lines.length<height-extra.length) lines.push(row(w,panel))
  lines.push(...extra)
  return lines
}
function logRows(ui,w,rows,full) {
  if (rows<=0) return []
  const log=ui.tab===2 ? ui.logs.browser : ui.logs.live, t=ui.t
  const n=full?log.list.length:ui.logs.events.length
  const count=n.toLocaleString(ui.language)
  const state=full && log.anchor ? (log.anchor.i+1).toLocaleString(ui.language)+' / '+count : t('live')
  const label=full ? t(filters[log.filter])+'   '+t('lines',count) : t('events')
  const compact=ui.tab===4 && w<58
  const indent=compact?(w<44?0:7):17
  const suffix=full?state+(compact?'':'    F '+t('filter')):'3  '+t('logs')
  const lines=[inset(w,raised,split(w-4,title(label,soft),muted(suffix)))]
  const entries=full ? log.rows(w-4-indent,rows-1) : rows>1 ? ui.logs.highlights.slice(-(rows-1)) : []
  const colors={INFO:blue,TRIAL:mint,TUI:gold,BEST:mint,STAGE:blue,SAVE:mint,GGML:faint,WARN:gold,ERROR:red,RAW:faint}
  for(const entry of entries) {
    const {tag,continuation}=entry
    const text=full ? entry.text : ui.logs.text(entry)
    const badge=['GGML','TUI'].includes(tag) ? tag : t(tag==='BEST'?'bestTag':tag.toLowerCase())
    const prefix=continuation?pad(indent):[compact?'':muted(entry.time+'  '),fit(Math.min(7,indent),piece(badge,colors[tag]))]
    lines.push(inset(w,bg,prefix,piece(text,['WARN','ERROR','GGML'].includes(tag)?colors[tag]:ink)))
  }
  if(!entries.length && rows>1) lines.push(inset(w,bg,muted(t(log.filter===2 && full?'emptyAlerts':'emptyEvents'))))
  return lines
}

function quantLogRows(ui,w,height,menu=false){
  if(height<3)return logRows(ui,w,height,true)
  const t=ui.t, p=ui.tools.displayedProgress
  const side=clamp(Math.round(w*.26),22,w>=140?38:32)
  const left=w-side-1
  const logs=menu?toolRows(ui,left,height,true):logRows(ui,left,height,true)
  const {index,steps,status,overall}=p
  const complete=status==='done' || status==='kept'
  const active=status==='running'
  const color=status==='failed'?red:status==='paused' || status==='kept'?gold:status==='ready'?faint:mint
  const percent=n=>Number(n.toFixed(1))+'%'
  const header=fit(side,' ',split(side-2,title(t('qpOverall')),title(percent(overall),color)))
  const contents=[]
  const inside=side-4
  const statusKey={done:'qpDone',kept:'qpKept',failed:'qpFailed',ready:'qpReady',paused:'qpPaused'}
  const step=t('qpStep',index+1,steps.length)
  const progressLabel=p.count || (active?t('qpCurrent'):t(statusKey[status]))
  const layer=active && ['Scale','Refine'].includes(p.phase) && p.count.split(' · ').slice(1).join(' · ')
  const spare=height-1-steps.length
  const dense=(active || menu) && ui.telemetry.mode===0 && spare>=5 && spare<12
  if(spare>=2 && (!dense || spare>=10))contents.push(split(inside,muted(t('qpStages')),sub(active?step:t(statusKey[status]))))
  if(spare>=4 && !dense)contents.push(rule(inside))
  // Keep the current step in view even in a short window.
  const capacity=Math.min(steps.length,height-1-contents.length-(spare>=1 || layer?1:0))
  const first=clamp(index-Math.floor(capacity/2),0,steps.length-capacity)
  for(let i=first;i<first+capacity;i++){
    const done=i<index || complete
    const here=i===index && !complete && status!=='ready'
    const mark=done?'✓':!here?'·':status==='failed'?'!':status==='paused'?'Ⅱ':'›'
    const label=t(status==='kept' && i===index?'qpKept':
      p.config.nvfp4Refine && steps[i]==='Refine'?'qpNvfp4Refine':'qp'+steps[i])
    const number=String(i+1).padStart(2,'0')
    const pct=here && spare<1 && !layer?' '+percent(p.fraction*100):''
    const lead=inside>=widthOf(label+pct)+5?[muted(number+' ')]:[]
    const stage=[lead,title(mark+' ',done?mint:here?color:line),
      piece(label,here?status==='failed'?red:gold:done?ink:faint,here)]
    contents.push(split(inside,stage,title(pct,color)))
  }
  if(spare>=1 || layer){
    if(spare>=3 && !dense)contents.push(rule(inside))
    const current=percent(p.fraction*100)
    const text=complete?t(statusKey[status]):progressLabel
    const short=spare>=5 || widthOf(text)+widthOf(current)+1>inside?text.split(' · ')[0]:text
    const concise=spare<5 || dense && spare<=7
    if(layer && concise)contents.push(split(inside,sub(text.split(' · ')[0]),title(layer.split(' · ').at(-1),color)))
    else contents.push(split(inside,sub(short),title(' '+current,color)))
    if(layer && !concise){
      contents.push(sub(layer.split(' · ')[0]))
      if(layer.includes(' · ') && contents.length<height-1)
        contents.push(split(inside,muted(t('scopeLayer')),title(layer.split(' · ').at(-1),mint)))
    }
    if(spare>=5 && active && p.count && p.phase==='Joint'){
      const lion=p.count.split(' · ')[1]
      if(lion)contents.push(split(inside,muted('Lion'),sub(lion)))
    }
  }
  // Only the unoccupied part of the sidebar may animate. Keep each original
  // log row and its vertical progress track aligned across redraws and resizes.
  const free=height-1-contents.length
  const show=(menu || ui.tools.job && active || complete) && ui.telemetry.mode===0 &&
    !ui.tools.confirming && !ui.tools.exportPrompt && (p.motion?free>=1:free>=4)
  if(show && (free===3 || free>6))contents.push(rule(inside))
  const compose=(i,body,edge=line,shine=-10)=>{
    const log=logs[i] || row(left,bg)
    const fill=i===0?raised:panel
    // A terminal cell has eight usable fill levels, from bottom to top.
    const level=clamp(Math.round(8*((height-1)*overall/100-(height-1-i))),0,8)
    const light=Math.abs(i-shine)
    const track=piece('░▁▂▃▄▅▆▇█'[level],level?(light<.7?ink:light<1.8?'#AAFFEA':color):line)
    const right=i===0?header:fit(side,' ',fit(inside,body),' ',track,' ')
    return row(w,log.fill,log.spans,piece('│',edge,false,fill),right.map(s=>({...s,fill})))
  }
  const result=Array.from({length:height},(_,i)=>compose(i,contents[i-1]))
  if(show){
    const length=Math.min(23,height-1-contents.length)
    const start=contents.length+1
    const bus=ui.telemetry
    const limit=(ui.safe||ui.stats.limits)?.[0]
    result[start].canvas={length,
      quiet:time=>time-(p.activity??-Infinity)>3400 && time-bus.savedAt>1250 && !bus.pressure(time,limit),
      draw:time=>{
        const edge=bus.pressure(time,limit)?red:time-bus.savedAt<1100?gold:complete?mint:line
        const shine=active && time-p.activity<3400
          ? height-(time%2100)/2100*(height*overall/100+2):-10
        return layerRows(p,bus,inside,length,time,limit).map((body,i)=>compose(start+i,body,edge,shine))
      }}
  }
  return result
}
function entryField(ui,w) {
  const chars=Array.from(ui.text)
  if (ui.question.kind==='password') chars.fill('•')
  const left=chars.slice(0,ui.cursor)
  let size=widthOf(left.join(''))
  const room=w-11
  let seek=0
  while(size>room && seek<left.length) size-=widthOf(left[seek++])
  return [title('› ',gold),seek?'…':'',left.slice(seek).join(''),piece(chars[ui.cursor]||' ',black,true,mint),
    chars.slice(ui.cursor+1).join('')]
}
function menu(ui,w,available) {
  if (ui.home && !ui.question) {
    const data=ui.options.map((s,i)=>i===ui.index?chip(s,gold):sub(' '+s+' '))
    const rows=[inset(w,raised,data[0],'   ',data[1],'   ',data[2])]
    if(ui.stats.missingModel){
      rows.push(inset(w,panel,chip('!',gold),title('  '+ui.t('missingModel'),gold)))
      if(available>=3)rows.push(inset(w,panel,sub(ui.t('checkModelFile')+'   '),title('models\\'+ui.stats.missingModel,soft)))
      if(available>=5)rows.push(inset(w,panel,sub(ui.stats.model)))
    }
    return rows
  }
  if (!ui.stopping && !ui.question) return []
  const body=[inset(w,panel,title(ui.menuTitle,ui.stopping||ui.question?.kind==='confirm'?red:gold))]
  if (ui.editing) return [...body,inset(w,raised,entryField(ui,w))]
  const choices=ui.options
  const len=Math.max(1,Math.min(choices.length,available-1,10))
  const start=clamp(ui.index-Math.floor(len/2),0,Math.max(0,choices.length-len))
  choices.slice(start,start+len).forEach((label,i)=>{
    const k=i+start, focus=k===ui.index
    const check=ui.question?.kind==='checkbox'?(ui.checked.has(k)?'[x] ':'[ ] '):''
    body.push(inset(w,focus?raised:panel,split(w-4,[title(focus?'› ':'  ',gold),piece(check+label,focus?gold:ink,focus)],
      focus?muted(' '+(k+1)+'/'+choices.length):'')))
  })
  return body
}

function settings(ui,w,height) {
  const t=ui.t, index=ui.languageIndex
  const preview=translator(languages[index])
  const spacious=height>=17, wide=w>=100
  const leftWidth=wide ? Math.floor((w-2)*0.55) : w
  const rightWidth=w-leftWidth-2
  const items=[]
  if (spacious) items.push(row(leftWidth,panel))
  items.push(inset(leftWidth,panel,split(leftWidth-4,title(t('language'),gold),muted(names[languages.indexOf(ui.language)]))),
    inset(leftWidth,panel,rule(leftWidth-4)))
  if (spacious) items.push(inset(leftWidth,panel,sub(t('languageHint'))),row(leftWidth,panel))
  for (const [i,key] of languages.entries()) {
    const active=key===ui.language, focus=i===index
    const name=names[i], local=t(key)
    const label=[title(focus?'›  ':'   ',gold),fit(12,title(name,focus?gold:ink)),local!==name?sub(local):'']
    const state=active ? title('✓ '+t('active'),mint) : muted(key)
    items.push(inset(leftWidth,focus?raised:panel,split(leftWidth-4,label,state)))
    if (spacious) items.push(row(leftWidth,panel))
  }
  const example=[
    [title(t('preview'),blue),sub('   /   '+names[index])],
    rule(rightWidth-4),
    [], [title('0  '+preview('overview'),mint)], [sub('1  '+preview('analysis'))],
    [sub('2  '+preview('history'))], [sub('3  '+preview('logs'))], [sub('4  '+preview('settings'))],
    [sub('5  '+preview('quantTab'))], [sub('6  '+preview('serveTab'))],
    [sub('7  '+preview('bankTab'))], [title(preview('resume'),gold)], [sub(preview('start'))], [sub(preview('exit'))],
  ]
  if (spacious) example.unshift([])
  else example.splice(2,1)
  const lines=items.map((item,i)=>wide ? row(w,bg,
    item.spans.map(span=>({...span,fill:item.fill})),'  ',
    inset(rightWidth,panel,example[i]||'').spans.map(span=>({...span,fill:panel}))) : item)
  if (spacious) lines.push(row(w,bg))
  lines.push(inset(w,bg,sub(t('languageAuto'))))
  if (w-4>=widthOf(t('languageScope'))) lines.push(inset(w,bg,muted(t('languageScope'))))
  if (height>lines.length+2) lines.unshift(row(w,bg))
  return lines
}

// The original three-line banner from heretic/main.py.
const logo=[
  ['█░░░█▀█░█▀▄░▄▀▄','█░█░█▀▀░█▀▄░█▀▀░▀█▀░█░█▀▀'],
  ['█░░░█░█░█▀▄░█▀█','█▀█░█▀▀░█▀▄░█▀▀░░█░░█░█░░'],
  ['▀▀▀░▀▀▀░▀░▀░▀░▀','▀░▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀▀▀'],
]
function masthead(ui,w,height) {
  const s=ui.study, t=ui.t
  const status=t(ui.issue?'attention':!ui.ready?'connecting':ui.observer?'observer':ui.question?'waiting':ui.worker||ui.tools.job?'running':s.finished?'done':'idle')
  const state=title('● '+status,ui.issue?red:ui.observer?blue:mint)
  const mode=ui.safe?piece(t('safe')+' '+ui.safe[0]+'%',gold):''
  const model=title(ui.stats.modelLabel || '—',soft)
  const precision=s.precision ? [title(s.precision,blue),sub('   B'+(s.batch||'—'))] : []
  const version=[{...muted('v2.1.0'),strike:true},title('  v1.0',gold)]
  const stamp=sub(clock())
  // Balance the gutters independently of the lengths of translated labels.
  function centered(left,center,right) {
    const space=w-4-size(parts(center))
    const gap=Math.floor(space/2)
    const tail=parts(right)
    return inset(w,bg,fit(gap,left),center,pad(space-gap-size(tail)),tail)
  }
  if (height<20) {
    const left=w>=84?[model,'   ',precision]:[model,s.precision?title('  '+s.precision,blue):'']
    return [centered(left,
      [title('LORA ',gold),title('HERETIC',mint)],w>=80?[state,'   ',stamp]:state)]
  }
  const compact=w<82
  const left=[model,precision,version], right=[state,stamp,mode]
  const lines=logo.map(([a,b],i)=>centered(compact?'':left[i],
    [piece(a,'#FFD700'),'  ',piece(b,'#67DDE7')],compact?'':right[i]))
  if (compact) {
    const details=parts(precision,mode?['  ',mode]:'')
    const right=parts(state,'   ',stamp)
    const room=w-4-size(right)-size(details)-3
    const label=room>0?[title(trim(model.text,room),soft),'  ']:''
    lines.push(inset(w,bg,split(w-4,[label,details],right)))
  }
  return lines
}

// Both the painted tabs and hit regions use terminal cells, including wide glyphs.
function navigation(ui,w) {
  const t=ui.t
  let labels=tabNames.map((key,i)=>i+' '+t(key))
  const total=()=>labels.reduce((n,label)=>n+widthOf(label)+2,0)
  if(total()>w-4)labels=t('compact').split('|').map((s,i)=>i+' '+s)
  if(total()>w-4)labels=labels.map(s=>s.replace(' ',''))
  if(total()>w-4)labels=labels.map(x=>x[0])
  const gaps=labels.length-1
  const gap=clamp(Math.floor((w-4-total())/gaps),0,2)
  const extra=clamp(Math.floor((w-4-total()-gaps*gap)/(2*labels.length)),0,w>=122?3:1)
  const spans=[], zones=[]
  let x=3 // SGR coordinates start at 1. The inset is two cells.
  for (const [i,label] of labels.entries()) {
    if (i) {spans.push(pad(gap)); x+=gap}
    const text=pad(extra+1)+label+pad(extra+1)
    const end=x+widthOf(text)
    zones.push({start:x,end})
    spans.push(ui.tab===tabs[i]?piece(text,black,true,mint):sub(text))
    x=end
  }
  const note=ui.telemetry?.mode===2?'F4 '+t('scopeView'):ui.observer?t('originalWindow'):ui.question?t('waiting'):(process.env.HERETIC_RTX_NAME||'RTX')
  const right=x+widthOf(note)+4<=w?muted(note):''
  return {line:inset(w,raised,split(w-4,spans,right)),zones}
}

function layout(ui,columns,rows) {
  // Keep the last cell and line free to prevent terminal wrap and scrolling.
  const w=columns-1, height=rows-1
  if (w<58 || height<14) return null
  const nav=navigation(ui,w)
  const top=[...masthead(ui,w,ui.tab===4 && height<24?19:height),nav.line]
  return {w,height,top,zones:nav.zones}
}

export function tabAt(ui,columns,rows,x,y) {
  const screen=layout(ui,columns,rows)
  if (!screen || y!==screen.top.length) return -1
  return tabs[screen.zones.findIndex(({start,end})=>x>=start && x<end)] ?? -1
}

// Paint the popup and derive click targets from the same terminal cell widths.
function exportDialog(ui,w,height){
  const t=ui.t, prompt=ui.tools.exportPrompt
  const width=Math.min(78,w), left=Math.floor((w-width)/2), inner=width-6
  const lines=[], border=title('│',mint)
  const edge=(a,b)=>lines.push(row(w,bg,pad(left),title(a+'─'.repeat(width-2)+b,mint)))
  const line=(...content)=>{
    const cells=fit(width-2,'  ',fit(inner,...content),'  ')
    lines.push(row(w,bg,pad(left),border,cells.map(s=>({...s,fill:s.fill||panel})),border))
  }
  const center=value=>line(pad(Math.floor((inner-size(parts(value)))/2)),value)
  const roomy=height>=19
  edge('╭','╮')
  if(!prompt && ui.trialSave){
    const p=ui.trialSave
    if(p.reference?.localARA && p.state==='select'){
      line(title('#'+p.trial+'   '+p.reference.title,gold))
      line(title(t('trialReference'),blue))
      if(roomy)line(rule(inner))
      for(const note of p.reference.notes)line(piece(note))
      line(title(t('trialRefLocal'),gold))
      for(const [merged,label] of [[false,t('trialAdapter')],[true,t('trialMerged')]]){
        const active=p.merged===merged
        const size=merged && p.bytes?'  ≈ '+(p.bytes/2**30).toFixed(2)+' GiB':''
        line(piece((active?' › ':'   ')+label+size,active?black:ink,true,active?mint:panel))
      }
      if(roomy)line(sub(t('trialNewFolder')))
      center(title(t('chooseKeys'),mint))
      edge('╰','╯')
      return {lines,top:Math.floor((height-lines.length)/2)}
    }
    if(p.reference && (p.state==='reference' || p.state==='select')){
      const ref=p.reference
      line(title('#'+ref.trial+'   '+ref.title,gold))
      line(title(t('trialReference'),blue))
      if(roomy)line(rule(inner))
      for(const note of ref.notes)line(piece(note))
      if(p.state==='select'){
        line(title(t('trialMerged'),mint))
        line(sub('output\\   '+(p.bytes?'≈ '+(p.bytes/2**30).toFixed(2)+' GiB':'')))
        line(sub(t('trialRefDownload')))
        if(roomy)line(sub(t('trialNewFolder')))
        center(title(t('trialRefConfirm'),gold))
      }else{
        line(sub(t('trialReferenceOnly')))
        center(title(t('trialClose'),mint))
      }
      edge('╰','╯')
      return {lines,top:Math.floor((height-lines.length)/2)}
    }
    line(split(inner,title(t('trialOutput')+'   #'+p.trial,gold),title(p.precision,blue)))
    line(sub(p.label||'—'))
    line(rule(inner))
    if(p.state==='select'){
      const choice=(selected,text)=>line(piece((selected?' › ':'   ')+text+'  ',
        selected?black:ink,true,selected?mint:panel))
      choice(!p.merged,t('trialAdapter'))
      choice(p.merged,t('trialMerged'))
      if(roomy)line()
      const extra=p.precision==='BF16'?'':'  + '+p.precision+' GGUF'
      if(p.merged)line(title('BF16'+(p.bytes?'  ≈ '+(p.bytes/2**30).toFixed(2)+' GiB':'')+extra,gold))
      else line(sub('adapter_model.safetensors + adapter_config.json'))
      line(sub(t('trialNewFolder')))
      if(roomy)line()
      center(title(t('chooseKeys'),mint))
    }else if(p.state==='saving'){
      line(title(t(p.merged?'trialMerged':'trialAdapter'),mint))
      line(sub(t('trialPhase_'+p.phase)))
      if(Number.isFinite(p.percent))line(meter(inner-7,p.percent/100),title('  '+p.percent+'%'))
      line(sub(t('trialPleaseWait')))
    }else{
      line(title(t(p.state==='done'?'trialSaved':'trialSaveError'),p.state==='done'?mint:red))
      let text=p.state==='done'?'output\\'+p.folder:p.error
      for(let n=0;n<4 && text;n++){
        const chunk=widthOf(text)<=inner?text:trim(text,inner).slice(0,-1)
        line(piece(chunk,ink))
        text=text.slice(chunk.length)
      }
      if(p.state==='error')line(sub(t('seeLogs')))
      center(sub(t('trialClose')))
    }
    edge('╰','╯')
    return {lines,top:Math.floor((height-lines.length)/2)}
  }
  const {format,quality,mixed,output,proceed}=prompt
  if(prompt.ara){
    line(title(t('qAraAsk'),gold))
    line(sub(fileTail(prompt.ara.folder,inner)))
    if(roomy)line()
    line(title(t('qAraScope'),blue))
    line(piece(t('qAraKeep'),proceed?mint:soft))
    line(piece(t('qAraTune'),proceed?soft:mint))
    if(roomy)line()
    line(sub(t('qAraResume')))
  }else if(prompt.decision){
    const d=prompt.decision
    const stage={block_joint:'qStageJoint',scale_kl:'qStageScale',actual_kl:'qStageKL'}[d.stage]
    line(title('!  '+t('qSaveGate'),gold))
    line(title(stage?t(stage):d.stage,blue))
    line(sub(fileTail(output+'.gguf',inner)))
    line(piece(t('qReportSplit')+' KL '+Number(d.kl).toFixed(7)+' · Top-1 '+d.matches+'/'+d.positions+' ('+(100*d.matches/d.positions).toFixed(2)+'%)',ink))
    if(roomy)line()
    line(title(t('qSaveAsk'),mint))
    line(piece(t('qSaveProtect'),soft))
    line(piece(t(d.terminal?'qSaveNoFinal':'qSaveNoStage'),soft))
    if(roomy)line()
  }else if(prompt.disk?.kind==='output'){
    const d=prompt.disk
    const errors={absolute:'qDiskAbsolute',drive:'qDiskDrive',space:'qDiskSpace',
      write:'qDiskWrite',exists:'qDiskExists',path:'qDiskFolderError'}
    // The output preflight includes the safety margin in its required bytes.
    const gib=(bytes,round)=>(round(bytes/2**30*100)/100).toFixed(2)+' GiB'
    line(split(inner,title('!  '+t('qDiskChoose')+'  '+d.drive,gold),title(d.profile || '',blue)))
    line(piece(t('qDiskUse'),soft))
    line(piece(t('qDiskSeparate'),soft))
    if(roomy)line()
    line(split(inner,sub(t('qDiskSize')),title(gib(d.bytes,Math.ceil),ink)))
    line(split(inner,sub(t('qDiskFree')),title(Number.isFinite(d.free)?gib(d.free,Math.floor):'—',gold)))
    if(roomy)line()
    line(title(t('qDiskPath'),mint))
    line(piece(folderText(prompt.draft+'▏',inner),ink,true,raised))
    if(prompt.error)line(title(t(errors[prompt.error] || 'qDiskFolderError'),red))
    else line()
  }else if(prompt.disk){
    const d=prompt.disk
    const needed=(Math.ceil((1+d.bytes/2**30)*100)/100).toFixed(2)
    line(title(t('qNoSpace')+'  '+d.drive,gold))
    line(piece(t(d.kind==='last'?'qDiskLast':'qDiskStep'),soft))
    if(d.kind==='last')line(piece(t('qDiskRecord'),soft))
    if(roomy)line()
    line(sub(t('qDiskSize')+'   '+needed+' GiB'))
    line(title(t('qDiskPath'),mint))
    line(piece(fileTail(prompt.draft+'▏',inner),ink,true,raised))
    if(prompt.error)line(title(t(prompt.error==='space'?'qDiskSpace':'qDiskError'),red))
    else line()
  }else if(prompt.start){
    line(split(inner,title(t('qUltraTitle'),gold),title(t('qMode_high_plus')+' · '+prompt.percent+'%',blue)))
    line(sub(fileTail(output+'.gguf',inner)))
    line()
    line(title(t('qUltraDisk'),gold))
    line(title(t('qUltraTime'),gold))
    line(title(t('qUltraDays'),gold))
    if(roomy)line()
    line(piece(t('qUltraData'),soft))
    line()
  }else{
    const steps=[]
    if(quality==='high_plus')steps.push('qNextPlus')
    if(prompt.portable){
      steps.push(mixed?'qPortableRco':'qNextFixed','qPortableInfo','qPortableSave')
    }else{
      steps.push(!mixed?'qNextFixed':quality==='fast'?'qNextFast':'qNextRco')
      if(quality==='high' || quality==='high_plus')steps.push('qNextKl','qNextJoint',quality==='high_plus'?'qNextPost24':'qNextScale')
      if(mixed && quality==='balanced')steps.push('qNextBalanced')
      steps.push('qNextSave')
    }
    line(split(inner,title('✓ '+t('qMeasured'),mint),title(format+' · '+t('qMode_'+quality),blue)))
    line(sub(fileTail(output+'.gguf',inner)))
    if(roomy)line()
    line(title(t('qContinue')))
    for(const [i,key] of steps.entries())line(title('0'+(i+1)+'  ',violet),piece(t(key),soft))
    if(roomy)line()
    const warning={fast:mixed?'qFastWarning':'qTimeWarning',balanced:'qBalanceWarning',high:'qHighWarning',high_plus:'qUltraWarning'}[quality]||'qTimeWarning'
    line(chip('!',gold),title(' '+t(warning),gold))
    const storage=t('qStorageWarning')
    line(title(widthOf(storage)<=inner?storage:t('qStorageShort'),gold))
  }

  const button=(label,active)=>piece(' '+(active?'› ':'  ')+label+'  ',active?black:ink,true,active?mint:raised)
  const yesNo=prompt.decision || prompt.ara
  const outputPath=prompt.disk?.kind==='output'
  const start=button(t(yesNo?'qSaveYes':outputPath?'qUltraConfirm':prompt.disk?'qDiskSave':prompt.start?'qUltraConfirm':'qExport'),proceed)
  const later=button(t(yesNo?'qSaveNo':prompt.start || prompt.disk?'qUltraCancel':'qLater'),proceed===false)
  const gap=3, a=widthOf(start.text), b=widthOf(later.text)
  const offset=Math.floor((inner-a-b-gap)/2)
  const buttonRow=lines.length
  line(pad(offset),start,pad(gap),later)
  center(sub(t(prompt.decision?'qSaveGateKeys':outputPath?'qDiskChooseKeys':prompt.disk?'qDiskKeys':prompt.start || prompt.ara?'qUltraKeys':'qNextKeys')))
  edge('╰','╯')
  const top=Math.floor((height-lines.length)/2)
  const x=left+3+offset+1
  return {lines,top,y:top+buttonRow+1,start:x,firstEnd:x+a,later:x+a+gap,end:x+a+gap+b}
}

export function exportActionAt(ui,columns,rows,x,y){
  if(!ui.tools.exportPrompt || columns<59 || rows<15)return null
  const box=exportDialog(ui,columns-1,rows-1)
  if(y!==box.y)return null
  if(x>=box.start && x<box.firstEnd)return 'export'
  if(x>=box.later && x<box.end)return 'later'
  return null
}

const storedProfile=file=>file.profile==='NVFP4' && file.nvfp4_mode?'NVFP4 '+file.nvfp4_mode:file.profile
const refineSaveHint=mode=>({both:'qNvfp4Save',safetensors:'qNvfp4SafeOnly',gguf:'qNvfp4GgufOnly'})[mode] || 'qRefineSelectHint'

function toolRows(ui,w,space,leftPane=false){
  const q=ui.tab===4, t=ui.t, tool=ui.tools, status=tool.server
  if(q && !leftPane && !tool.job && !tool.editing && !tool.confirming && !tool.exportPrompt &&
     ui.telemetry.mode===0 && ui.telemetry.samples.length && w>=100 && space>=15)
    return quantLogRows(ui,w,space,true)
  const rows=[]
  const index=q?tool.qIndex:tool.webIndex
  const line=(i,label,content,color=ink)=>{
    const selected=i===index,fill=selected?raised:panel
    const lw=w>88?26:Math.min(21,Math.floor(w*.31))
    rows.push(inset(w,fill,title(selected?'›  ':'   ',mint),
      fit(lw,piece(label,selected?mint:soft,selected)),
      Array.isArray(content)?content:piece(q && i===2?fileTail(content,w-lw-7):content,color,selected)))
  }
  const banner=(left,right,color=mint)=>rows.push(inset(w,bg,split(w-4,title(left,color),sub(right))))
  const folderLine=folder=>{
    const label=t('qDiskDestination')+'  '
    rows.push(inset(w,bg,sub(label),title(folderText(folder,w-4-widthOf(label)),mint)))
  }
  if(q && tool.editing==='bpw'){
    const p=tool.profile, value=tool.enteredBpw
    const limits=p?.bpwRange?.map(formatBpw).join(' – ') || '—'
    banner(t('qManual'),p?.profile || '—')
    rows.push(inset(w,panel,sub(t('modelSource')+'   '),title(tool.source?.folder || '—',blue)))
    rows.push(inset(w,panel,sub(t('qBpwRange')+'   '),title(limits+' bpw',gold)))
    if(p?.bpw)rows.push(inset(w,panel,sub(t('qBpwDefault')+'   '+formatBpw(p.bpw)+' bpw')))
    rows.push(inset(w,raised,title(t('qTarget')+'   '),title(tool.draft+'▏',gold),sub('  bpw')))
    if(value!=null){
      const estimate=tool.estimatedGiB(value)
      if(estimate!=null)rows.push(inset(w,panel,sub(t('qBpwSize')+'   '),title(estimate.toFixed(2)+' GiB',mint)))
      rows.push(inset(w,panel,sub('quantization\\'+p.sub+'\\')))
      rows.push(inset(w,panel,title(fileTail(tool.outputName(value)+'.gguf',w-4),ink)))
      rows.push(inset(w,bg,sub(t(tool.repair?'qApproval':'qExport'))))
    }else if(tool.draft){
      rows.push(inset(w,panel,title(t('qBpwInvalid'),gold)))
    }
    return rows
  }
  if(q && tool.confirming==='plus'){
    const plan=tool.plusPlan, num=n=>n.toLocaleString('en-US')
    banner(t('qMode_high_plus'),tool.format+' · GSQ')
    rows.push(inset(w,raised,title('‹  '+(tool.plus.draft||'_')+'%  ›   ',gold),title(t('qPlusTitle')+'   1–100%',mint)))
    if(plan){
      rows.push(inset(w,panel,title('≤'+num(plan.tokens)+' tokens  ·  ≤'+num(plan.steps)+' Lion steps',blue)))
      if(space>=8)rows.push(inset(w,panel,sub('1% = 4,096,000 · 100% = 335,544,320 tokens')))
      if(space>=9)rows.push(inset(w,panel,sub(t('qPlusWindows').replace('{n}',num(plan.windows)))))
    }else rows.push(inset(w,raised,title(t('qPlusRange'),red)))
    rows.push(inset(w,panel,piece(t('qPlusSource'),mint)))
    rows.push(inset(w,panel,piece(t('qPlusWarning'),gold)))
    if(space>=7)rows.push(inset(w,bg,sub(t('qPlusKeys'))))
    return rows
  }
  if(q && tool.confirming==='measure'){
    const {source,fresh}=tool.measurement
    banner(t('qRecords'),t(source.id?'qRebuild':'qMeasure'))
    rows.push(inset(w,panel,title(source.folder+'  ·  '+source.name,blue)))
    if(space>=11)rows.push(row(w,bg))
    for(const reset of [false,true]){
      const selected=reset===fresh, color=reset?gold:mint
      rows.push(inset(w,selected?raised:panel,title(selected?'›  ':'   ',color),
        title(t(reset?'qFresh':'qReuse'),selected?color:ink)))
      const hint=reset?(tool.sourceInfo?.portable?'qPortableFresh':'qFreshHint'):source.id?'qReuseRepairHint':'qReuseHint'
      if(reset || space>=7)rows.push(inset(w,panel,piece('   '+t(hint),reset?gold:soft)))
      if(!reset && space>=11)rows.push(row(w,bg))
    }
    if(space>=7)rows.push(inset(w,panel,sub('   '+t('qFreshScope'))))
    if(space>=8 && !source.id && tool.profile?.rco)rows.push(inset(w,bg,sub(t('qSharedScan'))))
    return rows
  }
  if(q && tool.confirming==='resume'){
    const c=tool.resumeChoice
    banner(t('qResume'),t('qMode_'+(c.quality||'high'))+(c.gsq_percent?' '+c.gsq_percent+'%':'')+' · '+c.status)
    rows.push(inset(w,panel,title(c.source+' · '+storedProfile(c)+' · '+c.name,blue)))
    if(c.output_dir)folderLine(c.output_dir)
    if(c.quality?.startsWith('refine'))rows.push(inset(w,panel,title(t(c.protect_ara?'qAraOn':'qAraOff'),mint)))
    if(c.profile==='NVFP4' && c.quality?.startsWith('refine'))
      rows.push(inset(w,raised,title(t('qRefineOutput')+'   '+t('qRefineFormat_'+(c.refine_output??'both')),gold)))
    if(c.status==='save decision')rows.push(inset(w,raised,title(t('qSaveDeferred'),gold)))
    else if(c.replace)rows.push(inset(w,raised,title(t('qResumeReplace'),red)))
    rows.push(inset(w,panel,title(t('qResumeAsk'),gold)))
    return rows
  }
  if(q && tool.confirming==='refine'){
    const file=tool.approval
    const dual=tool.nvfp4Refining
    banner(t('qMode_'+tool.quality),storedProfile(file)+(Number.isFinite(file.bpw)?' · '+formatBpw(file.bpw)+' bpw':''))
    if(dual){
      rows.push(inset(w,raised,title(t('qRefineOutput')+'   ←  '+t('qRefineFormat_'+file.refine_output)+'  →',gold)))
      if(tool.refineBytes>0)rows.push(inset(w,panel,sub(t('qRefineSpace')+'   '),title('≈ '+Math.ceil(tool.refineBytes/2**30)+' GiB',blue)))
      if(file.refine_output!=='both')rows.push(inset(w,panel,piece(t('qRefineNeedsBoth'),gold)))
    }
    rows.push(inset(w,panel,title(t(file.protectAra?'qAraOn':'qAraOff'),mint)))
    if(dual && space>=11)rows.push(inset(w,panel,sub('BF16  '+folderText(file.source,w-12))))
    rows.push(inset(w,panel,sub(folderText(file.folder,w-6))))
    rows.push(inset(w,panel,title('→  '+fileTail(file.output+(dual && file.refine_output==='safetensors'?'/':'.gguf'),w-9),blue)))
    rows.push(inset(w,panel,piece(tool.refineHint,mint)))
    if(dual)rows.push(inset(w,panel,piece(t('qNvfp4Tokens').replace('{tokens}',tool.refineTokens),blue)))
    const hints=dual?['qNvfp4Scope','qNvfp4Eval',refineSaveHint(file.refine_output)]:
      file.portable?['qPortableInfo','qRefineSafe']:['qRefineInfo','qRefineDisk','qRefineSafe']
    for(const key of hints)
      rows.push(inset(w,panel,piece(t(key),key==='qRefineDisk'?gold:ink)))
    rows.push(inset(w,raised,title(t('qRefineConfirm'),mint)))
    return rows
  }
  if(q && tool.confirming==='repair'){
    const file=tool.approval
    if(file.fresh)rows.push(inset(w,raised,title(t('qFresh')+'  ·  '+t(file.portable?'qPortableFresh':'qFreshHint'),gold)))
    const target=file.targetBpw ?? tool.formats.find(x=>x.profile===file.profile)?.bpw
    const change=Number.isFinite(file.bpw) && target && Math.abs(file.bpw-target)>=.001
      ? '  '+formatBpw(file.bpw)+' → '+formatBpw(target)+' bpw' : target?'  '+formatBpw(target)+' bpw':''
    banner(t('qApproval'),storedProfile(file)+change+' · '+t('qMode_'+file.quality)+(file.percent?' '+file.percent+'%':''))
    rows.push(inset(w,panel,sub('   '+fileTail(file.folder,w-7))))
    rows.push(inset(w,panel,title('→  '+fileTail(file.output+'.gguf',w-7),blue)))
    if(space>=10)rows.push(row(w,bg))
    rows.push(inset(w,raised,chip('S',mint),title('  '+t('qSeparate'),mint)))
    rows.push(inset(w,panel,sub('     '+t('qSeparateHint'))))
    if(file.separateOnly){
      rows.push(inset(w,panel,title(t(file.noKL?'qNoKL':'qSeparateOnly'),gold)))
      return rows
    }
    if(space>=10)rows.push(row(w,bg))
    rows.push(inset(w,panel,chip('Y',red),title('  '+t('qRetire'),red)))
    rows.push(inset(w,panel,sub('     '+t('qGate'))))
    if(rows.length<space)rows.push(inset(w,panel,sub('     '+t('qGateNmse'))))
    return rows
  }
  // A running refinement has no editable settings. Use the live log view
  // at every height, including after a checkpoint resume or a resize.
  if(q && tool.job && (tool.refining || space<20 || ui.telemetry.samples.length && ui.telemetry.mode!==2)){
    const description=tool.jobOutput?fileTail(tool.jobOutput+(tool.jobRefineOutput==='safetensors'?'/':'.gguf'),Math.max(16,w-36)):t('qMeasure')
    const tight=space<=tool.displayedProgress.steps.length+2
    const elapsed=time(nowSeconds(tool.since))
    const units=tight && tool.displayedProgress.count.split(' · ')[0]
    if(!tight || !tool.downloadStatus && !tool.confirming)
      banner(t('qMode_'+tool.quality)+'  ·  '+description,units?units+'  '+elapsed:elapsed)
    if(tool.downloadStatus && !(tight && tool.confirming))rows.push(inset(w,raised,title('↓ '+tool.downloadStatus,gold)))
    if(tool.confirming)rows.push(inset(w,raised,title(t('qCancel'),gold)))
    if(tool.jobDirectory && space-rows.length>=4)folderLine(tool.jobDirectory)
    if(space-rows.length>=12 && tool.detail)rows.push(inset(w,bg,title(tool.detail,blue)))
    return rows.concat(quantLogRows(ui,w,space-rows.length))
  }
  if(space>=(q?25:16))rows.push(row(w,bg))
  if(q){
    const p=tool.profile
    const reserved=leftPane?1:1+tool.displayedProgress.steps.length+(tool.confirming?1:0)+(tool.job?2:0)
    const room=space-reserved
    const controls=tool.quantRows.length
    if(tool.downloadStatus)rows.push(inset(w,raised,title('↓ '+tool.downloadStatus,gold)))
    const bpw=tool.refining?tool.repair?.bpw:tool.job && tool.jobBpw!=null?tool.jobBpw:p?.bpw
    const dual=tool.qwenNvfp4 || tool.nvfp4Refining
    const target=dual?'W4 · PLE FP8 · BF16':bpw ? t('qTarget')+' '+formatBpw(bpw)+' bpw' : tool.sourceInfo?.architecture || 'llama.cpp b12977'
    const output=tool.job && tool.jobOutput || tool.outputName()
    const saving=tool.job && tool.nvfp4Refining?tool.jobRefineOutput:null
    const formats=tool.nvfp4Refining?t(saving?'qRefineFormat_'+saving:'qRefineSelect'):t('qRefineFormat_both')
    const filename=output+(tool.nvfp4Refining && !saving?'':saving==='safetensors'?'/':'.gguf')
    if(room>controls+rows.length){
      const source=tool.source?.folder==='models'?ui.stats.modelLabel:tool.source?.name
      banner(dual?'NVFP4   /   '+formats:tool.refining?(tool.repair?.portable?'GGUF   /   BF16':'GGUF   /   ARA BF16'):p?.rco?'GGUF   /   GSQ & RCO inspired':tool.sourceInfo?.portable?'GGUF':'GGUF   /   llama.cpp',
        tool.job?time(nowSeconds(tool.since)):tool.jobStatus?t(tool.jobStatus):trim(source || '—',Math.min(26,w-36)))
    }
    if(tool.checkpoint && !tool.job){
      const c=tool.checkpoint
      const mode=t('qMode_'+(c.quality||'high'))+(c.gsq_percent?' '+c.gsq_percent+'%':'')
      const drive=c.output_dir?c.output_dir.slice(0,2)+' · ':''
      line(7,t('qResume'),'‹ '+drive+mode+' · '+storedProfile(c)+' · '+(c.status==='save decision'?t('qDecisionPending'):c.status)+' · '+c.name+' ›',mint)
    }
    if(tool.refining){
      const list=tool.sourcePicker, selected=tool.repair
      const prefix=(list.indexOf(selected)+1)+'/'+list.length+'  '
      line(0,t('modelSource'),selected?prefix+'‹ '+folderText(selected.folder,w-(w>88?46:38))+' ›':tool.refineMissing,blue)
    }else line(0,t('modelSource'),tool.source?'‹ '+tool.source.folder+' ›'+(tool.repair?'':'   '+tool.source.name):t('qMissing'),blue)
    line(1,t('qFormat'),p?(tool.repair?storedProfile(tool.repair):'‹ '+p.profile+' ›')+'   '+target:'—',gold)
    const inputMode=tool.job?tool.jobNvfp4Mode:tool.nvfp4Mode
    if(tool.choosingNvfp4){
      const choices=tool.job?[title((inputMode || '—')+' ',mint)]:
        nvfp4Modes.map(m=>m===inputMode?title('‹ '+m+' › ',mint):sub(m+' '))
      const detail=inputMode==='W4A4'?'Blackwell FP4':inputMode?t('qNvfp4_'+inputMode):''
      line(tool.nvfp4Row,t('qNvfp4Mode'),[choices,' ',sub(detail)])
    }
    if(tool.hasNvfp4Quality && !tool.refining){
      line(tool.qualityRow,t('qQuality'),'‹ '+t('qNvfp4New')+' ›   '+t('qNvfp4Choose'),mint)
    }else if(p?.rco || tool.nvfp4Refining){
      const mode=tool.quality
      const goal={fast:t('qFastTime'),balanced:t('qBalanceTime'),high:t('qHighTime')}[mode]
      line(tool.qualityRow,t('qQuality'),'‹ '+t('qMode_'+mode)+' ›   '+(tool.refining?tool.refineHint:mode==='high_plus'?(tool.job?tool.plusPercent+'%':t('qPlusEdit')):t('qQualityTarget')+' '+goal),mint)
    }
    if(space>=15 && !tool.refining && !tool.repair && room-rows.length>6){
      let choices=[], used=0
      for(const option of tool.formats){
        const name=' '+option.profile+' '
        if(used+widthOf(name)+1>w-4){
          if(room-rows.length>6)rows.push(inset(w,panel,choices))
          choices=[];used=0
        }
        choices.push(option===p?chip(option.profile,gold):muted(name),' ')
        used+=widthOf(name)+1
      }
      if(choices.length && room-rows.length>6)rows.push(inset(w,panel,choices))
    }
    if(tool.refining){
      const m=tool.repair?.lastScores
      if(m && [m.kl,m.top1,m.nmse].every(Number.isFinite) && space-rows.length>2)
        rows.push(inset(w,panel,sub(t('qRefineLast')+(dual?' 128k   ':'   ')),title('KL '+m.kl.toFixed(5)+'   Top-1 '+m.top1.toFixed(2)+'%   NMSE '+m.nmse.toFixed(5),violet)))
      const alpaca=tool.repair?.lastAlpaca
      if(dual && alpaca && space-rows.length>2)
        rows.push(inset(w,panel,sub('harmless_alpaca   '),title('KL '+alpaca.kl.toFixed(6)+'   Top-1 '+alpaca.matches+'/100',blue)))
      line(2,t('qFilename'),tool.editing?tool.draft+'▏':tool.repair?filename:'—',tool.editing?gold:ink)
      line(4,dual?'NVFP4':'GGUF',tool.repair?t('qRefineStart')+'   →   '+(dual?formats:p.sub):tool.refineMissing,tool.repair?mint:faint)
      if(room>rows.length)rows.push(inset(w,bg,sub(t(dual?refineSaveHint(saving):'qRefineSafe'))))
      if(room>rows.length)rows.push(inset(w,bg,sub(t(dual?'qNvfp4Scope':tool.repair?.hereticArchive?'qHereticArchive':tool.repair?.portable?'qPortableInfo':'qRefineInfo'))))
      if(leftPane && space-rows.length>=3)rows.push(...logRows(ui,w,space-rows.length,true))
      else if(tool.progress?.config.quality?.startsWith('refine') && space-rows.length>=3)
        rows.push(...quantLogRows(ui,w,space-rows.length))
      return rows
    }
    line(2,t('qFilename'),tool.editing?tool.draft+'▏':tool.qwenNvfp4?output:filename,tool.editing?gold:ink)
    if(tool.qwenNvfp4){
      line(4,'NVFP4',t('qDual')+'   →   NVFP4',mint)
    }else{
      const layers=tool.sourceInfo?.layers
      line(3,t('qRecords'),t(tool.repair?'qRebuild':'qMeasure')+'  ›'+(w>=84 && layers?'   ·   '+t('layerCount',layers):''),violet)
      line(4,'GGUF',t(tool.repair?'qApproval':'qExport')+'   →   '+(p?.sub||'—'),mint)
      line(5,t('qManual'),p?.bpwRange?p.bpwRange.map(formatBpw).join(' – ')+' bpw':t('qBpwFixed'),p?.bpwRange?gold:faint)
    }
    const directory=tool.job && tool.jobDirectory
    if(directory)folderLine(directory)
    else if(rows.length<room){
      const local='quantization\\'+(p?.sub||'—')+'\\'
      rows.push(inset(w,bg,sub(local),title(fileTail(filename,w-4-widthOf(local)),soft)))
    }
    if(rows.length<room && (tool.job || tool.detail))rows.push(inset(w,bg,title(tool.detail,blue)))
    if(rows.length<room){
      const tokens={balanced:'2,048,000',high:'4,096,000'}[tool.quality]
      const hint=tool.qwenNvfp4?t(inputMode && inputMode!=='W4A4'?'qDualRuntimeHint':'qDualHint'):
        tool.repair?.hereticArchive?t('qHereticArchive'):tool.repair?t('qRepairHint'):tool.sourceInfo?.portable?t('qPortableInfo'):!p?.rco?t('qFixed'):tool.job?t('qCapture'):
        tokens?t('qMix')+' '+tokens+' tokens':tool.quality==='high_plus'?t('qPlusSource'):t('qCal')
      rows.push(inset(w,bg,sub(hint)))
    }
    if(tool.choosingNvfp4 && rows.length<room)rows.push(inset(w,bg,sub(t('qNvfp4Hint'))))
  }else{
    const online=status.online
    banner('Spring Boot   ·   '+t('webChat'),'127.0.0.1:18761')
    const state=tool.pending?'toolWorking':status.other?'chatOther':!online?'chatIdle':status.legacy?'chatOld':'chatAlive'
    const suffix=online && !status.legacy && !status.other?'    ·    '+t(status.busy?'toolWorking':status.loaded?'chatLoaded':'chatEmpty'):''
    rows.push(inset(w,bg,title('●  '+t(state)+suffix,online&&!status.other&&!status.legacy?mint:gold)))
    const file=tool.file
    const available=tool.servable
    const warning=file || available.find(f=>f.id===status.gguf) || available.find(f=>!f.servingOnly && f.loops>=2)
    if(warning?.loops>=2 && !warning.servingOnly)rows.push(inset(w,raised,title(t('qLoops',warning.loops),gold),sub('  '+warning.name)))
    const pick=t('chatPick')+(tool.original?'  ·  → '+t('chatOriginal'):'')+(available.length?'  ·  GGUF × '+available.length:'')
    const target=file?.original?t('chatOriginal')+'  ·  BF16  ·  '+file.name:file?file.profile+'  ·  '+file.name:tool.fileId?t('qMissing'):pick
    line(0,t('chatModel'),'‹ '+target+' ›',blue)
    line(1,'ON',t('chatStart'),online?faint:mint)
    line(2,'WEB',t('chatOpen'),gold)
    line(3,'OFF',t('chatStop'),online?red:faint)
    if(file?.original)rows.push(inset(w,bg,sub('models  ·  '+t('layerCount',file.layers)+'  ·  KV BF16 / Q8 / NVFP4')))
    else if(file)rows.push(inset(w,bg,sub('GGUF  ·  '+(file.size/2**30).toFixed(2)+' GiB  ·  '+file.name)))
    else if(tool.original && rows.length<space-1)rows.push(inset(w,bg,sub('→  BF16  ·  '+tool.original.name)))
    else if(available.length && rows.length<space-1)rows.push(inset(w,bg,sub('→  '+available[0].profile+'  ·  '+available[0].name)))
    if(file?.folder && /^[a-z]:[\\/]/i.test(file.folder) && rows.length<space)
      folderLine(file.folder.slice(0,Math.max(file.folder.lastIndexOf('\\'),file.folder.lastIndexOf('/'),3)))
    if(rows.length<space-1)rows.push(inset(w,bg,sub(t('chatHint'))))
  }
  if(tool.confirming)rows.push(inset(w,raised,title(t(q?'qCancel':'chatShutdown'),gold)))
  if(q && !leftPane && space-rows.length>=3)rows.push(...quantLogRows(ui,w,space-rows.length))
  else if(space-rows.length>=4)rows.push(...logRows(ui,w,space-rows.length,true))
  return rows
}

function nowSeconds(timestamp){return (Date.now()-timestamp)/1000}

function frame(ui,{w,height,top},now,scope) {
  const s=ui.study, t=ui.t, score={...scoreData(s),t}
  const ready=ui.ready && !ui.issue
  const space=height-top.length-1
  const body=[]
  let help
  if(ui.tab===ANALYSIS){
    body.push(...analysisView(ui,w,space))
    help=t('analysisKeys')
  } else if(ui.tab===6){
    const result=bankView(ui,w,space)
    body.push(...result.body)
    help=result.help
  } else if (ui.tab>=4) {
    body.push(...toolRows(ui,w,space))
    help=t(ui.tools.confirming==='refine'?'qRefineConfirm':ui.tools.confirming==='plus'?'qPlusKeys':ui.tools.confirming==='measure'?'qRecordKeys':ui.tools.confirming==='repair'?(ui.tools.approval.separateOnly?'qSaveKeys':'qRepairKeys'):ui.tools.confirming?'qConfirm':
      ui.tools.editing==='bpw'?(ui.tools.repair?'qBpwRepairKeys':'qBpwKeys'):
      ui.tools.editing?'qEdit':ui.tab===4 && ui.tools.job?'qRunning':'toolKeys')
  } else if (ui.tab===3) {
    body.push(...settings(ui,w,space))
    help=t('languageKeys')
  } else if (ui.tab===1) {
    body.push(...history(ui,w,space,score))
    const ref=ui.historyReference
    const action=ref?t(ref.exportHash?'trialOutput':'trialReferenceView'):t('trialOutput')+'   W '+t('webChat')
    help='Enter '+action+'   '+t('wheel')+'   '+t('histKeys',t(ui.eligible?'all':'onlyKL'))
  } else if(ui.tab===2) {
    body.push(...logRows(ui,w,space,true))
    help=t('logKeys')
  } else {
    const question=ui.question || ui.stopping
    const tall=space>=25 && !question
    if (space>=23 && !question) body.push(row(w,bg))
    body.push(...hero(ui,w,tall,now))
    if(!scope)body.push(usage(ui,w))
    if (ui.home || question) body.push(...menu(ui,w,space-body.length))
    if (!question) {
      const budget=space-body.length
      const cards=summary(ui,w,Math.min(9,budget-3),score)
      if (cards.length<=budget) body.push(...cards)
      const remaining=space-body.length
      if (s.scores.length>=12 && remaining>=6) {
        if (remaining>=8) body.push(row(w,bg))
        body.push(...trend(s,w,score,Math.min(clamp(Math.floor(space/5),5,11),space-body.length-3)))
        if (space-body.length>5) body.push(row(w,bg))
      } else if (space>=24 && remaining>3) body.push(row(w,bg))
    }
    body.push(...logRows(ui,w,space-body.length,ui.editing))
    if (ui.editing) help=t('editKeys')+(ui.question.kind==='path'?'   '+t('folderKey'):'')+'   Ctrl+S '+t('settings')
    else if (ui.stopping || ui.question) help=t('chooseKeys')+(ui.question?.kind==='checkbox'?'   '+t('checkKey'):'')
    else if (ui.home) help=t('goKeys')
    else help=t('navKeys')+'   '+t(ui.worker?'stopKey':'quitKey')
  }
  const all=[...top,...body].slice(0,height-1)
  while(all.length<height-1) all.push(row(w,bg))
  const notice=ui.closing?t('quitStopping'):ui.tab===6?'':ui.tools.lowDisk?t('qNoSpace')+'  '+ui.tools.lowDisk:ui.issue && ui.tab<4?t(ui.issue):
    ui.tab!==4 && ui.tools.downloadStatus || ui.notice
  const hints=ui.tab>=3 || ready ? help : t('reading')
  const footer=notice ? [title(notice,gold),widthOf(notice+hints)+8<=w?sub('    '+hints):''] : sub(hints)
  all.push(inset(w,raised,footer))
  if((ui.tools.exportPrompt || ui.trialSave) && !(ui.tab===6 && ui.bank.locked)){
    const dialog=exportDialog(ui,w,height)
    return all.map((line,i)=>dialog.lines[i-dialog.top] ??
      (i===height-1?row(w,bg):row(w,bg,line.spans.map(s=>muted(s.text)))))
  }
  return all
}

// Fade only the incoming pane. Navigation and dialog hit areas never move.
const Fade=createContext(5)
function Incoming({children}){
  const [level,setLevel]=useState(0)
  useEffect(()=>{
    const start=performance.now()
    const stop=frameClock(time=>{
      const next=Math.min(5,Math.round(5*(time-start)/170))
      setLevel(next)
      if(next===5)stop()
    })
    return stop
  },[])
  return h(Fade.Provider,{value:level},children)
}

function tint(hex,level){
  if(level===5)return hex
  const alpha=1-.68*(1-level/5)**2
  return '#'+[1,3,5].map(i=>Math.round(parseInt(hex.slice(i,i+2),16)*alpha+
    parseInt(bg.slice(i,i+2),16)*(1-alpha)).toString(16).padStart(2,'0')).join('')
}

// One Ink text node per line. Keep the style cache independent of user/log text.
const paintStyles=new Map()
function Line({data}) {
  const level=useContext(Fade)
  let text=''
  for(const span of data.spans){
    if(!span.text)continue
    const fill=span.fill || data.fill
    const key=span.color+fill+Number(!!span.bold)+Number(!!span.strike)+level
    let style=paintStyles.get(key)
    if(!style){
      style=chalk.hex(tint(span.color,level)).bgHex(tint(fill,level))
      if(span.bold)style=style.bold
      if(span.strike)style=style.strikethrough
      paintStyles.set(key,style)
    }
    text+=style(span.text)
  }
  return h(Text,{wrap:'truncate'},text)
}

// A real terminal cursor anchors the Windows IME candidate and composition UI.
function DraftCursor({x,y}){
  const {setCursorPosition}=useCursor()
  setCursorPosition({x,y})
  return null
}

export function Screen({ui,columns,rows,now=Date.now()/1000,animated=false,frameTime}) {
  const screen=layout(ui,columns,rows)
  if (!screen) return h(Text,{color:gold},ui.t('small'))
  const {w,height,top}=screen
  const scope=scopeHeight(ui,w,height-top.length-1)
  const lines=frame(ui,{...screen,height:height-scope},now,scope)
  if(scope && !animated)lines.splice(top.length,0,...scopeRows(ui,w,scope,frameTime))
  const content=lines.map((data,i)=>h(Line,{key:i,data}))
  const at=lines.findIndex(data=>data.canvas)
  if(at>=0){
    const canvas=lines[at].canvas
    if(animated)content.splice(at,canvas.length,h(LiveLayers,{key:'layers',canvas,Line}))
    else content.splice(at,canvas.length,...canvas.draw(frameTime??performance.now())
      .map((data,i)=>h(Line,{key:at+i,data})))
  }
  if(scope && animated)content.splice(top.length,0,h(LiveScope,{key:'scope',ui,w,height:scope,Line}))
  if(animated && ui.tab===6){
    const y=lines.findIndex(row=>row.caretX!==undefined)
    if(y>=0)content.push(h(DraftCursor,{key:'draft-cursor',x:lines[y].caretX,y}))
  }else if(animated && ui.telemetry.mode===0 && !ui.tools.exportPrompt && !ui.trialSave && !ui.tools.confirming &&
     !ui.question && !ui.stopping && !ui.editing && !ui.tools.editing){
    const pane=content.splice(top.length)
    content.push(h(Incoming,{key:'tab-'+ui.tab},...pane))
  }
  return h(Box,{width:screen.w,height:screen.height,flexDirection:'column',backgroundColor:bg},
    ...content)
}
