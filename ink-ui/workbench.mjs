// SPDX-License-Identifier: AGPL-3.0-or-later
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {join} from 'node:path'
import {createInterface} from 'node:readline'
import {clean} from './logs.mjs'
import {QuantProgress,refineSteps} from './quant-progress.mjs'

const next=(items,index,delta)=>items.length ? (index+delta+items.length)%items.length : 0
const local='http://127.0.0.1:18761'
const isNvfp4Parent=file=>file?.nvfp4Refinable===true && file.profile==='NVFP4' && file.nvfp4_mode==='W4A16'
const qualitySuffix={fast:'Fast',balanced:'Balance',high:'HQ',high_plus:'Ultra',
  refine:'Refine',refine16:'Refine16',refine24:'Refine24',refine32:'Refine32'}
const baseName=name=>name.replace(/(?:-(?:Fast|Balance|HQ|Ultra|Refine(?:16|24|32)?))+$/i,'')
const nvfp4BaseName=name=>baseName(name).replace(/(?:-(?:NVFP4|W4A(?:4|8|16)))+$/i,'')

export const nvfp4Modes=['W4A4','W4A8','W4A16']
const refineOutputs=['both','safetensors','gguf']
export const formatBpw=value=>value.toFixed(4).replace(/(\.\d{2})0+$/,'$1').replace(/(\.\d{3})0$/,'$1')

export class Workbench {
  constructor(ui,python,options) {
    this.ui=ui
    this.python=python
    this.options=options
  }
  qIndex=0
  selectedQuality='fast'
  plusPercent=1
  get plusPlan(){
    const percent=Number(this.plus?.draft)
    if(!Number.isInteger(percent) || percent<1 || percent>100)return null
    const tokens=Math.max(4_096_000,Math.round(335_544_320*percent/100))
    return {percent,tokens,steps:Math.ceil(tokens/4096),windows:Math.ceil(tokens/1024)}
  }
  exportPrompt=null
  lowDisk=''
  diskStop(drive){
    this.lowDisk=drive
    this.ui.notice=this.ui.t('qNoSpace')+'  '+drive
    this.ui.logs.add(this.ui.notice,'WARN')
    this.ui.dirty=true
  }
  diskPath(disk,send){
    const draft=disk.kind==='output' && disk.error?this.job?.outputDraft || '':''
    this.exportPrompt={disk,send,draft,replace:!!draft,proceed:true,error:disk.error}
    this.ui.dirty=true
  }
  diskAnswer(proceed){
    const p=this.exportPrompt
    if(!p?.disk)return
    const folder=p.draft.trim().replace(/^"(.*)"$/,'$1')
    if(proceed && !/^[a-z]:[\\/]/i.test(folder)){
      p.error='absolute'
      p.replace=true
      this.ui.dirty=true
      return
    }
    if(p.disk.kind==='output' && this.job)this.job.outputDraft=proceed?folder:''
    this.exportPrompt=null
    this.ui.dirty=true
    p.send(proceed?folder:null)
  }
  diskInput(value,key){
    const p=this.exportPrompt
    if(key.escape || key.ctrl && value==='c')this.diskAnswer(false)
    else if(key.return)this.diskAnswer(p.proceed)
    else if(key.tab || key.leftArrow || key.rightArrow)p.proceed=!p.proceed
    else if(key.backspace || key.delete || key.ctrl && value==='u'){
      p.draft=key.ctrl?'':Array.from(p.draft).slice(0,-1).join('')
      p.error=''
      p.replace=false
      p.proceed=true
    }
    else if(value && !key.ctrl && !key.meta){
      const input=value.replace(/[\r\n]+$/,'')
      const draft=(p.replace?'':p.draft)+clean(input)
      if(/[\r\n]/.test(input) || Array.from(draft).length>2048){
        p.error='path'
        p.replace=true
        p.draft=''
        this.ui.dirty=true
        return true
      }
      p.draft=draft
      p.replace=false
      p.proceed=true
      p.error=''
    }
    this.ui.dirty=true
    return true
  }
  warnUltra(percent,format,output,start){
    this.exportPrompt={quality:'high_plus',percent,format,output,start,proceed:false,key:this.selectionKey()}
    this.ui.dirty=true
  }
  selectionKey(){
    return JSON.stringify([this.sourcePath,this.source?.name,this.repair?.id,this.repair?.receipt,
      this.format,this.quality,this.outputName()])
  }
  answerExport(proceed){
    const prompt=this.exportPrompt, ui=this.ui
    if(!prompt)return
    if(prompt.disk)return this.diskAnswer(proceed)
    if(prompt.decision){
      if(this.job!==prompt.child)return
      const choice=proceed===true?'yes':proceed===false?'no':'later'
      this.exportPrompt=null
      ui.dirty=true
      ui.notice=choice==='later'?ui.t('qSaveDeferred'):''
      prompt.child.saveDeferred=choice==='later'
      prompt.child.stdin.write('save-answer '+prompt.decision.id+' '+choice+'\n')
      return
    }
    this.exportPrompt=null
    ui.dirty=true
    ui.notice=''
    if(prompt.ara){
      if(proceed==null)return
      if(ui.closing || prompt.ara.key!==this.selectionKey()){ui.notice=ui.t('qSelectionChanged');return}
      this.approval={...prompt.ara,protectAra:proceed}
      this.confirming='refine'
      return
    }
    if(prompt.start){
      if(!proceed){ui.notice=ui.t('qUltraCancelled');return}
      if(ui.closing || prompt.key!==this.selectionKey()){ui.notice=ui.t('qSelectionChanged');return}
      return prompt.start()
    }
    this.qIndex=4
    if(!proceed){
      ui.notice=ui.t('qDeferred')
      return
    }
    if(ui.tab!==4)ui.setTab(4)
    if(!this.source || !this.profile || this.repair || prompt.key!==this.selectionKey()){
      ui.notice=ui.t('qSelectionChanged')
      return
    }
    // Let the normal export path handle GPU availability and High Quality+ settings.
    return this.quant(false)
  }
  configurePlus(start){
    this.plus={draft:String(this.plusPercent),replace:true,start,expected:this.selectionKey()}
    this.confirming='plus'
  }
  plusInput(value,key){
    const p=this.plus
    if(key.escape || key.ctrl && value==='c'){
      this.confirming=''
      this.plus=null
    }else if(key.return){
      if(!this.plusPlan){this.ui.notice=this.ui.t('qPlusRange');return}
      this.confirming=''
      if(this.selectionKey()!==p.expected){this.ui.notice=this.ui.t('qMissing');this.plus=null;return}
      this.plusPercent=this.plusPlan.percent
      this.plus=null
      p.start(this.plusPercent)
    }else if(key.leftArrow || key.rightArrow || key.upArrow || key.downArrow){
      const delta=key.leftArrow || key.downArrow?-1:1
      p.draft=String(Math.max(1,Math.min(100,(this.plusPlan?.percent ?? this.plusPercent)+delta)))
      p.replace=true
    }else if(key.backspace || key.delete){
      p.draft=p.draft.slice(0,-1)
      p.replace=false
    }else if(/^\d+$/.test(value)){
      const draft=(p.replace?'':p.draft)+value
      p.draft=draft.length>3?'':draft
      p.replace=false
    }
  }
  get quality(){return this.profile?.rco || this.nvfp4Refining?this.selectedQuality:'fast'}
  get qualityRow(){return 6}
  get nvfp4Row(){return 8}
  nvfp4Mode=nvfp4Modes[0]
  get nvfp4Refining(){return this.format==='NVFP4' && !!refineSteps[this.selectedQuality]}
  get refineBytes(){return this.approval?.refineBytes?.[refineSteps[this.quality]]?.[this.approval.refine_output]}
  get choosingNvfp4(){return this.format==='NVFP4' && !this.refining && !this.repair}
  get hasNvfp4Quality(){
    return this.nvfp4Refining || this.qwenNvfp4 && this.refinable.some(isNvfp4Parent)
  }
  resumeIndex=0
  get checkpoints(){return this.ui.stats.quantResume || []}
  get checkpoint(){return this.checkpoints[this.resumeIndex] || this.checkpoints[0]}
  get quantRows(){
    const rows=this.refining || this.qwenNvfp4?[0,1,2,4]:[0,1,2,3,4,5]
    if(this.profile?.rco || this.hasNvfp4Quality)rows.splice(2,0,this.qualityRow)
    if(this.choosingNvfp4)rows.splice(2,0,this.nvfp4Row)
    if(this.checkpoint && !this.job)rows.unshift(7)
    return rows
  }
  webIndex=0
  format='Q4_K_M'
  sourcePath=''
  filename=''
  fileId=''
  server={}
  pending=''
  confirming=''
  editing=false
  jobBpw=null
  job=null
  jobStatus=''
  progress=null
  get displayedProgress(){
    if(this.job && this.progress)return this.progress
    const card=this.qIndex===7?this.checkpoint:null
    if(!card && this.progress && this.progressKey===this.selectionKey())return this.progress
    const profile=card?this.ui.stats.formats?.find(p=>p.profile===card.profile):this.profile
    const info=card?this.ui.stats.sources?.find(s=>s.folder===card.source):this.sourceInfo
    const config={quality:card?.quality??this.quality,mixed:!!profile?.rco,portable:!!info?.portable,layers:info?.layers,
      nvfp4Refine:card?card.profile==='NVFP4' && card.quality?.startsWith('refine'):this.nvfp4Refining,
      repair:card?!!card.replace:!!this.repair,measure:card?card.profile==='GSQ':this.qIndex===3 && !this.repair}
    const preview=new QuantProgress(config,card)
    if(card)preview.status='paused'
    return preview
  }
  detail=''
  downloads=new Set()
  get downloadStatus(){
    return this.downloads.size?this.ui.t('qDownloading')+'  ·  '+[...this.downloads].join(' + '):''
  }
  get refining(){return !!refineSteps[this.quality]}
  get refineMissing(){return this.ui.t(this.ui.stats.sources?.some(s=>s.portable)?'qPortableMissing':'qRefineMissing')}
  get refineTokens(){return ((refineSteps[this.quality]||0)*512000).toLocaleString('en-US')}
  get refineHint(){
    const steps=refineSteps[this.quality]
    if(this.nvfp4Refining)return this.ui.t('qNvfp4Refine').replace('{steps}',steps)
    if(this.repair?.portable)return steps+' · '+this.ui.t('qPortableRefine')
    return this.ui.t('qRefineHint').replace('{steps}',steps)
      .replace('{tokens}',this.refineTokens)
  }
  get refinable(){
    return this.files.filter(f=>f.folder && f.receipt && (f.portable || f.source?.split('/')[0]==='output') &&
      this.formats.some(p=>p.profile===f.profile && (p.rco || isNvfp4Parent(f))) &&
      this.ui.stats.sources?.some(s=>s.folder===f.source && (!isNvfp4Parent(f) || s.qwenNvfp4)))
  }
  get inputChoices(){
    const dual=new Set(this.refinable.filter(isNvfp4Parent))
    return [...(this.ui.stats.sources || []),...this.files.filter(f=>f.folder && (!f.servingOnly || dual.has(f)))]
  }
  get sources(){return this.refining?this.refinable:this.inputChoices}
  get sourcePicker(){return this.nvfp4Refining?this.inputChoices:this.sources}
  get sourceInfo(){
    const path=this.files.find(f=>f.folder===this.sourcePath)?.source || this.sourcePath
    return this.ui.stats.sources?.find(s=>s.folder===path)
  }
  get qwenNvfp4(){return this.choosingNvfp4 && !!this.sourceInfo?.qwenNvfp4}
  get formats(){return this.ui.stats.formats || []}
  get files(){return this.ui.stats.ggufs || []}
  // Restore-only GGUFs remain valid quantization and repair inputs.
  get servable(){return this.files.filter(f=>!f.hereticArchive)}
  get original(){return this.ui.stats.originalModel}
  get source(){return this.sources.find(s=>s.folder===this.sourcePath)}
  get profile(){return this.formats.find(s=>s.profile===this.format)}
  get file(){return this.fileId==='original'?this.original:this.servable.find(s=>s.id===this.fileId)}
  estimatedGiB(bpw){
    const data=this.sourceInfo?.portable || this.source?.portable ? this.sourceInfo : this.profile
    if(!Number.isFinite(data?.gibPerBpw) || !Number.isFinite(bpw))return null
    return bpw*data.gibPerBpw+(data.fixedGiB||0)
  }
  get repair(){return this.source?.id ? this.source : null}
  get name(){
    return this.filename || (this.repair ?
      Array.from(baseName(this.repair.name)).slice(0,100).join('')+'-R'+this.repair.id.slice(0,8) : this.source?.name || '')
  }
  get enteredBpw(){
    const limits=this.profile?.bpwRange
    const text=this.draft?.trim() || ''
    if(!limits || !/^[0-9]+(?:\.[0-9]{1,4})?$/.test(text))return null
    const n=Number(text)
    return n>0 && n<9 && n>=limits[0] && n<=limits[1] ? n : null
  }
  outputName(bpw=null){
    if(!this.name)return ''
    if(this.refining){
      const stem=this.filename || baseName(this.repair?.name||'').slice(0,105)+'-'+this.repair?.id.slice(0,8)
      const suffix='-'+qualitySuffix[this.quality]
      const base=Array.from(baseName(stem))
      const existing=new Set(this.files.filter(f=>f.profile===this.format && f.name)
        .map(f=>f.name.toLowerCase()))
      for(let index=1; ; index++){
        const end=(index===1?'':'-'+index)+suffix
        const name=base.slice(0,128-end.length).join('')+end
        if(!existing.has(name.toLowerCase()))return name
      }
    }
    if(bpw==null && this.repair)bpw=this.profile?.bpw
    const bits=bpw!=null && !this.filename?'-'+formatBpw(bpw)+'bpw':''
    const mode=this.choosingNvfp4?'-NVFP4-'+this.nvfp4Mode:''
    const suffix=bits+mode+(this.qwenNvfp4?'':'-'+qualitySuffix[this.quality])
    const strip=mode?nvfp4BaseName:baseName
    const stem=Array.from(strip(this.name)).slice(0,128-suffix.length).join('')
    return strip(stem)+suffix
  }
  get blocked(){return this.job || this.ui.worker || this.ui.observer || this.server.busy || this.server.loaded}
  sync(){
    if (!this.sourcePath && this.sources.length) this.sourcePath=this.sources[0].folder
    // Default only on entering this source. The status poll must not undo a user's choice.
    if(this.sourcePath!==this.lastSourcePath){
      this.lastSourcePath=this.sourcePath
      if(this.sourceInfo?.qwenNvfp4 && !this.repair && !this.job && !this.refining)this.format='NVFP4'
    }
    if((this.qwenNvfp4 || this.sourceInfo?.portable || this.qIndex===this.nvfp4Row) && !this.quantRows.includes(this.qIndex))this.qIndex=4
  }
  start(){
    this.refresh()
    this.timer=setInterval(()=>this.refresh(),3000)
  }
  close(){
    clearInterval(this.timer)
    this.job?.stdin.end('cancel\n')
  }
  refresh(){
    // Joining a scan from the log tab can start a tab refresh and an export together.
    if(!this.checking)this.checking=this.refreshServer().finally(()=>{this.checking=null})
    return this.checking
  }
  async refreshServer(){
    try {
      const response=await fetch(local+'/api/health',{signal:AbortSignal.timeout(1500),redirect:'error'})
      let health={}
      if(response.ok)health=await response.json()
      this.server={...health,online:true,legacy:!health.project,
        other:health.app!=='heretic-trial-chat' || !!(health.project && health.project!==this.ui.stats.project)}
    } catch { this.server={} }
    finally{if(this.ui.tab>=4)this.ui.dirty=true}
  }
  log(child,quant){
    for(const stream of [child.stdout,child.stderr]){
      const events=createInterface({input:stream,crlfDelay:Infinity})
      events.on('line',line=>{
        let text=clean(line)
        if(!text)return
        if(quant && this.job===child && /CUDA (?:error: )?out of memory|OutOfMemoryError|\b(?:CUDA|GPU) OOM\b|VRAM 부족/i.test(text))
          this.ui.telemetry.pressureAt=performance.now()
        if(quant && stream===child.stdout){
          if(this.job!==child)return
          if(text.startsWith('HERETIC-REFINE-OUTPUT ')){
            this.jobOutput=text.slice('HERETIC-REFINE-OUTPUT '.length)
            this.ui.dirty=true
            return
          }
          if(text.startsWith('HERETIC-SAVE ')){
            const decision=JSON.parse(text.slice('HERETIC-SAVE '.length))
            if(!/^[a-f0-9]{32}$/.test(decision.id))return
            this.confirming=''
            this.exportPrompt={decision,child,output:decision.output,proceed:null}
            this.ui.logs.add(this.ui.t('qSaveGate')+' · '+decision.stage,'WARN')
            this.ui.dirty=true
            return
          }
          if(text==='HERETIC-SAVED-SEPARATE'){child.savedSeparate=true;return}
          if(this.progress?.observe(text,data=>this.ui.telemetry.quant(data))){this.ui.dirty=true;return}
          if(text.startsWith('HERETIC-DISK-LOW ')){
            this.diskStop(text.slice('HERETIC-DISK-LOW '.length))
            return
          }
          if(text.startsWith('HERETIC-DISK-PATH ')){
            const data=JSON.parse(text.slice('HERETIC-DISK-PATH '.length))
            this.diskPath(data,path=>child.stdin.write('checkpoint '+JSON.stringify(path)+'\n'))
            return
          }
          if(text.startsWith('HERETIC-OUTPUT-PATH ')){
            const path=JSON.parse(text.slice('HERETIC-OUTPUT-PATH '.length))
            this.jobDirectory=clean(path)
            this.ui.logs.add(this.ui.t('qDiskDestination')+'  '+this.jobDirectory,'STAGE')
            this.ui.dirty=true
            return
          }
          const event=text.match(/^GSQ-DOWNLOAD ([+-]) (.+)$/)
          if(event){
            const [,op,label]=event
            if(op==='+')this.downloads.add(label)
            else this.downloads.delete(label)
            this.ui.dirty=true
            if(op==='-')return
            text=this.ui.t('qDownloading')+'  ·  '+label
            this.ui.logs.add(text,'STAGE')
            return
          }
          this.detail=text
        }
        this.ui.logs.add(text,/ERROR|Exception|Error:|Traceback/.test(text)?'ERROR':'TUI')
        this.ui.dirty=true
      })
    }
    child.stdin.on('error',()=>{})
    if(quant)child.once('error',error=>this.ui.logs.add(error.message,'ERROR'))
  }
  confirmRepair(file,targetBpw=null,fresh=false,percent=null){
    if(this.job || this.preparing || !file?.receipt)return
    if(file.servingOnly && !isNvfp4Parent(file))return
    if(isNvfp4Parent(file)){
      if(!this.refining)this.selectedQuality='refine'
      this.format=file.profile
      this.nvfp4Mode=file.nvfp4_mode
    }
    if(this.refining){
      if(!this.refinable.some(f=>f.id===file.id)){this.ui.notice=this.refineMissing;return}
      if(this.sourcePath!==file.folder)this.filename=''
      this.sourcePath=file.folder
      this.format=file.profile
      this.ui.setTab(4)
      this.qIndex=4
      const approval={...file,key:this.selectionKey(),output:this.outputName()}
      if(isNvfp4Parent(file) || file.portable && this.sourceInfo?.ara===false){
        this.approval={...approval,protectAra:isNvfp4Parent(file),refine_output:'both'}
        this.confirming='refine'
      }else this.exportPrompt={ara:approval,proceed:true}
      this.ui.dirty=true
      return
    }
    if(this.sourcePath!==file.folder)this.filename=''
    this.sourcePath=file.folder
    this.format=file.profile
    this.ui.setTab(4)
    this.qIndex=targetBpw==null?4:5
    if(this.quality==='high_plus' && percent==null){
      this.configurePlus(p=>this.confirmRepair(file,targetBpw,fresh,p))
      return
    }
    this.approval={...file,fresh,percent,quality:this.quality,targetBpw,output:this.outputName(targetBpw),
      separateOnly:file.quality_mode!==this.quality || !!file.noKL}
    this.confirming='repair'
  }
  async startRefine(file){
    if(this.preparing || this.job || this.exportPrompt)return
    this.preparing=true
    try{await this.refresh()}finally{this.preparing=false}
    const ui=this.ui
    if(ui.closing || this.blocked){ui.notice=ui.t('qBusy');ui.dirty=true;return}
    if(!this.refining || !this.repair || typeof file?.protectAra!=='boolean' ||
       this.nvfp4Refining && (!file.protectAra || !isNvfp4Parent(this.repair) || !refineOutputs.includes(file.refine_output)) ||
       file.key!==this.selectionKey() || file.profile!==this.format ||
       file.receipt!==this.repair.receipt || file.id!==this.repair.id || file.output!==this.outputName()){
      ui.notice=ui.t('qSelectionChanged');ui.dirty=true;return
    }
    const flags=file.protectAra?['--protect-ara']:[]
    if(this.nvfp4Refining && file.refine_output!=='both')flags.push('--refine-output',file.refine_output)
    this.runQuant(['--quality',this.quality,...flags,file.id,file.receipt,file.output],file.profile,file,null,true)
  }
  launchQuant(args){
    return spawn(this.python,['-u','-m','heretic.quantization',...args],
      {...this.options,env:{...(this.options?.env||process.env),HERETIC_INK_DISK:'1',HERETIC_INK_PROGRESS:'1',HERETIC_INK_SAVE:'1'}})
  }
  async quant(measure,approved=null,targetBpw=approved?.targetBpw ?? null,fresh=approved?.fresh ?? false,percent=approved?.percent ?? null,confirmed=false){
    if(this.ui.residuals?.proc){this.ui.notice=this.ui.t('qBusy');return}
    if(this.preparing || this.job || this.exportPrompt)return
    if(this.qwenNvfp4 && (measure || approved || targetBpw!=null || fresh || percent!=null))return
    if(this.refining || approved?.servingOnly){this.ui.notice=this.refineMissing;return}
    const source=this.source, selection=this.selectionKey()
    const plus=!measure && this.quality==='high_plus'
    if(plus && percent==null && !approved && !this.repair && source){
      this.configurePlus(p=>this.quant(false,null,targetBpw,fresh,p))
      return
    }
    if(plus && !confirmed && Number.isInteger(percent) && percent>=1 && percent<=100){
      this.warnUltra(percent,this.format,this.outputName(targetBpw),
        ()=>this.quant(false,approved,targetBpw,fresh,percent,true))
      return
    }
    this.preparing=true
    await this.refresh()
    this.preparing=false
    const ui=this.ui
    if(ui.closing)return
    if(this.blocked){ui.notice=ui.t('qBusy');ui.dirty=true;return}
    if(selection!==this.selectionKey()){ui.notice=ui.t(measure?'qMissing':'qSelectionChanged');ui.dirty=true;return}
    const output=measure?this.name:this.outputName(targetBpw)
    if(!this.source || !this.profile || this.repair && !approved ||
        plus!==(!measure && this.quality==='high_plus') ||
        plus && (!Number.isInteger(percent) || percent<1 || percent>100 ||
                 source?.folder!==this.source.folder || source.name!==this.source.name) ||
        fresh && (source?.folder!==this.source.folder || source.name!==this.source.name) ||
        approved && (!['separate','replace'].includes(approved.mode) ||
          approved.id!==this.repair?.id || approved.receipt!==this.repair?.receipt ||
          approved.quality!==this.quality || approved.output!==output || approved.profile!==this.format || approved.targetBpw!==targetBpw)){
      ui.notice=ui.t('qMissing');ui.dirty=true;return
    }
    const profile=measure?'GSQ':this.profile.profile
    const separate=!!approved && (approved.mode==='separate' || this.repair.quality_mode!==this.quality || !!this.repair.noKL)
    const args=approved?[separate?'--save-separate':'--replace-approved',approved.id,approved.receipt,approved.output]:
      [this.source.folder,profile,output]
    if(profile==='NVFP4' && !approved)args.unshift('--nvfp4-mode',this.nvfp4Mode)
    if(targetBpw!=null)args.unshift('--bpw',formatBpw(targetBpw))
    if(fresh)args.unshift('--fresh-measurements')
    if(plus)args.unshift('--gsq-percent',String(percent))
    if(!measure && this.quality!=='fast')args.unshift('--quality',this.quality)
    if(measure && this.quality!=='fast')args.unshift('--measure-quality',this.quality==='balanced'?'balanced':'high')
    return this.runQuant(args,profile,approved,targetBpw,separate)
  }
  async resume(saved,confirmed=false){
    if(!saved || this.job || this.preparing || this.exportPrompt)return
    const saveOnly=saved.status==='save decision' && saved.save_only===true
    if(saved.quality==='high_plus' && !confirmed && !saveOnly){
      const snapshot={...saved}
      this.warnUltra(saved.gsq_percent,saved.profile,saved.name,()=>this.resume(snapshot,true))
      return
    }
    this.preparing=true
    await this.refresh()
    this.preparing=false
    if(this.ui.closing || this.blocked || !this.checkpoints.some(c=>
      ['id','replace','quality','gsq_percent','name','profile','source','prior','save_only','protect_ara','nvfp4_mode','refine_output','output_dir'].every(k=>c[k]===saved[k]))){
      this.ui.notice=this.ui.t('qBusy');this.ui.dirty=true;return
    }
    if(saved.profile==='NVFP4' && refineSteps[saved.quality] &&
       (saved.replace || !saved.protect_ara || saved.nvfp4_mode!=='W4A16' ||
        !refineOutputs.includes(saved.refine_output??'both') ||
        !this.refinable.some(f=>isNvfp4Parent(f) && f.id===saved.prior && f.source===saved.source))){
      this.ui.notice=this.ui.t('qSelectionChanged')
      this.ui.dirty=true
      return
    }
    this.selectedQuality=Object.hasOwn(qualitySuffix,saved.quality)?saved.quality:'high'
    if(saved.gsq_percent)this.plusPercent=saved.gsq_percent
    if(saved.profile!=='GSQ')this.format=saved.profile
    if(saved.profile==='NVFP4')this.nvfp4Mode=saved.nvfp4_mode || nvfp4Modes[0]
    this.sourcePath=this.refining?(this.refinable.find(f=>f.id===saved.prior)?.folder||''):saved.source
    this.filename=saved.profile==='GSQ'?'':saved.name
    this.qIndex=4
    this.runQuant([saved.replace?'--resume-replace':'--resume',saved.id],saved.profile,
      saved.replace?saved:null,null,this.refining,saved)
  }
  runQuant(args,profile,approved,targetBpw,separate,card=null){
    const ui=this.ui
    if(ui.residuals?.proc){ui.notice=ui.t('qBusy');return}
    const scan=profile==='GSQ' && !approved ? {
      key:this.selectionKey(),quality:this.quality,format:this.format,mixed:!!this.profile?.rco,portable:!!this.sourceInfo?.portable,
      output:this.outputName(),proceed:false
    } : null
    const job=this.job=this.launchQuant(args)
    this.ui.telemetry.resetJob()
    this.progress=new QuantProgress({quality:this.quality,mixed:!!this.profile?.rco,nvfp4Refine:this.nvfp4Refining,
      layers:this.sourceInfo?.layers,portable:!!this.sourceInfo?.portable,
      measure:profile==='GSQ',repair:!!approved},card)
    this.progress.status='running'
    this.progressKey=this.selectionKey()
    this.lowDisk=''
    this.downloads.clear()
    // A resumed export keeps its original name even if it predates quality suffixes.
    const resuming=args[0]==='--resume' || args[0]==='--resume-replace'
    this.jobOutput=profile==='GSQ'?'':resuming?this.filename:args.at(-1)
    this.jobDirectory=card?.output_dir || ''
    const stored=card || approved
    this.jobRefineOutput=this.nvfp4Refining?(stored?.refine_output??'both'):null
    this.jobNvfp4Mode=profile==='NVFP4'?(stored?stored.nvfp4_mode:this.nvfp4Mode):null
    this.jobStatus='toolWorking'
    this.jobBpw=targetBpw
    this.detail=profile+(this.jobNvfp4Mode?' · '+this.jobNvfp4Mode:'')+
      (targetBpw==null?'':' · '+formatBpw(targetBpw)+' bpw')+' · '+this.sourcePath
    if(this.refining)this.detail+=' · '+ui.t((resuming?card?.protect_ara:args[2]==='--protect-ara')?'qAraOn':'qAraOff')
    if(this.jobRefineOutput)this.detail+=' · '+ui.t('qRefineFormat_'+this.jobRefineOutput)
    this.since=Date.now()
    ui.logs.add(this.detail,'STAGE')
    this.log(job,true)
    job.once('close',code=>{
      this.progress.finish(code)
      this.downloads.clear()
      if(this.exportPrompt?.disk || this.exportPrompt?.child===job)this.exportPrompt=null
      if(job.savedSeparate)separate=true
      this.job=null
      this.confirming=''
      if(approved && !separate && code===0){
        this.sourcePath=''
        this.filename=''
        if(this.fileId===approved.id)this.fileId=''
      }
      this.progressKey=this.selectionKey()
      const kept=code===3
      this.jobStatus=code===75?'qNoSpace':code===0?(separate?'qSavedSeparate':'qDone'):kept?'qKept':code===130?(job.saveDeferred?'qSaveDeferred':'qStop'):'qFailed'
      this.lowDisk=''
      if(scan && code===0 && !ui.closing){
        this.jobStatus='qMeasured'
        this.exportPrompt=scan
      }
      ui.logs.add(ui.t(this.jobStatus),code===0?'SAVE':kept || (code===130 && job.saveDeferred)?'TUI':'ERROR')
      ui.notice=ui.t(this.jobStatus)
      ui.dirty=true
    })
  }
  launchWeb(args){
    return spawn('powershell.exe',args,this.options)
  }
  web(action,trial){
    const ui=this.ui
    if(this.pending || ui.openingChat || ui.closing)return
    if(this.server.other){ui.notice=ui.t('chatOther');return}
    if(action==='open' && !trial && this.fileId && !this.file){ui.notice=ui.t('qMissing');return}
    return this.webTask=this.runWeb(action,trial)
  }
  async stopForExit(){
    // A pending start or browser launch may not have bound the port yet.
    // The launcher checks live project identity even if the last poll was stale.
    const stopping=this.pending==='stop'
    const completed=await this.webTask
    if(stopping && completed)return true
    return this.runWeb('quit')
  }
  async runWeb(action,trial){
    const ui=this.ui
    const args=['-NoProfile','-ExecutionPolicy','Bypass','-File',join(this.options.cwd,'trial-chat','start.ps1')]
    if(action==='quit')args.push('-StopServer','-OnTuiExit')
    if(action==='stop')args.push('-StopServer')
    if(action==='start')args.push('-NoBrowser')
    if(action==='open'){
      if(trial)args.push('-Trial',String(trial))
      else if(this.file?.original)args.push('-Original')
      else if(this.file)args.push('-Gguf',this.file.id)
    }
    this.pending=action
    ui.openingChat=true
    let child,code
    try {
      child=this.launchWeb(args)
      this.log(child,false)
      child.stdin.end()
      // start.ps1 checks readiness before exiting. Java can inherit the pipes
      // and delay the launcher's 'close' event until the server shuts down.
      const [exitCode]=await once(child,'exit')
      code=exitCode
    } catch(error) {
      ui.logs.add(error.message,'ERROR')
    } finally {
      // Allow the TUI to exit while still draining any last launcher messages.
      child?.stdout?.unref?.()
      child?.stderr?.unref?.()
      this.pending=''
      ui.openingChat=false
    }
    if(ui.closing || action==='quit')return code===0
    ui.notice=code!==0?ui.t('qFailed'):action==='stop'?ui.t('chatIdle'):action==='start'?ui.t('chatAlive'):
      trial?ui.t('chatOpened',trial):ui.t('webChat')+' · '+local
    ui.dirty=true
    await this.refresh()
    return code===0
  }
  input(value,key){
    const ui=this.ui
    if(this.exportPrompt?.disk)return this.diskInput(value,key)
    if(this.exportPrompt){
      const prompt=this.exportPrompt
      if(prompt.decision || prompt.ara){
        const c=value.toLowerCase()
        if(key.escape || key.ctrl && c==='c' || c==='q')this.answerExport(null)
        else if(!key.ctrl && !key.meta && (c==='y' || c==='n'))this.answerExport(c==='y')
        else if(key.return && prompt.proceed!==null)this.answerExport(prompt.proceed)
        else if(key.leftArrow || key.upArrow)prompt.proceed=true
        else if(key.rightArrow || key.downArrow)prompt.proceed=false
        else if(key.tab)prompt.proceed=!prompt.proceed
        ui.dirty=true
        return true
      }
      if(key.leftArrow || key.upArrow)prompt.proceed=true
      else if(key.rightArrow || key.downArrow)prompt.proceed=false
      else if(key.tab)prompt.proceed=!prompt.proceed
      else if(key.escape || (key.ctrl && value==='c'))this.answerExport(false)
      else if(key.return)this.answerExport(prompt.proceed)
      return true
    }
    if(this.editing){
      if(key.escape || key.ctrl && value==='c')this.editing=false
      else if(key.return && this.editing==='bpw'){
        const bpw=this.enteredBpw
        if(bpw===null){ui.notice=ui.t('qBpwInvalid');return true}
        this.editing=false
        if(this.repair)this.confirmRepair(this.repair,bpw)
        else this.quant(false,null,bpw)
      }
      else if(key.return){this.filename=this.draft.trim().replace(/\.gguf$/i,'');this.editing=false}
      else if(key.backspace)this.draft=Array.from(this.draft).slice(0,-1).join('')
      else if(key.ctrl && value==='u')this.draft=''
      else if(value && !key.ctrl && !key.meta)this.draft=Array.from(this.draft+clean(value)).slice(0,128).join('')
      return true
    }
    if(this.confirming){
      if(this.confirming==='plus'){this.plusInput(value,key);return true}
      if(this.confirming==='measure'){
        const {source,fresh}=this.measurement
        if(key.escape || key.ctrl && value==='c')this.confirming=''
        else if(key.upArrow || key.downArrow || key.leftArrow || key.rightArrow){
          this.measurement.fresh=!fresh
        }else if(key.return){
          this.confirming=''
          if(!this.source || source.folder!==this.source.folder || source.name!==this.source.name ||
             source.id!==this.source.id || source.receipt!==this.source.receipt){
            ui.notice=ui.t('qMissing')
          }else if(this.repair)this.confirmRepair(this.repair,null,fresh)
          else this.quant(true,null,null,fresh)
        }
        return true
      }
      if(this.confirming==='refine'){
        if(this.nvfp4Refining && (key.leftArrow || key.rightArrow || key.upArrow || key.downArrow)){
          const i=refineOutputs.indexOf(this.approval.refine_output)
          this.approval.refine_output=refineOutputs[next(refineOutputs,i,key.leftArrow || key.upArrow?-1:1)]
          ui.dirty=true
        }else if(key.return){this.confirming='';this.startRefine(this.approval)}
        else if(key.escape || key.ctrl && value==='c')this.confirming=''
        return true
      }
      if(this.confirming==='resume'){
        if(key.return){this.confirming='';this.resume(this.resumeChoice)}
        else if(key.escape || value.toLowerCase()==='n')this.confirming=''
        return true
      }
      if(this.confirming==='repair'){
        const action=value.toLowerCase()
        if((action==='s' || (action==='y' && !this.approval.separateOnly)) && !key.ctrl && !key.meta){
          this.confirming=''
          this.quant(false,{...this.approval,mode:action==='s'?'separate':'replace'})
        }else if(key.escape || value.toLowerCase()==='n' || key.ctrl && value==='c')this.confirming=''
        return true
      }
      if(key.return){
        if(this.confirming==='stop')this.web('stop')
        else this.job?.stdin.write('cancel\n')
        this.confirming=''
      }
      if(key.escape || key.ctrl && value==='c')this.confirming=''
      return true
    }
    if(ui.tab===4 && this.job && value.toLowerCase()==='c'){this.confirming='cancel';return true}
    if(ui.tab===5 && value.toLowerCase()==='r' && !key.ctrl && !key.meta){
      const target=this.file || this.servable.find(f=>f.id===this.server.gguf) ||
        this.servable.find(f=>!f.servingOnly && f.loops>=2)
      if(target?.loops>=2 && !target.servingOnly)this.confirmRepair(target)
      return true
    }
    const q=ui.tab===4
    const index=q?'qIndex':'webIndex'
    if(key.downArrow || key.upArrow){
      const order=q?this.quantRows:[0,1,2,3]
      this[index]=order[next(order,order.indexOf(this[index]),key.upArrow?-1:1)]
      return true
    }
    if(!key.return && !key.leftArrow && !key.rightArrow)return false
    const delta=key.leftArrow?-1:1
    const i=this[index]
    if(q){
      if(this.job || this.preparing)return true
      if(i===7 && this.checkpoint){
        if(key.return){this.resumeChoice={...this.checkpoint};this.confirming='resume'}
        else this.resumeIndex=next(this.checkpoints,this.resumeIndex,delta)
        return true
      }
      if(i===this.nvfp4Row && this.choosingNvfp4){
        this.nvfp4Mode=nvfp4Modes[next(nvfp4Modes,nvfp4Modes.indexOf(this.nvfp4Mode),delta)]
        this.detail=this.jobStatus=''
        return true
      }
      if(i===this.qualityRow){
        const dual=this.hasNvfp4Quality
        const modes=dual?['fast',...Object.keys(refineSteps)]:Object.keys(qualitySuffix)
        if(this.profile?.rco || dual){
          const previous=this.sourcePath
          const parent=this.repair?.source
          this.selectedQuality=modes[next(modes,modes.indexOf(this.quality),delta)]
          if(this.refining){
            const files=dual?this.refinable.filter(isNvfp4Parent):this.refinable
            const f=files.find(f=>f.folder===previous) ||
              files.find(f=>f.profile===this.format && f.source===previous) ||
              files.find(f=>f.profile===this.format) || files[0]
            this.sourcePath=f?.folder || ''
            if(f)this.format=f.profile
            else ui.notice=this.refineMissing
            if(isNvfp4Parent(f))this.nvfp4Mode=f.nvfp4_mode
            this.filename=''
          }else if(dual){
            this.sourcePath=parent || ''
            this.filename=''
            this.sync()
          }else if(!this.source)this.sync()
          this.detail=this.jobStatus=''
        }
        return true
      }
      if(i===0){
        // Dual exports are valid only as refinement parents. Browsing past one
        // must return to the regular input list without a separate mode change.
        const choices=this.sourcePicker
        if(!choices.length)return true
        const choice=choices[next(choices,choices.indexOf(this.source),delta)]
        if(isNvfp4Parent(choice)){
          if(!this.refining)this.selectedQuality='refine'
          this.format=choice.profile
          this.nvfp4Mode=choice.nvfp4_mode
        }else if(this.nvfp4Refining){
          this.selectedQuality='fast'
        }
        this.sourcePath=choice.folder
        this.sync()
        if(this.repair)this.format=this.repair.profile
        this.filename=''
        this.detail=this.jobStatus=''
      }
      if(i===1 && !this.repair && !this.refining && this.formats.length){
        this.format=this.formats[next(this.formats,this.formats.indexOf(this.profile),delta)].profile
        this.detail=this.jobStatus=''
      }
      if(i===2 && key.return){
        this.draft=this.choosingNvfp4?nvfp4BaseName(this.name):baseName(this.outputName())
        this.editing=true
      }
      if(i===5 && key.return){
        if(!this.source || !this.profile){ui.notice=ui.t('qMissing');return true}
        if(!this.profile.bpwRange){ui.notice=ui.t('qBpwFixed');return true}
        this.draft=''
        this.editing='bpw'
      }
      if(i===3 && key.return){
        if(!this.source || !this.profile){ui.notice=ui.t('qMissing');return true}
        this.measurement={source:{...this.source},fresh:false}
        this.confirming='measure'
      }
      if(i===4 && key.return){
        if(this.refining && !this.repair){ui.notice=this.refineMissing;return true}
        if(this.repair)this.confirmRepair(this.repair)
        else this.quant(false)
      }
    }else{
      if(i===0){
        const ids=['',...(this.original?['original']:[]),...this.servable.map(x=>x.id)]
        this.fileId=ids[next(ids,ids.indexOf(this.fileId),delta)]
      }else if(key.return && !this.pending){
        if(i===1)this.web('start')
        if(i===2)this.web('open')
        if(i===3 && this.server.online)this.confirming='stop'
      }
    }
    return true
  }
}
