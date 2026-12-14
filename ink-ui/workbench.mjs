// SPDX-License-Identifier: AGPL-3.0-or-later
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {join} from 'node:path'
import {createInterface} from 'node:readline'
import {clean} from './logs.mjs'

const next=(items,index,delta)=>items.length ? (index+delta+items.length)%items.length : 0
const local='http://127.0.0.1:18761'

export class Workbench {
  constructor(ui,python,options) {
    this.ui=ui
    this.python=python
    this.options=options
  }
  qIndex=0
  selectedQuality='fast'
  get quality(){return this.profile?.rco?this.selectedQuality:'fast'}
  get qualityRow(){return 5}
  resumeIndex=0
  get checkpoints(){return this.ui.stats.quantResume || []}
  get checkpoint(){return this.checkpoints[this.resumeIndex] || this.checkpoints[0]}
  get quantRows(){
    const rows=[0,1,2,3,4]
    if(this.profile?.rco)rows.splice(2,0,this.qualityRow)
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
  job=null
  jobStatus=''
  detail=''
  get sources(){return [...(this.ui.stats.sources || []),...this.files.filter(f=>f.folder)]}
  get formats(){return this.ui.stats.formats || []}
  get files(){return this.ui.stats.ggufs || []}
  get source(){return this.sources.find(s=>s.folder===this.sourcePath)}
  get profile(){return this.formats.find(s=>s.profile===this.format)}
  get file(){return this.files.find(s=>s.id===this.fileId)}
  get repair(){return this.source?.id ? this.source : null}
  get name(){
    return this.filename || (this.repair ?
      this.repair.name.slice(0,110)+'-R'+this.repair.id.slice(0,8) : this.source?.name || '')
  }
  get blocked(){return this.job || this.ui.worker || this.ui.observer || this.server.busy || this.server.loaded}
  sync(){
    if (!this.sourcePath && this.sources.length) this.sourcePath=this.sources[0].folder
  }
  start(){
    this.refresh()
    this.timer=setInterval(()=>this.refresh(),3000)
  }
  close(){
    clearInterval(this.timer)
    this.job?.stdin.end('cancel\n')
  }
  async refresh(){
    if (this.checking) return
    this.checking=true
    try {
      const response=await fetch(local+'/api/health',{signal:AbortSignal.timeout(1500),redirect:'error'})
      let health={}
      if(response.ok)health=await response.json()
      this.server={...health,online:true,legacy:!health.project,
        other:health.app!=='heretic-trial-chat' || !!(health.project && health.project!==this.ui.stats.project)}
    } catch { this.server={} }
    finally{this.checking=false; if(this.ui.tab>=4)this.ui.dirty=true}
  }
  log(child,quant){
    for(const stream of [child.stdout,child.stderr]){
      const events=createInterface({input:stream,crlfDelay:Infinity})
      events.on('line',line=>{
        const text=clean(line)
        if(!text)return
        if(quant && stream===child.stdout)this.detail=text
        this.ui.logs.add(text,/ERROR|Exception|Error:|Traceback/.test(text)?'ERROR':'TUI')
        this.ui.dirty=true
      })
    }
    child.stdin.on('error',()=>{})
    if(quant)child.once('error',error=>this.ui.logs.add(error.message,'ERROR'))
  }
  confirmRepair(file,fresh=false){
    if(this.job || this.preparing || !file?.receipt)return
    if(this.sourcePath!==file.folder)this.filename=''
    this.sourcePath=file.folder
    this.format=file.profile
    this.ui.setTab(4)
    this.qIndex=4
    this.approval={...file,fresh,quality:this.quality,output:this.name}
    this.confirming='repair'
  }
  launchQuant(args){
    return spawn(this.python,['-u','-m','heretic.quantization',...args],this.options)
  }
  async quant(measure,approved=null,fresh=approved?.fresh ?? false){
    if(this.preparing || this.job)return
    const source=this.source
    this.preparing=true
    await this.refresh()
    this.preparing=false
    const ui=this.ui
    if(ui.closing)return
    if(this.blocked){ui.notice=ui.t('qBusy');ui.dirty=true;return}
    if(!this.source || !this.profile || this.repair && !approved ||
        fresh && (source?.folder!==this.source.folder || source.name!==this.source.name) ||
        approved && (approved.id!==this.repair?.id || approved.receipt!==this.repair?.receipt ||
          approved.quality!==this.quality || approved.output!==this.name || approved.profile!==this.format)){
      ui.notice=ui.t('qMissing');ui.dirty=true;return
    }
    const profile=measure?'GSQ':this.profile.profile
    const args=approved?['--replace-approved',approved.id,approved.receipt,approved.output]:
      [this.source.folder,profile,this.name]
    if(fresh)args.unshift('--fresh-measurements')
    if(!measure && this.quality!=='fast')args.unshift('--quality',this.quality)
    return this.runQuant(args,profile,approved)
  }
  async resume(saved){
    if(!saved || this.job || this.preparing)return
    this.preparing=true
    await this.refresh()
    this.preparing=false
    if(this.ui.closing || this.blocked || !this.checkpoints.some(c=>c.id===saved.id && c.replace===saved.replace)){
      this.ui.notice=this.ui.t('qBusy');this.ui.dirty=true;return
    }
    this.selectedQuality='high'
    this.format=saved.profile
    this.sourcePath=saved.source
    this.filename=saved.name
    this.qIndex=4
    this.runQuant([saved.replace?'--resume-replace':'--resume',saved.id],saved.profile,
      saved.replace?saved:null)
  }
  runQuant(args,profile,approved){
    const ui=this.ui
    const job=this.job=this.launchQuant(args)
    this.jobStatus='toolWorking'
    this.detail=profile+' · '+this.sourcePath
    this.since=Date.now()
    ui.logs.add(this.detail,'STAGE')
    this.log(job,true)
    job.once('close',code=>{
      this.job=null
      this.confirming=''
      if(approved && code===0){
        this.sourcePath=''
        this.filename=''
        if(this.fileId===approved.id)this.fileId=''
      }
      const kept=approved && code===3
      this.jobStatus=code===0?'qDone':kept?'qKept':code===130?'qStop':'qFailed'
      ui.logs.add(ui.t(this.jobStatus),code===0?'SAVE':kept?'TUI':'ERROR')
      ui.notice=ui.t(this.jobStatus)
      ui.dirty=true
    })
  }
  launchWeb(args){
    return spawn('powershell.exe',args,this.options)
  }
  async web(action,trial){
    const ui=this.ui
    if(this.pending || ui.openingChat)return
    if(this.server.other){ui.notice=ui.t('chatOther');return}
    if(action==='open' && !trial && this.fileId && !this.file){ui.notice=ui.t('qMissing');return}
    const args=['-NoProfile','-ExecutionPolicy','Bypass','-File',join(this.options.cwd,'trial-chat','start.ps1')]
    if(action==='stop')args.push('-StopServer')
    if(action==='start')args.push('-NoBrowser')
    if(action==='open'){
      if(trial)args.push('-Trial',String(trial))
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
    ui.notice=code!==0?ui.t('qFailed'):action==='stop'?ui.t('chatIdle'):action==='start'?ui.t('chatAlive'):
      trial?ui.t('chatOpened',trial):ui.t('webChat')+' · '+local
    ui.dirty=true
    await this.refresh()
  }
  input(value,key){
    const ui=this.ui
    if(this.editing){
      if(key.escape || key.ctrl && value==='c')this.editing=false
      else if(key.return){this.filename=this.draft.trim();this.editing=false}
      else if(key.backspace)this.draft=Array.from(this.draft).slice(0,-1).join('')
      else if(key.ctrl && value==='u')this.draft=''
      else if(value && !key.ctrl && !key.meta)this.draft=Array.from(this.draft+clean(value)).slice(0,128).join('')
      return true
    }
    if(this.confirming){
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
          }else if(this.repair)this.confirmRepair(this.repair,fresh)
          else this.quant(true,null,fresh)
        }
        return true
      }
      if(this.confirming==='resume'){
        if(key.return){this.confirming='';this.resume(this.resumeChoice)}
        else if(key.escape || value.toLowerCase()==='n')this.confirming=''
        return true
      }
      if(this.confirming==='repair'){
        if(value.toLowerCase()==='y' && !key.ctrl && !key.meta){
          this.confirming=''
          this.quant(false,this.approval)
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
      const target=this.file || this.files.find(f=>f.id===this.server.gguf) ||
        this.files.find(f=>f.loops>=2)
      if(target?.loops>=2)this.confirmRepair(target)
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
      if(i===this.qualityRow){
        const modes=['fast','balanced','high']
        if(this.profile?.rco)this.selectedQuality=modes[next(modes,modes.indexOf(this.quality),delta)]
        return true
      }
      if(i===0 && this.sources.length){
        this.sourcePath=this.sources[next(this.sources,this.sources.indexOf(this.source),delta)].folder
        if(this.repair)this.format=this.repair.profile
        this.filename=''
        this.detail=this.jobStatus=''
      }
      if(i===1 && !this.repair && this.formats.length){
        this.format=this.formats[next(this.formats,this.formats.indexOf(this.profile),delta)].profile
        this.detail=this.jobStatus=''
      }
      if(i===2 && key.return){this.draft=this.name;this.editing=true}
      if(i===3 && key.return){
        if(!this.source || !this.profile){ui.notice=ui.t('qMissing');return true}
        this.measurement={source:{...this.source},fresh:false}
        this.confirming='measure'
      }
      if(i===4 && key.return){
        if(this.repair)this.confirmRepair(this.repair)
        else this.quant(false)
      }
    }else{
      if(i===0){
        const ids=['',...this.files.map(x=>x.id)]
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
