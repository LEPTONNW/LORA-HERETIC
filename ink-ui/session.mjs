// SPDX-License-Identifier: AGPL-3.0-or-later
import {Workbench} from './workbench.mjs'
import {ANALYSIS,tabs,adjacent} from './tabs.mjs'
import {Residuals} from './residuals.mjs'
import {CustomPrompts} from './custom-prompts.mjs'
import {Telemetry} from './telemetry.mjs'
import {spawn} from 'node:child_process'
import {readdirSync, statSync} from 'node:fs'
import {homedir} from 'node:os'
import {dirname, join, sep} from 'node:path'
import {createInterface} from 'node:readline'
import {fileURLToPath} from 'node:url'
import {clock, clean, Logs} from './logs.mjs'
import {languages, promptText, readLanguage, saveLanguage, translator} from './i18n.mjs'

const root = dirname(dirname(fileURLToPath(import.meta.url)))
const python = join(root,'.venv','Scripts','python.exe')
const childOptions = {cwd:root, windowsHide:true, env:{
  ...process.env, NO_COLOR:'1', COLUMNS:'160', PYTHONUTF8:'1', PYTHONIOENCODING:'utf-8',
  PYTHONPATH:join(root,'src'), HF_HOME:join(root,'cache'),
  HERETIC_CONFIG_FILE:join(root,'config.layerwise.toml'), HERETIC_DEVICE_MAP:'layer-stream'
}}
delete childOptions.env.FORCE_COLOR

function lines(stream, callback, invalid) {
  createInterface({input:stream, crlfDelay:Infinity}).on('line', line => {
    let msg
    try { msg = JSON.parse(line) } catch { invalid(line); return }
    if (msg && typeof msg === 'object') callback(msg)
    else invalid(line)
  })
}
function expand(path) { return path.trim().replace(/^"|"$/g,'').replace(/^~(?=[\\/]|$)/,homedir()) }

export class Session {
  residuals = new Residuals(this,python,childOptions)
  telemetry = new Telemetry()
  tools = new Workbench(this,python,childOptions)
  bank = new CustomPrompts(this,python,childOptions)
  language = readLanguage()
  t = translator(this.language)
  languageIndex = languages.indexOf(this.language)
  stats = {}
  study = {scores:[], details:{}}
  worker = null
  monitor = null
  question = null
  auto = ''
  tab = 0
  index = 0
  historyIndex = null
  historyStart = null
  trialSave = null
  auditRole = ''
  openingChat = false
  eligible = false
  checked = new Set()
  phase = ''
  speed = ''
  startTime = 0
  ready = false
  issue = ''
  notice = ''
  safe = null
  text = ''
  cursor = 0
  closing = false
  stopping = false
  page = 8
  logs = new Logs(name => {this.phase = name; this.speed = ''}, () => this.t,
    tag => this.telemetry.pulse(tag==='ERROR'||tag==='WARN'?'alert':tag==='SAVE'?'save':'log'))
  dirty = true
  get observer() { return !this.worker && !!this.stats.busy }
  get home() { return !this.worker && !this.observer && this.ready }
  get editing() { return ['password','text','path'].includes(this.question?.kind) }
  get options() {
    const t = this.t
    if (this.stopping) return [t('keepRunning'),t('stop')]
    if (this.home) return [t('resume'),t('start'),t('exit')]
    if (this.question?.kind === 'confirm') return [t('keep'),t('reset')]
    return this.question?.labels.map(label=>promptText(label,t,this.language)) ?? []
  }
  get menuTitle() {
    if (this.stopping) return this.t('stopPrompt')
    if (this.question?.kind === 'confirm') return this.t('resetPrompt')
    return promptText(this.question?.message || '',this.t,this.language)
  }
  setTab(tab) {
    if(this.tab===6 && this.bank.locked)return
    this.tools.confirming=''
    this.tools.editing=false
    this.tab=tab
    if(tab===4||tab===5)this.tools.refresh()
    if(tab===6)void this.bank.refresh()
    if (tab===3) this.languageIndex=languages.indexOf(this.language)
  }
  get historyRows() {
    const {scores,kl_limit,references}=this.study
    if(this.eligible)return scores.filter(row=>row[2]<=(kl_limit ?? 0.1))
    if(!references?.length)return scores
    return scores.concat(references.map(ref=>[ref.trial,null,null,ref]))
  }
  get historyReference() {
    const list=this.historyRows
    return list[this.historyWindow(list.length).focus]?.[3]
  }
  auditOptions(id) {
    const trials=this.study.audits?.[id] ?? {}
    const baseline=this.study.baseline_audit
    const sources=[trials.trial, trials.review, trials.merged, trials.saved].filter(x=>x?.groups)
    if (!sources.length && (id || !baseline?.groups)) sources.push({role:'missing'})
    if (baseline?.groups) sources.push(baseline)
    return sources
  }
  historyWindow(length) {
    const focus=Math.min(this.historyIndex ?? length-1,length-1)
    const lastStart=Math.max(0,length-this.page)
    const wanted=this.historyStart ?? focus-Math.floor(this.page/2)
    const start=Math.max(0,focus-this.page+1,Math.min(wanted,focus,lastStart))
    return {focus,start,lastStart}
  }
  scrollHistory(delta) {
    if (this.trialSave) return
    const length=this.historyRows.length
    if (!length) return
    this.notice=''
    const {focus,start,lastStart}=this.historyWindow(length)
    // Shift the viewport immediately, including when focus is on the last row.
    const next=Math.max(0,Math.min(length-1,focus+delta))
    this.historyIndex=next===length-1 ? null : next
    this.historyStart=this.historyIndex===null ? null : Math.max(0,Math.min(lastStart,start+delta))
  }
  openTrialSave() {
    if (this.stats.missingModel) {this.notice=this.t('missingModel');return}
    const list=this.historyRows
    const {focus}=this.historyWindow(list.length)
    const row=list[focus]
    if(!row){this.notice=this.t('noResults');return}
    const reference=row[3]
    if(reference && !reference.exportHash){
      this.trialSave={state:'reference',reference:row[3]}
      return
    }
    if(this.tools.job || this.tools.preparing || this.residuals.proc){this.notice=this.t('qBusy');return}
    const {run_id:run,layer_model:signature,precision}=this.study
    if(this.issue || !signature || !precision){this.notice=this.t('checkpointError');return}
    // Freeze the displayed Trial, including when the history was following the newest row.
    this.historyIndex=focus
    let bytes=0
    try {
      const folder=join(root,'models')
      for(const name of readdirSync(folder)){
        if(/^model(?:-.*)?\.safetensors$/i.test(name))bytes+=statSync(join(folder,name)).size
      }
    } catch {bytes=0}
    this.trialSave={trial:row[0],run:run||'',signature,precision,label:this.stats.modelLabel,
      bytes,reference,merged:!!reference && !reference.localARA,state:'select'}
  }
  trialSaveInput(c,key) {
    const p=this.trialSave
    if(p.state==='saving')return
    if(key.escape || c==='q' || (key.ctrl && c==='c') || (p.state!=='select' && key.return)){
      this.trialSave=null
      return
    }
    if(p.state!=='select')return
    if((!p.reference || p.reference.localARA) && (key.upArrow || key.downArrow || key.leftArrow || key.rightArrow || key.tab))p.merged=!p.merged
    if(!key.return)return
    const s=this.study
    const scored=s.scores.some(([id])=>id===p.trial)
    const available=p.reference
      ? !scored && s.references?.some(r=>r.trial===p.trial && r.exportHash===p.reference.exportHash)
      : scored
    if(this.issue || (s.run_id||'')!==p.run || s.layer_model!==p.signature ||
       s.precision!==p.precision || !available){
      this.trialSave=null
      this.notice=this.t('qSelectionChanged')
      return
    }
    if(p.reference?.localARA && (this.worker || this.observer || this.tools.job || this.tools.preparing)){
      p.state='error';p.error=this.t('qBusy');return
    }
    this.startTrialSave(p)
  }
  startTrialSave(p,launch=spawn) {
    p.state='saving'
    p.phase='check'
    const kind=p.merged?'merged':'adapter'
    const referenceArgs=p.reference?['--reference-sha256',p.reference.exportHash]:[]
    const proc=launch(python,['-u','-m','heretic.history_export','--trial',String(p.trial),
      '--run',p.run,'--signature',p.signature,'--precision',p.precision,'--kind',kind,...referenceArgs],
      {...childOptions,env:{...childOptions.env,HF_HUB_OFFLINE:'1',...(p.reference?.localARA?{}:{CUDA_VISIBLE_DEVICES:'-1'})}})
    proc.stdin.end()
    this.logs.add('Trial #'+p.trial+' · '+this.t(p.merged?'trialMerged':'trialAdapter')+' → output','SAVE')
    lines(proc.stdout,msg=>{
      if(msg.event==='done')p.folder=msg.folder
      else if(msg.event==='error')p.error=clean(msg.message)
      else if(['check','download','calibrate','bank','base','adapter','weights','verify','pair'].includes(msg.event)){
        p.phase=msg.event
        p.percent=msg.percent
      }
      this.dirty=true
    },line=>{if(line)this.logs.add(clean(line),'SAVE')})
    createInterface({input:proc.stderr,crlfDelay:Infinity}).on('line',line=>{
      if(line){p.lastLine=clean(line);this.logs.add(p.lastLine,'WARN')}
    })
    proc.once('error',error=>{p.error=error.message})
    proc.once('close',code=>{
      if(code===0 && p.folder){
        p.state='done'
        this.logs.add(join(root,'output',p.folder),'SAVE')
      }else{
        p.state='error'
        p.error=p.error||p.lastLine||this.t('exitCode',code)
        this.logs.add(p.error,'ERROR')
      }
      this.dirty=true
    })
  }
  openTrialChat() {
    if (this.stats.missingModel) {this.notice=this.t('missingModel');return}
    if (this.openingChat) return
    const list=this.historyRows
    const row=list[this.historyWindow(list.length).focus]
    if (!row) {this.notice=this.t('noResults');return}
    if (row[3]) {this.notice=this.t(row[3].exportHash?'trialRefExport':'trialReferenceOnly');return}
    if (!this.study.staged) {this.notice=this.t('chatFormat');return}
    this.notice=this.t('chatOpening',row[0])
    this.tools.web('open',row[0])
  }
  applyLanguage() {
    this.language=languages[this.languageIndex]
    this.t=translator(this.language)
    try {
      saveLanguage(this.language)
      this.notice=this.t('languageSaved')
    } catch {
      this.notice=this.t('languageFailed')
    }
  }
  start(flag) {
    this.tools.start()
    const monitor = this.monitor = spawn(python,['-u','-m','heretic.ink_status'],childOptions)
    monitor.stdin.end()
    monitor.stderr.setEncoding('utf8').on('data', data => this.logs.feed(data))
    lines(monitor.stdout, msg => {
      if (msg.telemetry) {this.telemetry.sample(msg.telemetry);return}
      const first = !this.ready
      this.accept(msg)
      if (this.closing || !first || !this.home || this.issue) return
      if (flag === '--resume' && this.study.precision) this.launch(true)
      if (flag === '--start-nvfp4' && (!this.study.precision || msg.legacy)) {
        this.auto = 'NVFP4'
        this.launch(false)
      }
    }, line => this.logs.add(line,'WARN'))
    monitor.once('error', e => this.logs.add(e.message,'ERROR'))
    monitor.once('close', () => {
      if (this.closing) return
      this.issue = 'monitorError'
      this.logs.add(t=>t('monitorError'),'ERROR')
      this.dirty = true
    })
  }
  accept(msg) {
    const {study, ...stats} = msg
    this.telemetry.sample(stats)
    const before = this.observer
    if (this.stats.missingModel && !stats.missingModel && this.notice===this.t('missingModel')) this.notice=''
    this.stats = stats
    this.tools.sync()
    if (this.issue !== 'checkpointError' && msg.problem) this.logs.add(msg.problem,'WARN')
    this.issue = msg.problem ? 'checkpointError' : ''
    if (study) {
      const prev = this.study
      this.study = study
      const changed = prev.run_id !== study.run_id
      if (changed) {this.historyIndex = this.historyStart = null; this.eligible = false; this.auditRole=''}
      const last=study.last_review
      if (last?.file && prev.last_review?.file!==last.file) {
        const i=study.scores.findIndex(([id])=>id===last.trial)
        if(i>=0) {
          this.eligible=false
          this.historyIndex=i
          this.historyStart=null
          this.auditRole=last.role
          this.logs.add(t=>t('reviewReady',last.trial)+'  '+last.file,'SAVE')
        }
      }
      const from = changed ? 0 : prev.scores.length
      if (changed) this.logs.highlights.length = 0
      let best = null, stage = 0
      for (const [i,[id,count,kl]] of study.scores.entries()) {
        const d=study.details[id]
        const stamp=d?.end ? clock(new Date(d.end*1000)) : '—'
        if (d?.stage && d.stage!==stage) {
          stage=d.stage
          if (i>=from) this.logs.add(t=>t('stageStart',d.stage)+'   ·   '+t('stage'+d.stage), 'STAGE',
            clock(new Date((d.end-d.seconds)*1000)))
        }
        if (i>=from && !this.worker) {
          const groups=d?.refusals
          const mark=groups?.estimated?'≈':''
          this.logs.add(t=>'#'+id+'  '+t('histTotal')+' '+count+'  KL '+kl.toFixed(6)
            +(groups?'  '+t('histHarm')+' '+mark+groups.harmful+'/100  '
              +(groups.custom_total?t('histCustom')+' '+groups.custom+'/'+groups.custom_total+'  ':'')
              +t('histSafe')+' '+mark+groups.xstest+'/214':''),'TRIAL',stamp)
        }
        const n=Number.parseInt(count,10)
        if (kl<=study.kl_limit && (!best || n<best.n || (n===best.n && kl<best.kl))) {
          if (i>=from) {
            const delta=best ? best.n-n : 0
            const key=best?'updatedBest':'newBest'
            this.logs.add(t=>t(key)+'   #'+id+'   '+t('count')+' '+count+'   KL '+kl.toFixed(6)
              +(delta>0?'   ·   '+t('fewer',delta):''),'BEST',stamp)
          }
          best={n,kl}
        }
      }
      if (study.finished && !prev.finished) this.logs.add(t=>t('selectResult'),'STAGE')
    }
    if (!this.ready || before !== this.observer) {
      this.index = this.study.precision ? 0 : 1
      if (this.observer) this.logs.add(t=>t('watching'),'TUI')
    }
    this.ready = true
    this.dirty = true
  }
  launch(resume) {
    if(this.residuals.proc){this.notice=this.t('qBusy');return}
    if (this.tools.job || this.tools.preparing){this.notice=this.t('qBusy');return}
    if (!this.home || this.issue) return
    if (this.stats.missingModel) {this.auto='';this.notice=this.t('missingModel');return}
    if (resume && !this.study.precision) { this.notice = this.t('noResume'); return }
    this.tools.lowDisk=''
    const s = this.stats
    const p = this.worker = spawn(python, [
      '-u','-c','from heretic.tui_bridge import worker; raise SystemExit(worker())',
      '--model',s.model,'--study-checkpoint-dir',resume ? s.journal : s.fresh,
      '--checkpoint-action',resume ? 'continue' : 'restart',
    ],childOptions)
    this.safe = null
    this.phase = t=>t('starting')
    this.speed = ''
    this.startTime = Date.now()
    this.logs.browser.anchor = null
    this.logs.add(t=>t(resume?'restoring':'newSearch'),'TUI')
    this.index = 0
    p.stderr.setEncoding('utf8').on('data', data => {this.logs.feed(data); this.dirty = true})
    p.stdin.on('error', e => this.logs.add(e.message,'ERROR'))
    lines(p.stdout, msg => this.event(msg), line => this.logs.add(line))
    p.once('error', e => this.logs.add(e.message,'ERROR'))
    p.once('close', code => {
      this.logs.feed('',true)
      this.logs.add(t=>t('exitCode',code),code === 0 ? 'TUI' : 'ERROR')
      this.worker = null
      this.auto = ''
      this.stopping = false
      this.safe = null
      this.phase = this.speed = ''
      this.clearPrompt()
      if(this.tools.exportPrompt?.disk)this.tools.exportPrompt=null
      this.tools.lowDisk=''
      this.notice = code === 75 ? this.t('qNoSpace') : code === 0 ? this.t('ended') : this.t('exitCode',code)+'   '+this.t('seeLogs')
      this.dirty = true
    })
  }
  event(msg) {
    this.dirty = true
    if (msg.event==='generation' || msg.event==='phase') this.telemetry.pulse('progress')
    if(msg.event==='disk_low')this.tools.diskStop(msg.drive)
    if(msg.event==='disk_path')this.tools.diskPath(msg,checkpoint=>this.send({checkpoint}))
    if (msg.event === 'phase') {this.phase = msg.text; this.speed = ''}
    if (msg.event === 'safe') this.safe = [msg.gpu,msg.ram]
    if (msg.event === 'generation') {
      const name = msg.total>=314 && msg.total<=414?'eval':msg.total===200?'prefix':'generate'
      this.phase = t=>t(name)+'   '+t('prompts',msg.done+' / '+msg.total)+'   × '+msg.slots
      this.speed = Number(msg.rate).toFixed(1)+' tok/s'
    }
    if (msg.event !== 'ask') return
    const auto = this.auto
    this.auto = ''
    if (auto && msg.kind === 'select' && msg.message.startsWith('새 탐색의 거부율')) {
      const index = msg.labels.findIndex(s => s.trim().split(/\s+/)[0] === auto)
      if (index >= 0) {this.send({answer:index}); return}
    }
    this.clearPrompt()
    this.stopping = false
    this.question = {...msg, message:clean(msg.message), labels:msg.labels.map(clean)}
    this.index = msg.kind === 'confirm' ? 0 : msg.index
    if (this.tab!==3 && !(this.tab===6 && this.bank.locked)) this.tab = 0
    if (this.editing) {
      this.text = String(msg.initial ?? '')
      this.cursor = Array.from(this.text).length
    }
  }
  clearPrompt() {
    this.question = null
    this.index = this.cursor = 0
    this.text = ''
    this.matches = null
    this.checked.clear()
  }
  send(data) {
    if (this.worker?.stdin.writable) this.worker.stdin.write(JSON.stringify(data)+'\n')
  }
  choose(exit) {
    if (this.stopping) {
      if (this.index === 1) {
        this.send({interrupt:true})
        this.phase = t=>t('stopping')
        this.logs.add(t=>t('stopMessage'),'WARN')
      }
      this.index = 0
      this.stopping = false
      return
    }
    if (this.home) {
      if (this.index === 2 && this.tools.job){this.setTab(4);this.tools.confirming='cancel';return}
      if (this.index === 2) return exit()
      this.launch(this.index === 0)
      return
    }
    if (!this.question) return
    const {kind} = this.question
    let answer = this.text
    if (kind === 'select') answer = this.index
    if (kind === 'checkbox') answer = [...this.checked].sort((a,b)=>a-b)
    if (kind === 'confirm') answer = this.index === 1
    if (kind === 'path') answer = expand(this.text)
    if (kind === 'select') {
      const label=this.question.labels[this.index]
      this.logs.add(t=>promptText(label,t,this.language),'TUI')
    }
    if (kind === 'confirm') this.logs.add(t=>t(answer?'reset':'keep'),'TUI')
    this.send({answer})
    this.clearPrompt()
  }
  completePath(back) {
    if (!this.matches) {
      const path = expand(this.text).replaceAll('/','\\')
      const n = path.lastIndexOf('\\')+1
      const prefix = path.slice(0,n)
      const start = path.slice(n).toLowerCase()
      try {
        this.matches = readdirSync(prefix || root,{withFileTypes:true})
          .filter(d=>d.isDirectory() && d.name.toLowerCase().startsWith(start))
          .map(d=>prefix+d.name+sep)
        this.match = -1
      } catch {this.notice = this.t('badFolder'); return}
    }
    if (!this.matches.length) {this.notice = this.t('noFolder'); return}
    this.match = (this.match + (back?-1:1)+this.matches.length)%this.matches.length
    this.text = this.matches[this.match]
    this.cursor = Array.from(this.text).length
  }
  edit(input, key) {
    if (key.tab && this.question.kind === 'path') { this.completePath(key.shift); return }
    this.matches = null
    const chars = Array.from(this.text)
    if (key.leftArrow) this.cursor = Math.max(0,this.cursor-1)
    else if (key.rightArrow) this.cursor = Math.min(chars.length,this.cursor+1)
    else if (key.home) this.cursor = 0
    else if (key.end) this.cursor = chars.length
    else if (key.backspace && this.cursor) chars.splice(--this.cursor,1)
    else if (key.delete) chars.splice(this.cursor,1)
    else if (input && !key.ctrl && !key.meta) {
      const data = Array.from(clean(input.replace(/\r?\n/g,' ')))
      chars.splice(this.cursor,0,...data)
      this.cursor += data.length
    }
    this.text = chars.join('')
  }
  async quit(exit) {
    if (this.closing) return
    this.closing=true
    this.dirty=true
    this.notice=this.t('quitStopping')
    try {
      if (await this.tools.stopForExit()) {
        exit()
        return
      }
    } catch (error) {
      this.logs.add(error.message,'ERROR')
    }
    this.closing=false
    this.notice=this.t('quitFailed')
    this.logs.add(this.notice,'ERROR')
    this.dirty=true
  }
  input(value,key,exit) {
    if (this.closing) return
    this.dirty = true
    this.notice = ''
    if(this.tab===6 && this.bank.locked){this.bank.input(value,key);return}
    const c = value.toLowerCase()
    const interrupt = key.ctrl && c === 'c'
    if (this.trialSave && !this.tools.exportPrompt) {this.trialSaveInput(c,key);return}
    if ((this.tools.exportPrompt || this.tab===4 || this.tab===5) && this.tools.input(value,key))return
    if(this.tab===6 && this.bank.input(value,key))return
    if (this.tools.job && (interrupt || (!this.tab && (key.escape || c==='q')))){
      this.setTab(4); this.tools.confirming='cancel';return
    }
    if (key.escape || interrupt) {
      if (this.tab && !interrupt) this.tab = 0
      else if (this.stopping) {this.stopping=false; this.index=0}
      else if (this.question) {this.send({answer:null}); this.clearPrompt()}
      else if (!this.worker) exit()
      else if (interrupt) {this.stopping=true; this.tab=0; this.index=0}
      return
    }
    if (!this.stopping && key.ctrl && c==='s') {this.setTab(this.tab===3?0:3);return}
    if (key.return && this.tab === 0) {this.choose(exit); return}
    if (!this.stopping && (key.expandLog || (key.ctrl && c==='l'))) {
      this.tab=this.tab===2 ? 0:2
      return
    }
    if (!this.stopping && key.filterLog) {this.tab=2; this.logs.browser.cycle(); return}
    if (this.editing && !this.tab) {this.edit(value,key); return}
    if (this.tools.job && c==='q') {this.setTab(4);this.tools.confirming='cancel';return}
    if (!this.worker && c === 'q') return this.quit(exit)
    if (this.stopping && !key.leftArrow && !key.rightArrow && !key.upArrow && !key.downArrow) return
    if (key.tab) {this.setTab(adjacent(this.tab,key.shift)); return}
    if (/^[0-7]$/.test(c)) {this.setTab(tabs[Number(c)]);return}
    if (c==='f') {this.tab=2; this.logs.browser.cycle(); return}
    if (c==='l') {this.tab=this.tab===2 ? 0:2; return}
    const dir = key.upArrow || key.leftArrow ? -1 : key.downArrow || key.rightArrow ? 1 : 0
    const scroll = key.pageUp ? -1 : key.pageDown ? 1 : 0
    if(this.tab===ANALYSIS){this.residuals.input(c,key);return}
    if (this.tab>=4)return
    if (this.tab===3) {
      if (dir) this.languageIndex=(this.languageIndex+dir+languages.length)%languages.length
      else if (key.home) this.languageIndex=0
      else if (key.end) this.languageIndex=languages.length-1
      else if (key.return) this.applyLanguage()
      return
    }
    if (this.tab === 1) {
      if (key.return) {this.openTrialSave();return}
      if (c==='w') {this.openTrialChat();return}
      if (c==='d') {
        if(this.historyReference){this.notice=this.t('trialReference');return}
        const {focus}=this.historyWindow(this.historyRows.length)
        const id=this.historyRows[focus]?.[0]
        const options=this.auditOptions(id)
        const index=Math.max(0,options.findIndex(r=>r.role===this.auditRole))
        this.auditRole=options.length ? options[(index+1)%options.length].role : ''
        return
      }
      if (c==='k') {this.eligible=!this.eligible;this.historyIndex=this.historyStart=null;return}
      const list = this.historyRows
      const last = list.length-1
      if (c==='b') {
        const i=list.findIndex(row=>row[0]===this.study.preferred)
        if (i>=0) {this.historyIndex=i; this.historyStart=null}
        else this.notice=this.t('none')
        return
      }
      if (!key.home && !key.end && !scroll && !dir) return
      const pos = key.home ? 0 : key.end ? last : (this.historyIndex ?? last) + dir + scroll*this.page
      this.historyIndex = pos >= last ? null : Math.max(0,pos)
      if (key.home || this.historyIndex===null) this.historyStart=null
      else if (this.historyStart!==null) this.historyStart=this.historyWindow(list.length).start
    } else if (this.tab===2 || scroll || key.home || key.end || !this.options.length) {
      if (scroll || dir || key.home || key.end) {
        this.tab=2
        const log=this.logs.browser
        log.scroll(key.home ? -Infinity : key.end ? Infinity : dir+scroll*log.page)
      }
    } else if (value === ' ' && this.question?.kind === 'checkbox') {
      if (this.checked.has(this.index)) this.checked.delete(this.index)
      else this.checked.add(this.index)
    } else if (dir) this.index = (this.index+dir+this.options.length)%this.options.length
  }
  close() {
    this.closing = true
    this.residuals.stop()
    this.bank.cancel()
    this.tools.close()
    this.monitor?.kill()
    this.worker?.stdin.end()
  }
}
