// SPDX-License-Identifier: AGPL-3.0-or-later
'use strict'
const $ = id => document.getElementById(id)
const {t,put,format}=ui
const view = $('conversation')
const message = $('prompt')
const smallScreen = matchMedia('(max-width:820px)')
const preferredId = Number(new URLSearchParams(location.search).get('trial'))
const preferredFile = new URLSearchParams(location.search).get('gguf')
const preferOriginal = new URLSearchParams(location.search).get('original')==='1'
const modelId = event => event.original ? (event.original===data?.originalModel?.original?'original':null) : event.gguf || event.trial
const originalRow = () => data?.originalRequests && data.originalModel
const fileById = id => data?.ggufs?.find(file=>file.id===id)
const isTrialBF16 = row => !!row && !row.original && !row.profile && data?.precision==='BF16'
const isNative = row => !!row?.original || isTrialBF16(row)
const savedBF16 = row => isTrialBF16(row) && data.bf16TrialRequests && data.bf16Trials?.includes(row.id)
const liveBF16 = row => isTrialBF16(row) && data.bf16TrialRequests && data.bf16Adapters && !savedBF16(row)
const canConnect = row => !!row && (!isTrialBF16(row) || savedBF16(row) || liveBF16(row))
const precisionLabel = row => row?.original?'BF16':liveBF16(row)?'BF16 · LoRA':row?.nvfp4_mode ? row.profile+' · '+row.nvfp4_mode : row?.profile || data?.precision || '—'
const trialHint = row => row?.original?'originalHint':savedBF16(row)?'mergedHint':liveBF16(row)?'adapterHint':'needBase'
const iqProfile = row => ['IQ2_S','IQ2_M','IQ3_S'].includes(row?.profile)
const canBF16 = row => row?.profile==='NVFP4' && !!data?.nvfp4Inputs && !!data?.bf16Requests
const canFP4 = row => iqProfile(row) ? !!data?.iqFp4 :
  row?.profile ? data?.nativeFp4 && row.profile==='NVFP4' && (!row.nvfp4_mode || data?.nvfp4Inputs) : data?.blackwell
function defaultActivation(row){
  if(isNative(row))return 'bf16'
  if(row?.nvfp4_mode==='W4A16' && canBF16(row))return 'bf16'
  if(row?.nvfp4_mode==='W4A8' || row?.nvfp4_mode==='W4A16')return 'q8'
  return canFP4(row) && !iqProfile(row)?'fp4':'q8'
}
let data, selected, connected, filter = false, running = false, closed = false
let history = [], controller, stopping = false
let waiting = [], generating = false
let serverActive=false
let previousKV='Q8', nativeKV='BF16', connectedOptions
function updateUsage(used=0,limit=Number($('ctxSelect').value)) {
  if(!limit)return
  const ratio=100*used/limit
  put($('context'),'used',format(used),format(limit))
  $('contextPercent').textContent=ratio.toFixed(2)+'%'
  $('contextProgress').value=ratio
  $('usage').classList.toggle('high',ratio>=85)
}
function memoryOptions(catalog) {
  $('activation').options[0].disabled=!catalog.blackwell
  $('activation').value=catalog.blackwell?'fp4':'q8'
  if(catalog.gpu)$('online').title=catalog.gpu
  for(const [id,values,initial] of [
    ['ctxSelect',catalog.contexts || [16384],String(catalog.context)],
    ['kvSelect',[...(catalog.caches || ['Q8']),'BF16'],'Q8']
  ]) {
    const select=$(id)
    const previous=select.value || initial
    select.replaceChildren(...values.map(n=>new Option(id==='ctxSelect'?(n/1024)+'K':n,String(n))))
    select.value=previous
  }
  updateUsage()
}
let placement = ''
function markConnected(event) {
  connected=modelId(event)
  connectedOptions=event
  serverActive=true
  if(event.context)$('ctxSelect').value=String(event.context)
  const native=event.activation==='bf16' && !event.gguf
  if(event.kv){
    if(native)nativeKV=event.kv
    else previousKV=event.kv
    $('kvSelect').value=event.kv
  }
  if(event.activation)$('activation').value=event.activation
  placement=native ? ' · KV '+event.kv+' · GPU / RAM' : Number.isInteger(event.gpuLayers) && Number.isInteger(event.cpuLayers)
    ? ' · GPU '+event.gpuLayers+' · CPU '+event.cpuLayers
    : ''
}
let timer,started,lastUpdate
const duration = seconds => Math.floor(seconds/60)+':'+String(Math.floor(seconds%60)).padStart(2,'0')
function tick(){
  const now=performance.now()
  put($('elapsed'),'elapsed',duration((now-started)/1000))
  if(now-lastUpdate>30000)put($('amount'),'awaiting',duration((now-lastUpdate)/1000))
}
function progress(e){
  lastUpdate=performance.now()
  if(!timer){
    started=lastUpdate
    $('loading').hidden=false
    $('connect').hidden=true
    $('intro').hidden=false
    timer=setInterval(tick,1000)
    view.scrollTop=0
  }
  if(e.connecting)put($('stage'),'connecting',e.connecting)
  else put($('stage'),'server',e.text)
  if(e.total>0){
    const fraction=Math.min(1,Math.max(0,e.done/e.total))
    $('progress').value=fraction
    $('percent').textContent=(fraction*100).toFixed(1)+'%'
    const detail=e.stage==='load'?'':(e.done/2**30).toFixed(2)+' / '+(e.total/2**30).toFixed(2)+' GiB'
    const eta=fraction>.02 && fraction<1 && e.elapsed>3?duration(Math.ceil(e.elapsed*(1/fraction-1))):''
    put($('amount'),'loadDetail',detail,eta)
  }else{
    $('progress').removeAttribute('value')
    $('percent').textContent=''
    put($('amount'),'wait')
  }
  tick()
}
function hideProgress(){
  clearInterval(timer)
  timer=null
  $('loading').hidden=true
}
const label = id => id==='original'?t('original'):fileById(id)?.name || (typeof id==='string'?'GGUF':'Trial #'+String(id).padStart(2,'0'))
const header = {'Content-Type':'application/json','X-Trial-Chat':'1'}
const post = (path,body={},signal) => fetch('/api/'+path,{method:'POST',headers:header,body:JSON.stringify(body),signal})

for (let i=0;i<24;i++) {
  const curve=document.createElementNS('http://www.w3.org/2000/svg','path')
  let d=''
  for(let x=0;x<=416;x+=2){
    const u=x/416, env=Math.sin(Math.PI*u)**1.7
    const y=66+env*(43*Math.sin(9.6*u+i*.137-2.1)+13*Math.sin(u*17-i*.13))+(i-12)*.32
    d+=(x?'L':'M')+x+' '+y.toFixed(1)
  }
  curve.setAttribute('d',d)
  curve.setAttribute('opacity',.32+.65*Math.sin(Math.PI*i/24))
  $('wave').querySelector('g').append(curve)
}

function state(key,error=false,...values) {
  put($('state'),key,...values)
  $('state').classList.toggle('error',error)
}
function controls() {
  const blocked=closed || running || stopping
  const ready=connected && connected===selected?.id
  $('connect').disabled=blocked || !canConnect(selected)
  $('connect').textContent=ready?t('connected'):selected?t('connect',label(selected.id)):t('connectAny')
  $('connect').hidden=!!ready || !!timer
  $('cancelLoad').disabled=stopping || closed
  $('fresh').disabled=blocked
  $('reloadBtn').disabled=blocked
  $('unload').disabled=closed || stopping || !(connected || running || serverActive)
  for(const id of ['ctxSelect','kvSelect','activation']){
    $(id).disabled=!data || blocked || !!ready
    $(id).title=t(ready?'changeAfterUnload':'beforeConnect')
  }
  $('gguf').disabled=blocked
  const nv=selected?.profile==='NVFP4'
  const native=isNative(selected)
  const inputs=$('activation').options
  inputs[0].textContent=iqProfile(selected)?t('iqPrefill'):nv?'W4A4 · Blackwell FP4':'Blackwell FP4'
  inputs[1].textContent=nv?'W4A8 · Q8':'Q8'
  inputs[2].textContent=native?'BF16':'W4A16 · BF16'
  inputs[2].hidden=inputs[2].disabled=!native && !canBF16(selected)
  const kv=$('kvSelect')
  const supported=native ? data.bf16Kv || ['BF16'] : data?.caches || ['Q8']
  for(const opt of kv.options)opt.hidden=opt.disabled=!supported.includes(opt.value)
  if(native){
    kv.value=supported.includes(nativeKV)?nativeKV:'BF16'
    $('activation').value='bf16'
    $('activation').disabled=true
    $('activation').title=t(trialHint(selected))
    if(supported.length===1)kv.disabled=true
    else if(!ready)kv.title=t('packedKv')
  } else if(data)kv.value=supported.includes(previousKV)?previousKV:supported[0]
  if(!native && !canFP4(selected) && !canBF16(selected)) {
    $('activation').disabled=true
    $('activation').title=t('nativeFP4')
  } else if(iqProfile(selected) && !ready) $('activation').title=t('iqHelp')
  const inputBlocked=closed || stopping || (running && !generating)
  $('level').disabled=inputBlocked
  $('send').disabled=inputBlocked || !ready || !message.value.trim()
  $('send').title=t(generating || waiting.length?'enqueue':'send')
  $('send').setAttribute('aria-label',$('send').title)
  $('stopGeneration').hidden=!generating
  $('stopGeneration').disabled=stopping || closed
  $('resumeQueue').hidden=!waiting.length || running || closed
  $('resumeQueue').disabled=!ready || stopping
  $('resumeQueue').textContent=t(ready?'resume':'resumeAfterConnect')
  message.disabled=inputBlocked || !ready
  message.placeholder=t(!ready?'connectPrompt':generating || waiting.length?'queuePrompt':'prompt')
  $('active').textContent=connected?label(connected)+' · '+(connected==='original'?'BF16':fileById(connected)?.profile || data.precision)+placement:t('noTrial')
  $('budget').textContent=data && $('level').value!=='off'?t('budget',format(data.levels[$('level').value])):''
  $('trials').inert=blocked
}
function showQueue() {
  $('queue').hidden=!waiting.length
  $('queueCount').textContent=t('queued',waiting.length)
  $('pending').replaceChildren(...waiting.map((q,i)=>{
    const row=document.createElement('li')
    const index=document.createElement('span')
    index.textContent=String(i+1)
    const text=document.createElement('span')
    text.textContent=q.prompt
    text.title=q.prompt
    const level=document.createElement('span')
    level.textContent=t(q.thinking)
    const cancel=document.createElement('button')
    cancel.type='button'
    cancel.textContent=t('cancel')
    cancel.setAttribute('aria-label',t('cancelQueued',i+1))
    cancel.onclick=()=>{
      waiting=waiting.filter(entry=>entry!==q)
      showQueue()
      controls()
    }
    row.append(index,text,level,cancel)
    return row
  }))
}
function sendNext() {
  if(running || stopping || closed || !waiting.length || !connected || connected!==selected?.id)return
  const {prompt,thinking}=waiting[0]
  if(history.length>=65535 || history.reduce((n,m)=>n+m.content.length,prompt.length)>4194304){
    state('tooLong',true)
    controls()
    return
  }
  waiting.shift()
  showQueue()
  run(prompt,thinking)
}
function reset() {
  history=[]
  updateUsage()
  waiting=[]
  showQueue()
  $('messages').replaceChildren()
  $('intro').hidden=false
  put($('tokens'),'')
  $('rate').querySelector('b').textContent='—'
  message.value=''
  message.style.height=''
}
function intro() {
  const ready=selected && selected.id===connected
  $('title').textContent=ready?t('chatWith',label(connected)):selected?label(selected.id):t('choose')
  $('description').textContent=selected?.original ? t('originalHint') : selected?.profile
    ? t('fileHint',precisionLabel(selected),(selected.size/2**30).toFixed(2)) : selected
    ? t('description',selected.refused,selected.kl.toFixed(6),selected.layers)
    : t(originalRow() || data?.ggufs?.length?'chooseFile':'chooseHint')
  if(isTrialBF16(selected))$('description').textContent+=' '+t(trialHint(selected))
  if(isNative(selected) && data.bf16Kv?.length>1)$('description').textContent+=' '+t('packedKv')
  $('gguf').value=selected?.original || selected?.profile ? selected.id : savedBF16(selected)?'trial-'+selected.id:''
  $('modelName').textContent=data?.modelName || '—'
  $('precision').textContent=precisionLabel(selected)
  if(selected?.nvfp4_mode && !ready && (
      (selected.nvfp4_mode==='W4A16' && !canBF16(selected)) ||
      (selected.nvfp4_mode==='W4A4' && !canFP4(selected)))){
    $('description').textContent+=' '+t('missingActivation',selected.nvfp4_mode)
  }
  controls()
}
function choose(row) {
  if (running || closed) return
  if (selected?.id!==row.id) {
    if ((history.length || waiting.length || message.value) && !confirm(t('changeTrial'))) {intro();return}
    reset()
    selected=row
    $('activation').options[0].disabled=!canFP4(row)
    if(connected===row.id && connectedOptions){
      markConnected(connectedOptions)
    } else {
      $('activation').value=defaultActivation(row)
    }
    state(connected===row.id?'connected':'ready')
    intro()
    for(const el of $('trials').children){
      const active=el.dataset.id===String(row.id)
      el.classList.toggle('selected',active)
      el.setAttribute('aria-pressed',active)
    }
  }
  document.body.classList.remove('open')
}
function list() {
  if (!data) return
  const query=$('find').value.replace(/^#/,'').trim()
  const matches=data.trials.filter(x=>(!filter || x.kl<=data.limit) && (!query || String(x.id).includes(query.replace(/^0+(?=\d)/,''))))
  const items=document.createDocumentFragment()
  for (const row of matches) {
    const button=document.createElement('button')
    button.className='trial'+(selected?.id===row.id?' selected':'')
    button.dataset.id=row.id
    button.setAttribute('aria-pressed',row.id===selected?.id)
    const values=['#'+String(row.id).padStart(2,'0'),row.refused,row.kl.toFixed(6)]
    for(const [i,value] of values.entries()){
      const el=document.createElement('span')
      el.textContent=value
      if(i===0 && row.id===data.preferred){
        const star=document.createElement('b')
        star.textContent='★'
        el.append(star)
      }
      if(i===2 && row.kl<=data.limit) el.className='pass'
      button.append(el)
    }
    button.title=t('layers',label(row.id),row.layers,row.kl.toFixed(6))
    button.addEventListener('click',()=>choose(row))
    items.append(button)
  }
  if (!matches.length) items.append(t('noMatch'))
  $('trials').replaceChildren(items)
  $('count').textContent=matches.length+' / '+data.total
  $('all').classList.toggle('active',!filter)
  $('passed').classList.toggle('active',filter)
}
async function load(initial=false) {
  if(running || closed) return
  try {
    const res=await fetch('/api/trials')
    if(!res.ok) throw new Error(t('checkServer'))
    const next=await res.json()
    if (running) return
    if(data && (selected?.original ? next.originalModel?.original!==selected.original :
        selected?.profile ? !next.ggufs?.some(x=>x.id===selected.id) : data.run!==next.run)){
      connected=selected=null;reset()
    }
    data=next
    const merged=data.trials.filter(savedBF16)
    const original=originalRow()
    $('ggufPicker').hidden=!original && !data.ggufs?.length && !merged.length
    const placeholder=new Option(t('pickModel'),'')
    placeholder.dataset.i18n='pickModel'
    placeholder.disabled=true
    $('gguf').replaceChildren(placeholder,
      ...(original?[new Option(t('original')+' · BF16 · '+original.name,'original')]:[]),
      ...merged.map(x=>new Option('BF16 · '+label(x.id),'trial-'+x.id)),
      ...(data.ggufs||[]).map(x=>new Option(precisionLabel(x)+' · '+x.name,x.id)))
    data.trials.sort((a,b)=>b.id-a.id)
    $('precision').textContent=data.precision||'—'
    if(initial)memoryOptions(data)
    $('limit').textContent='KL ≤ '+data.limit
    list()
    if (initial) {
      const health=await fetch('/api/health').then(r=>r.json()).catch(()=>({}))
      if (running || closed || selected) return
      serverActive=!!(health.loaded || health.busy)
      if (health.loaded && !health.busy) markConnected(health)
      const wanted=preferOriginal?'original':preferredFile || preferredId || connected
      const row=wanted==='original'?original:fileById(wanted) || data.trials.find(x=>x.id===wanted)
        || (!wanted && !data.trials.length && !data.ggufs?.length && original)
      if(row){
        choose(row)
        $('trials').querySelector('.selected')?.scrollIntoView({block:'center'})
      }
    }
    if(!original && !data.trials.length && !data.ggufs?.length) state('noCompleted')
    else if(!data.finished && !selected?.profile && !selected?.original && data.trials.length) state('partial')
    intro()
  } catch(err) {state('checkServer',true)}
}
function append(role,text) {
  $('intro').hidden=true
  const item=document.createElement('article')
  item.className=role
  if(role==='user') item.textContent=text
  else {
    const title=document.createElement('strong')
    title.textContent=selected.profile?label(selected.id):[data.modelName,label(selected.id)].filter(Boolean).join(' · ')
    const body=document.createElement('div')
    body.className='body'
    item.append(title,body,document.createElement('small'))
  }
  $('messages').append(item)
  view.scrollTop=view.scrollHeight
  return item
}
function finish(item,answer,reason,counts) {
  renderAnswer(item,answer,true)
  put(item.querySelector('small'),'stats',...counts,$('rate').textContent,reason==='length')
}
const uiError=key=>Object.assign(new Error(t(key)),{uiKey:key})
async function* readStream(response) {
  if(!response.ok) throw uiError('checkRequest')
  const reader=response.body.pipeThrough(new TextDecoderStream()).getReader()
  let rest=''
  try {
    while(true){
      const {value,done}=await reader.read()
      if(done)break
      const lines=(rest+value).split('\n')
      rest=lines.pop()
      for(const line of lines) if(line) yield JSON.parse(line)
    }
  } finally {reader.releaseLock()}
}
async function run(prompt,thinking=$('level').value) {
  if(running || closed || !canConnect(selected) || stopping) return
  running=true
  generating=!!prompt
  controller=new AbortController()
  let messages=prompt?[...history,{role:'user',content:prompt}]:[]
  const context=Number($('ctxSelect').value),kv=$('kvSelect').value,activation=$('activation').value
  let answer='',item,finished=false,counts=[0,0],answerNote,recurrences=0
  if(prompt){
    append('user',prompt)
    item=append('assistant')
  }
  controls()
  state(prompt?'sending':'preparing')
  if(!prompt) progress({connecting:label(selected.id)})
  put($('tokens'),'')
  $('rate').querySelector('b').textContent='—'
  try{
    const source=selected.original ? {trial:0,original:selected.original}
      : selected.profile ? {trial:0,gguf:selected.id} : {trial:selected.id,run:data.run}
    const response=await post(prompt?'chat':'load',{...source,thinking,messages,context,kv,activation},controller.signal)
    for await(const e of readStream(response)){
      if(e.type==='error') throw Error(e.text)
      if(Number.isInteger(e.used))updateUsage(e.used,e.context)
      if(e.type==='compacted'){
        messages=[...e.prefix,...messages.slice(e.cut)]
        const note=document.createElement('div')
        note.className='compact-note'
        put(note,'compacted',format(e.before),format(e.used))
        item.previousElementSibling.before(note)
        state('summary')
      }
      if(e.type==='status') {
        state('server',false,e.text)
        if(!prompt || timer || e.stage || /토크나이저|임시 파일|적재 중|가중치 적용/.test(e.text)) progress(e)
      }
      if(e.type==='prefill'){
        updateUsage(e.count,context)
        hideProgress()
        $('intro').hidden=true
        view.scrollTop=view.scrollHeight
        state('prefillRate',false,e.rate)
      }
      if(e.type==='loop' && item){
        recurrences=e.recurrences || 0
        if(e.channel==='answer'){
          // Replace the entire rendered prefix, including a possibly open code fence.
          answer=e.prefix
          renderAnswer(item,answer)
          if(!answerNote){
            answerNote=document.createElement('div')
            answerNote.className='compact-note'
            item.querySelector('.body').before(answerNote)
          }
          put(answerNote,e.retry?'answerRetry':'answerStopped')
        }else{
          const note=document.createElement('div')
          note.className='compact-note'
          put(note,recurrences>=2 && selected?.profile?'loopRepair':'loopStop')
          item.querySelector('.body').before(note)
        }
      }
      if(e.type==='delta'){
        const follow=view.scrollHeight-view.clientHeight-view.scrollTop<90
        thoughtDelta(item,e)
        if(e.text){
          answer+=e.text
          renderAnswer(item,answer)
        }
        state(e.thinking?'reasoning':'responding')
        counts=[format(e.thoughts),format(e.answers)]
        put($('tokens'),'counts',...counts)
        $('rate').querySelector('b').textContent=e.rate?e.rate.toFixed(1):'—'
        if(follow)view.scrollTop=view.scrollHeight
      }
      if(e.type==='done'){
        if(modelId(e)!==selected.id)throw uiError('wrongTrial')
        finished=true
        markConnected(e)
        const repeated=e.reason==='repetition'
        if(prompt){
          if(!repeated)history=[...messages,{role:'assistant',content:answer}]
          if(answerNote){
            put(answerNote,repeated?'answerStopped':'answerRetried')
            if(recurrences>=2 && selected?.profile){
              const hint=document.createElement('div')
              hint.className='compact-note'
              put(hint,'answerRepair')
              answerNote.after(hint)
            }
          }
          finish(item,answer,e.reason,counts)
        }else updateUsage(0,context)
        state(repeated?'answerStopped':prompt?'done':'connectedStatus',repeated,placement)
      }
    }
    if(!finished) throw uiError('lost')
  } catch(e){
    connected=null
    serverActive=false
    if(prompt){
      const panel=item.querySelector('.thought.live')
      if(panel){
        panel.classList.remove('live')
        put(panel.querySelector('.phase'),'interruptedThought')
      }
      put(item.querySelector('small'),'interrupted')
      if(e.name!=='AbortError') {
        if(!waiting.length && !message.value)message.value=prompt
        else {waiting.unshift({prompt,thinking});showQueue()}
      }
      $('intro').hidden=false
    }
    state(e.name==='AbortError'?'stopped':e.uiKey||'server',true,e.message)
  } finally {
    hideProgress()
    running=false
    generating=false
    controller=null
    intro()
    if(connected && !prompt)message.focus()
    if(prompt && finished)sendNext()
  }
}
async function unload(){
  if(stopping)return
  stopping=true
  controller?.abort()
  controls()
  try{
    const res=await post('unload')
    if(!res.ok)throw Error()
    connected=null
    serverActive=false
    updateUsage()
    $('intro').hidden=false
    state(waiting.length?'paused':'freed')
  } catch{state('serverError',true)}
  finally{stopping=false;intro()}
}
$('language').onchange=()=>{
  const listTop=$('trials').scrollTop
  const queueTop=$('pending').scrollTop
  const follow=view.scrollHeight-view.clientHeight-view.scrollTop<90
  ui.apply($('language').value)
  const option=$('gguf').querySelector('option[value="original"]')
  if(option)option.textContent=t('original')+' · BF16 · '+data.originalModel.name
  list()
  showQueue()
  intro()
  $('trials').scrollTop=listTop
  $('pending').scrollTop=queueTop
  if(follow)view.scrollTop=view.scrollHeight
}
$('find').oninput=list
$('gguf').onchange=()=>{
  const id=$('gguf').value
  const row=id==='original'?originalRow():fileById(id) || data.trials.find(x=>'trial-'+x.id===id && savedBF16(x))
  if(row)choose(row)
}
$('passed').onclick=()=>{filter=true;list()}
$('all').onclick=()=>{filter=false;list()}
$('drawer').onclick=()=>document.body.classList.toggle('open')
$('shade').onclick=()=>document.body.classList.remove('open')
$('reloadBtn').onclick=()=>load()
$('level').onchange=controls
$('ctxSelect').onchange=()=>updateUsage()
$('kvSelect').onchange=()=>{
  if(isNative(selected))nativeKV=$('kvSelect').value
  else previousKV=$('kvSelect').value
}
$('connect').onclick=()=>run('')
$('fresh').onclick=()=>{
  if(waiting.length && !confirm(t('newConfirm')))return
  reset()
  intro()
  state(connected===selected?.id?'connected':'idle')
  if(connected)message.focus()
}
$('resumeQueue').onclick=sendNext
$('stopGeneration').onclick=unload
$('unload').onclick=unload
$('cancelLoad').onclick=unload
$('close').onclick=async()=>{
  if(!confirm(t('closeConfirm')))return
  controller?.abort()
  try{
    await post('close')
    closed=true
    connected=null
    put($('serverLabel'),'offline')
    state('reopen')
    controls()
  }catch{state('disconnected',true)}
}
$('composer').onsubmit=e=>{
  e.preventDefault()
  const prompt=message.value.trim()
  if(message.disabled || !prompt || !connected || connected!==selected?.id)return
  const first=!waiting.length
  waiting.push({prompt,thinking:$('level').value})
  message.value=''
  message.style.height=''
  showQueue()
  controls()
  message.focus()
  if(first)sendNext()
}
message.oninput=()=>{message.style.height='auto';message.style.height=message.scrollHeight+'px';controls()}
message.onkeydown=e=>{
  if(e.key==='Enter' && !e.shiftKey && !e.isComposing && e.keyCode!==229){
    e.preventDefault()
    $('composer').requestSubmit()
  }
}
if(smallScreen.matches && !preferredId)document.body.classList.add('open')
intro()
load(true)
setInterval(async()=>{
  if(running || stopping || closed || !data || document.hidden)return
  try {
    const health=await fetch('/api/health').then(r=>r.json())
    if(running || stopping || closed)return
    serverActive=!!(health.loaded || health.busy)
    if(connected && !health.busy && (!health.loaded || modelId(health)!==connected ||
        (health.context && health.context!==Number($('ctxSelect').value)) ||
        (health.kv && health.kv!==$('kvSelect').value) ||
        (health.activation && health.activation!==$('activation').value))) {
      connected=null
      $('intro').hidden=false
      updateUsage()
      state('reconnect')
    }
    intro()
  }catch{}
},5000)
