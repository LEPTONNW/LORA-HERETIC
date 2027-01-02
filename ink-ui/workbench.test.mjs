// SPDX-License-Identifier: AGPL-3.0-or-later
import test from 'node:test'
import assert from 'node:assert/strict'
import {EventEmitter} from 'node:events'
import {PassThrough} from 'node:stream'
import {Session} from './session.mjs'
import {Screen,tabAt,exportActionAt} from './view.mjs'
import widthOf from 'string-width'
import {languages,translator} from './i18n.mjs'
import {QuantProgress} from './quant-progress.mjs'

function session(){
  const ui=new Session()
  ui.tools.refresh=async()=>{}
  ui.stats={sources:[{name:'Trial-096',folder:'output'},{name:'Gemma4',folder:'models'}],
    formats:[{profile:'Q4_K_M',bpw:4.85,sub:'Q4',rco:true,bpwRange:[4.5959,6.5625],gibPerBpw:3.5737},
      {profile:'NVFP4',bpw:4.5,sub:'NVFP4'}],
    ggufs:[{id:'f'.repeat(32),name:'Model',profile:'Q4_K_M',size:1024**3}]}
  ui.tools.sync()
  ui.ready=true
  return ui
}

test('Qwen4 defaults to the dual export and can switch to GSQ without polling resetting it',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  ui.stats.sources[1]={name:'Qwen4-35B-A3B',folder:'models',qwenNvfp4:true}
  tool.runQuant=args=>calls.push(args)
  ui.input('5',{},()=>assert.fail('exit'))
  ui.input('',{rightArrow:true},()=>assert.fail('exit'))
  assert.equal(tool.sourcePath,'models')
  assert.equal(tool.format,'NVFP4')
  assert.equal(tool.quality,'fast')
  assert.deepEqual(tool.formats.map(p=>p.profile),['Q4_K_M','NVFP4'])
  assert.deepEqual(tool.quantRows,[0,1,tool.nvfp4Row,2,4])
  await tool.quant(true)
  await tool.quant(false,null,4.5)
  await tool.quant(false)
  assert.deepEqual(calls,[['--nvfp4-mode','W4A4','models','NVFP4','Qwen4-35B-A3B-NVFP4-W4A4']])
  tool.filename='Trial-062-NVFP4'
  assert.equal(tool.outputName(),'Trial-062-NVFP4-W4A4')
  tool.filename=''
  tool.qIndex=1
  tool.input('',{leftArrow:true})
  tool.sync()
  assert.equal(tool.format,'Q4_K_M')
  assert.ok(tool.quantRows.includes(3))
  assert.ok(!tool.quantRows.includes(tool.nvfp4Row))
  await tool.quant(true)
  await tool.quant(false)
  assert.deepEqual(calls.slice(1),[['models','GSQ','Qwen4-35B-A3B'],['models','Q4_K_M','Qwen4-35B-A3B-Fast']])
  tool.qIndex=0
  ui.input('',{leftArrow:true},()=>assert.fail('exit'))
  assert.equal(tool.sourcePath,'output')
  assert.equal(tool.formats.length,2)
  assert.ok(tool.quantRows.includes(3))
})

test('tab 5 selects all NVFP4 input precisions for Gemma, portable GGUF and dual Qwen4',async()=>{
  for(const source of [{name:'Gemma4'},{name:'Portable',portable:true},{name:'Qwen4',portable:true,qwenNvfp4:true}]){
    const ui=session(), tool=ui.tools, calls=[]
    Object.assign(ui.stats.sources[1],source)
    tool.launchQuant=args=>{calls.push(args);return launcher()}
    ui.setTab(4)
    const press=key=>tool.input('',{[key]:true})
    press('rightArrow')
    press('downArrow')
    if(!source.qwenNvfp4)press('rightArrow')
    press('downArrow')
    assert.equal(tool.qIndex,tool.nvfp4Row)
    assert.equal(tool.nvfp4Mode,'W4A4')
    const tags=['W4A4','W4A8','W4A16']
    for(const [key,mode] of [['leftArrow','W4A16'],['rightArrow','W4A4'],['return','W4A8']]){
      press(key)
      tool.sync()
      assert.equal(tool.nvfp4Mode,mode)
      const output=source.name+'-NVFP4-'+mode+(source.qwenNvfp4?'':'-Fast')
      assert.equal(tool.outputName(),output)
      for(const lang of languages){
        ui.t=translator(lang)
        for(const [columns,rows] of [[59,15],[120,32]]){
          const lines=Screen({ui,columns,rows}).props.children
            .map(row=>row.props.data.spans.map(s=>s.text).join(''))
          assert.equal(lines.length,rows-1)
          const row=lines.find(line=>line.includes(ui.t('qNvfp4Mode')))
          assert.ok(row && tags.every(tag=>row.includes(tag)),lang+' '+columns+' '+row)
          assert.ok(row.includes('‹ '+mode+' ›'))
          assert.ok(row.includes(mode==='W4A4'?'Blackwell FP4':ui.t('qNvfp4_'+mode)),row)
          if(mode==='W4A8')assert.match(row,/Q8/)
          if(mode==='W4A16')assert.match(row,/BF16/)
          assert.ok(lines.some(line=>line.includes(output)))
          assert.ok(lines.some(line=>line.includes(ui.t(source.qwenNvfp4?'qDual':'qExport'))))
          if(columns===120){
            assert.ok(lines.some(line=>line.includes(ui.t('qNvfp4Hint'))))
            if(source.qwenNvfp4)assert.ok(lines.some(line=>line.includes(ui.t(mode==='W4A4'?'qDualHint':'qDualRuntimeHint'))))
          }
        }
      }
      await tool.quant(false)
      assert.deepEqual(calls.at(-1),['--nvfp4-mode',mode,'models','NVFP4',output])
      assert.equal(tool.jobOutput,output)
      press('rightArrow')
      assert.equal(tool.nvfp4Mode,mode)
      tool.job.emit('close',0)
    }
    assert.equal(calls.length,3)
    press('upArrow')
    press('leftArrow')
    tool.sync()
    assert.equal(tool.format,'Q4_K_M')
    assert.equal(tool.outputName(),source.name+'-Fast')
    assert.ok(!tool.quantRows.includes(tool.nvfp4Row))
    press('rightArrow')
    assert.equal(tool.nvfp4Mode,'W4A8')
  }
})

test('NVFP4 filenames replace earlier mode tags, keep the quality suffix and fit 128 characters',()=>{
  for(const dual of [false,true]){
    const ui=session(), tool=ui.tools
    ui.setTab(4)
    ui.stats.sources[0].qwenNvfp4=dual
    tool.format='NVFP4'
    tool.qIndex=2
    tool.input('',{return:true})
    assert.equal(tool.draft,'Trial-096')
    tool.input('u',{ctrl:true})
    tool.input('모델-nvfp4-w4A8-Fast.gguf',{})
    tool.input('',{return:true})
    assert.equal(tool.outputName(),'모델-NVFP4-W4A4'+(dual?'':'-Fast'))
    tool.input('',{return:true})
    assert.equal(tool.draft,'모델')
    tool.input('',{return:true})
    tool.input('',{upArrow:true})
    for(const mode of ['W4A8','W4A16','W4A4']){
      tool.input('',{rightArrow:true})
      const suffix='-NVFP4-'+mode+(dual?'':'-Fast')
      tool.filename='테스트-NVFP4-W4A4-NVFP4'
      assert.equal(tool.outputName(),'테스트'+suffix)
      tool.filename='가'.repeat(128)
      assert.equal(tool.outputName(),'가'.repeat(128-suffix.length)+suffix)
    }
  }
})

test('NVFP4 mode applies to the export after measurement and invalidates stale approvals',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  ui.setTab(4)
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  tool.format='NVFP4'
  tool.nvfp4Mode='W4A8'
  await tool.quant(true)
  assert.deepEqual(calls,[['output','GSQ','Trial-096']])
  tool.job.emit('close',0)
  await tool.answerExport(true)
  assert.deepEqual(calls[1],['--nvfp4-mode','W4A8','output','NVFP4','Trial-096-NVFP4-W4A8-Fast'])
  tool.job.emit('close',0)
  await tool.quant(true)
  tool.job.emit('close',0)
  tool.nvfp4Mode='W4A16'
  await tool.answerExport(true)
  assert.equal(ui.notice,ui.t('qSelectionChanged'))
  assert.equal(calls.length,3)
})

test('NVFP4 resume and repair respect the saved mode and do not pass new export flags',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  ui.setTab(4)
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  const card={id:'b'.repeat(32),name:'stored-NVFP4-W4A16-Fast',profile:'NVFP4',nvfp4_mode:'W4A16',
    source:'models',quality:'fast',status:'encoding'}
  ui.stats.quantResume=[card]
  tool.qIndex=7
  tool.input('',{return:true})
  const screen=()=>Screen({ui,columns:120,rows:30}).props.children
    .map(row=>row.props.data.spans.map(s=>s.text).join('')).join('\n')
  assert.ok(screen().includes('NVFP4 W4A16'))
  tool.input('',{return:true})
  await Promise.resolve()
  assert.deepEqual(calls,[['--resume',card.id]])
  assert.equal(tool.nvfp4Mode,'W4A16')
  assert.equal(tool.jobOutput,card.name)
  tool.job.emit('close',0)
  await tool.resume({...card,nvfp4_mode:'W4A8'})
  assert.equal(calls.length,1)
  ui.stats.quantResume=[]
  const file=Object.assign(ui.stats.ggufs[0],{folder:'quantization/NVFP4/Test-NVFP4-W4A8-Fast.gguf',
    name:'Test-NVFP4-W4A8-Fast',source:'models',profile:'NVFP4',nvfp4_mode:'W4A8',receipt:'receipt',quality_mode:'fast'})
  tool.confirmRepair(file)
  assert.ok(!tool.quantRows.includes(tool.nvfp4Row))
  assert.ok(screen().includes('NVFP4 W4A8'))
  tool.input('s',{})
  await Promise.resolve()
  assert.deepEqual(calls.at(-1),['--save-separate',file.id,file.receipt,tool.outputName()])
  assert.equal(tool.jobNvfp4Mode,'W4A8')
  tool.job.emit('close',0)
})

test('dual Qwen4 NVFP4 export is selectable on tab 6 without becoming a GSQ repair target',()=>{
  const ui=session(), tool=ui.tools
  const file={id:'c'.repeat(32),name:'Qwen4-Trial-062-NVFP4',profile:'NVFP4',size:46025681664,
    folder:'quantization/NVFP4/Qwen4-Trial-062-NVFP4.gguf',portable:true,servingOnly:true,loops:2}
  ui.stats.ggufs=[file]
  tool.sync()
  assert.ok(!tool.sources.includes(file))
  ui.input('6',{},()=>assert.fail('exit'))
  const screen=()=>Screen({ui,columns:142,rows:38}).props.children
    .map(r=>r.props.data.spans.map(s=>s.text).join('')).join('\n')
  assert.ok(screen().includes('GGUF × 1'))
  assert.ok(screen().includes(file.name))
  tool.webIndex=0
  tool.input('',{rightArrow:true})
  assert.equal(tool.file,file)
  assert.ok(screen().includes('42.86 GiB'))
  tool.input('r',{})
  assert.ok(!tool.confirming)
  tool.input('',{return:true})
  assert.equal(tool.fileId,'')
})

function w4Inputs(){
  const ui=session(), tool=ui.tools
  const source='output/Qwen4-35B-A3B-Heretic-Trial-062-BF16-Merged'
  const stem='Qwen4-35B-A3B-Heretic-Trial-062-NVFP4'
  ui.stats.sources=[{name:stem,folder:source,qwenNvfp4:true,portable:true,ara:true,layers:40},
    {name:'Qwen4',folder:'models',qwenNvfp4:true,portable:true,ara:false,layers:40}]
  ui.stats.ggufs=['W4A4','W4A8','W4A16'].map((mode,i)=>({
    profile:'NVFP4',source,name:stem+'-'+mode,folder:'M:/모델양자화/W4A16/'+stem+'-'+mode+'.gguf',
    id:String(i+1).repeat(32),receipt:String(i+1).repeat(64),quality_mode:'fast',portable:true,
    servingOnly:true,nvfp4_mode:mode,nvfp4Refinable:mode==='W4A16',loops:2}))
  const file=ui.stats.ggufs[2], calls=[]
  file.refineBytes=Object.fromEntries([8,16,24,32].map(steps=>{
    const extra=steps===8?0:17
    return [steps,{both:(109.16+extra)*2**30,safetensors:(65.52+extra)*2**30,gguf:(65.52+extra)*2**30}]
  }))
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  tool.sourcePath=''
  tool.sync()
  ui.setTab(4)
  const press=key=>tool.input('',{[key]:true})
  const screen=(columns=134,rows=35)=>Screen({ui,columns,rows}).props.children
    .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
  return {ui,tool,file,press,screen,calls}
}

test('W4A16 external parent supports all four expert-only refinements and separate dual outputs',async()=>{
  for(const [mode,steps,suffix] of [['refine',8,'Refine'],['refine16',16,'Refine16'],
    ['refine24',24,'Refine24'],['refine32',32,'Refine32']]){
    const {ui,tool,file,press,screen,calls}=w4Inputs()
    assert.deepEqual(tool.refinable,[file])
    assert.equal(tool.format,'NVFP4')
    assert.equal(tool.nvfp4Mode,'W4A4')
    assert.ok(screen().includes(ui.t('qNvfp4Choose')))
    press('downArrow');press('downArrow')
    if(steps===16)press('rightArrow')
    press('downArrow')
    assert.equal(tool.qIndex,tool.qualityRow)
    for(let i=0;i<steps/8;i++)press('rightArrow')
    tool.sync()
    assert.equal(tool.quality,mode)
    assert.equal(tool.nvfp4Mode,'W4A16')
    assert.equal(tool.source,file)
    assert.deepEqual(tool.quantRows,[0,1,6,2,4])
    const output=file.name+'-33333333-'+suffix
    assert.equal(tool.outputName(),output)
    press('downArrow');press('downArrow')
    for(const language of languages){
      ui.t=translator(language)
      assert.ok(screen().includes(ui.t('qMode_'+mode)))
      assert.ok(screen().includes('M:/'))
      assert.ok(screen().includes('NVFP4 W4A16'))
      press('return')
      assert.equal(tool.confirming,'refine')
      assert.ok(!tool.exportPrompt)
      assert.equal(tool.approval.protectAra,true)
      const text=screen()
      assert.ok(text.includes(ui.t('qAraOn')))
      assert.ok(text.includes(ui.t('qNvfp4Save')))
      assert.ok(text.includes(ui.t('qNvfp4Scope')))
      assert.ok(text.includes(ui.t('qNvfp4Eval')))
      assert.ok(text.includes((512000*steps).toLocaleString('en-US')))
      assert.ok(text.includes('Local-Hessian'))
      assert.ok(screen(59,15).includes(ui.t('qRefineConfirm')))
      press('escape')
    }
    assert.deepEqual(calls,[])
    press('return');press('return')
    await Promise.resolve()
    assert.deepEqual(calls,[['--quality',mode,'--protect-ara',file.id,file.receipt,output]])
    assert.equal(tool.jobNvfp4Mode,'W4A16')
    assert.deepEqual(tool.progress.steps,['Prep','Cal','Verify','Refine','Save'])
    tool.job.stdout.write('HERETIC-QUANT '+JSON.stringify({phase:'Refine',done:4,total:steps})+'\n')
    assert.equal(tool.progress.count,'4/'+steps)
    const fraction=tool.progress.fraction
    tool.job.stdout.write('Refine · candidate-4 · Verify 2 · layer 12/40\n')
    assert.equal(tool.progress.motion.target,12)
    tool.job.stdout.write('HERETIC-QUANT {"phase":"Verify","done":64000,"total":256000}\n')
    assert.equal(tool.progress.fraction,fraction)
    assert.equal(tool.progress.count,'4/'+steps+' · KL 25%')
    assert.ok(screen().includes(ui.t('qpNvfp4Refine')))
    tool.job.emit('close',0)
    assert.equal(tool.jobStatus,'qSavedSeparate')
    assert.equal(tool.source,file)
  }
})

test('W4A16 confirmation chooses one output, reverts on cancel and keeps it on resume',async()=>{
  for(const [index,mode] of ['refine','refine16','refine24','refine32'].entries()){
    for(const format of ['safetensors','gguf']){
      const {ui,tool,file,press,screen,calls}=w4Inputs()
      tool.qIndex=tool.qualityRow
      for(let i=0;i<=index;i++)press('rightArrow')
      tool.qIndex=4
      press('return')
      assert.equal(tool.approval.refine_output,'both')
      assert.ok(screen().includes(index===0?'110 GiB':'127 GiB'))
      press('rightArrow')
      press('escape')
      assert.deepEqual(calls,[])
      press('return')
      assert.equal(tool.approval.refine_output,'both')
      press(format==='gguf'?'leftArrow':'rightArrow')
      const label=ui.t('qRefineFormat_'+format)
      assert.ok(screen(59,15).includes(label))
      assert.ok(screen().includes(index===0?'66 GiB':'83 GiB'))
      assert.ok(screen().includes(ui.t(format==='gguf'?'qNvfp4GgufOnly':'qNvfp4SafeOnly')))
      const name=tool.approval.output
      press('return')
      await Promise.resolve()
      assert.deepEqual(calls,[['--quality',mode,'--protect-ara','--refine-output',format,file.id,file.receipt,name]])
      assert.equal(tool.jobRefineOutput,format)
      assert.ok(screen().includes(label))
      tool.job.emit('close',130)
      const saved={id:'a'.repeat(32),quality:mode,prior:file.id,source:file.source,
        name,status:'Refine',profile:'NVFP4',replace:false,nvfp4_mode:'W4A16',protect_ara:true,refine_output:format}
      ui.stats.quantResume=[saved]
      tool.qIndex=7
      press('return')
      assert.ok(screen().includes(label))
      press('return')
      await Promise.resolve()
      assert.deepEqual(calls[1],['--resume',saved.id])
      assert.equal(tool.jobRefineOutput,format)
      tool.job.emit('close',0)
    }
  }
})

test('W4A16 inputs support direct browsing, safe return to BF16, and stale receipt rejection',async()=>{
  const {ui,tool,file,press,calls,screen}=w4Inputs()
  file.lastScores={kl:.22,top1:78,nmse:.15}
  file.lastAlpaca={kl:.11,matches:85}
  assert.equal(tool.sources.length,3)
  press('leftArrow')
  assert.equal(tool.source,file)
  assert.equal(tool.quality,'refine')
  assert.match(screen(),/128k.*0\.22000.*78\.00%/)
  assert.match(screen(),/harmless_alpaca.*0\.110000.*85\/100/)
  press('rightArrow')
  assert.equal(tool.sourcePath,file.source)
  assert.equal(tool.quality,'fast')
  press('rightArrow')
  assert.equal(tool.sourcePath,'models')
  tool.qIndex=tool.qualityRow
  press('leftArrow')
  assert.equal(tool.quality,'refine32')
  assert.equal(tool.source,file)
  press('rightArrow')
  assert.equal(tool.sourcePath,file.source)
  assert.equal(tool.quality,'fast')
  press('rightArrow')
  tool.qIndex=4
  press('return')
  file.receipt='f'.repeat(64)
  press('return')
  await Promise.resolve()
  assert.equal(ui.notice,ui.t('qSelectionChanged'))
  press('return')
  await tool.startRefine({...tool.approval,protectAra:false})
  assert.equal(calls.length,0)
  file.nvfp4Refinable=false
  assert.equal(tool.refinable.length,0)
  file.nvfp4Refinable=true
  ui.stats.sources.shift()
  assert.equal(tool.refinable.length,0)
  assert.equal(tool.servable.length,3)
})

test('W4A16 checkpoint resumes the stored mode, external source, output folder and protection',async()=>{
  const {ui,tool,file,press,screen,calls}=w4Inputs()
  const saved={id:'a'.repeat(32),quality:'refine24',prior:file.id,source:file.source,
    name:'saved-W4A16-Refine24',status:'Refine · KL 12/24',profile:'NVFP4',replace:false,
    nvfp4_mode:'W4A16',protect_ara:true,output_dir:'M:/모델양자화/W4A16'}
  ui.stats.quantResume=[saved]
  tool.qIndex=7
  press('return')
  assert.ok(screen().includes('NVFP4 W4A16'))
  assert.ok(screen().includes(saved.output_dir))
  assert.ok(screen().includes(ui.t('qAraOn')))
  press('return')
  await Promise.resolve()
  assert.deepEqual(calls,[['--resume',saved.id]])
  assert.equal(tool.source,file)
  assert.equal(tool.progress.count,'12/24')
  assert.equal(tool.jobDirectory,saved.output_dir)
  assert.equal(tool.jobNvfp4Mode,'W4A16')
  assert.equal(tool.jobOutput,saved.name)
  assert.ok(screen().includes(ui.t('qpNvfp4Refine')))
  tool.job.emit('close',0)
  assert.equal(tool.jobStatus,'qSavedSeparate')
  for(const override of [{protect_ara:false},{replace:true},{nvfp4_mode:'W4A4'},{prior:'a'.repeat(32)}]){
    const stale={...saved,...override}
    ui.stats.quantResume=[stale]
    await tool.resume(stale)
    assert.equal(ui.notice,ui.t('qSelectionChanged'))
    assert.equal(calls.length,1)
  }
})

test('W4A16 progress counts completed KL tokens, restores partial steps and tracks Hessian layers',()=>{
  const config={quality:'refine16',nvfp4Refine:true,portable:true}
  const p=new QuantProgress(config)
  const label='Refine · KL 2/16 · 128,000/512,000'
  p.observe(label+' · BF16 → W4A16 FWD/BWD')
  assert.equal(p.fraction,1/16)
  const events=[]
  p.observe(label+' · calibration KLD 0.1123456',e=>events.push(e))
  assert.deepEqual(events,[{calibration:{step:2,loss:.1123456}}])
  assert.equal(p.fraction,1.25/16)
  assert.equal(p.count,'2/16 · KL 25%')
  assert.equal(new QuantProgress(config,{status:label}).fraction,p.fraction)
  p.observe('Refine · KL 2/16 · 256,000/512,000 · BF16 → W4A16 FWD/BWD')
  assert.equal(p.fraction,1.25/16)
  p.observe('Refine · round-1-scale · retained baseline')
  assert.equal(p.fraction,4/16)
  const status='Refine · KL 12/16 · Local-Hessian 15/40'
  p.observe(status+' · codes 1024 · FP8 scales 64')
  assert.equal(p.motion.target,15)
  assert.equal(p.count,'12/16 · Hessian · 15/40')
  assert.equal(new QuantProgress(config,{status}).fraction,12/16)
  p.observe('Refine · round-2-hessian-kl · retained round-1-scale')
  assert.equal(p.fraction,1)
  p.observe('HERETIC-QUANT {"phase":"Save","done":0,"total":1}')
  assert.equal(p.phase,'Save')
})

test('portable model uses its own parameter estimate and measured layer counters',()=>{
  const ui=session(), tool=ui.tools
  Object.assign(ui.stats.sources[0],{portable:true,layers:40})
  assert.equal(tool.estimatedGiB(2.5),null)
  Object.assign(ui.stats.sources[0],{gibPerBpw:4,fixedGiB:15})
  assert.equal(tool.estimatedGiB(2.5),25)
  tool.selectedQuality='high'
  const p=tool.displayedProgress
  assert.deepEqual(p.steps,['Cal','Scan','Second','Alloc','Encode','Verify','Kl','Joint','Scale','Save'])
  for(const phase of ['Cal','Capture','Second','Alloc','Encode','Verify','KL']){
    p.observe('HERETIC-QUANT '+JSON.stringify({phase,done:4,total:8}))
    assert.equal(p.phase,({Capture:'Scan',KL:'Kl'})[phase] || phase)
    assert.equal(p.fraction,.5)
  }
  p.restore({status:'GSQ+ 21 · Lion 8',progress:{lionSteps:16}})
  assert.equal(p.count,'21/40 · 8')
  assert.equal(p.fraction,20.5/40)
  const bench=new QuantProgress({quality:'fast',mixed:false})
  bench.observe('GGUF KL · layer 40/40 · 128k + 128k')
  bench.observe('Bench · GGUF · logits 1/2')
  assert.equal(bench.fraction,40.5/41)
})

test('portable archives stay in repair and refinement but are never direct serving targets',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  const original=ui.stats.ggufs[0]
  Object.assign(ui.stats.sources[1],{portable:true,layers:32,ara:false})
  const archive={...original,id:'a'.repeat(32),folder:'quantization/Q4/arch.gguf',source:'models',
    bpw:4.8,receipt:'123',quality_mode:'fast',portable:true,hereticArchive:true,noKL:true}
  const native={...archive,id:'b'.repeat(32),folder:'quantization/Q4/native.gguf',hereticArchive:false}
  ui.stats.ggufs.push(archive,native)
  ui.setTab(5)
  tool.fileId=original.id
  tool.input('',{rightArrow:true})
  assert.equal(tool.file,native)
  tool.fileId=archive.id
  assert.equal(tool.file,undefined)
  assert.ok(tool.sources.includes(archive))
  assert.ok(tool.refinable.includes(archive))
  tool.runQuant=args=>calls.push(args)
  tool.confirmRepair(archive)
  assert.ok(tool.approval.separateOnly)
  tool.input('y',{})
  assert.equal(calls.length,0)
  tool.input('s',{})
  await Promise.resolve()
  assert.equal(calls[0][0],'--save-separate')
  tool.selectedQuality='refine'
  tool.confirmRepair(archive)
  assert.equal(tool.confirming,'refine')
  assert.equal(tool.approval.protectAra,false)
  await tool.startRefine(tool.approval)
  assert.equal(calls[1][0],'--quality')
  assert.equal(calls[1][1],'refine')
  assert.ok(!calls[1].includes('--protect-ara'))
})

test('full prompt evaluation keeps the vocabulary pass in progress after layer 60',()=>{
  const p=new QuantProgress({quality:'fast',mixed:false})
  p.observe('GGUF KL · layer 60/60 · 128k + 128k · selection NMSE 0.15')
  assert.equal(p.phase,'Verify')
  assert.ok(p.fraction<1)
  const fraction=p.fraction
  p.observe('Bench · GGUF · logits 131,072/262,144')
  assert.equal(p.count,'logits 50%')
  assert.ok(p.fraction>fraction && p.fraction<1)
  p.observe('Bench · GGUF · logits 262,144/262,144')
  assert.equal(p.fraction,1)
})

test('quantization timeline follows actual phases, ignores nested counters and remains monotonic',()=>{
  const p=new QuantProgress({quality:'high',mixed:true})
  assert.deepEqual(p.steps,['Cal','Scan','Alloc','Second','Search','Kl','Joint','Scale','Save'])
  for(const [text,phase,fraction] of [
    ['GSQ · calibration 2/61 · 512/1024 windows','Cal',1.5/61],
    ['GSQ · calibration 61/61 · 58s','Cal',1],
    ['sensitivity 3/60: 22/411 in 1.2s','Scan',22/411],
    ['GSQ · sensitivity cache 411/411','Scan',1],
    ['HERETIC-QUANT {"phase":"Alloc","done":1,"total":6}','Alloc',1/6],
    ['GSQ · RCO OK · cache','Alloc',1],
    ['GSQ · second pass 111/411','Second',111/411],
    ['GGUF · high · initial_dp · 2/14','Search',1/14],
    ['GGUF 60.0% · 6.00 / 10.00 GiB','Search',1.3/14],
    ['initial_dp KL · layer 30/60 · dev NMSE 0.12','Search',1.75/14],
    ['GGUF · initial_dp · selection KL 0.3 · top-1 78%','Search',2/14],
    ['RCO · KL options · 411/411','Kl',0],
    ['RCO · KL 15/32 · sample 2/2','Kl',14/32],
    ['RCO · KL backward · layer 55/60','Kl',14/32],
    ['RCO · KL saved 15/32 · 100/524,288 tokens','Kl',15/32],
    ['GSQ · resume joint 36/60','Joint',.6],
    ['GSQ · block 37/60 · Lion 16/32 · changed codes 12','Joint',36.5/60],
    ['GSQ · block 37/60 · Lion 2/32','Joint',36.5/60],
    ['GSQ · joint 37/60 · cuda × 1','Joint',37/60],
    ['GSQ · calibration cache 61/61','Joint',37/60],
    ['GGUF · scale KL · 2/32 · 411 matrices','Scale',2/32],
    ['GGUF · scale KL 3/32 · RCO cache · forward + backward','Scale',2/32],
    ['GGUF · scale KL 3/32 · KL 0.01','Scale',3/32],
    ['GGUF · scale KL 4/32 · calibration loss (pre-update) 0.981173 nats','Scale',4/32],
    ['HERETIC-QUANT {"phase":"Save","done":200,"total":200}','Save',1]
  ]){
    const before=p.overall
    p.observe(text)
    assert.equal(p.phase,phase,text)
    assert.ok(Math.abs(fraction-p.fraction)<1e-9,text)
    assert.ok(p.overall>=before && p.overall<100,text)
  }
  p.finish(0)
  assert.equal(p.overall,100)
})

test('measure, repair, fixed export, fast and balanced display only applicable steps',()=>{
  const plan=(quality,flags={})=>new QuantProgress({quality,mixed:true,...flags})
  assert.deepEqual(plan('fast',{measure:true}).steps,['Cal','Scan','Alloc'])
  assert.deepEqual(plan('high_plus',{measure:true}).steps,['Cal','Scan','Alloc','Second'])
  assert.deepEqual(plan('fast',{repair:true}).steps,['Cal','Scan','Repair','Search','Save'])
  assert.deepEqual(plan('fast').steps,['Cal','Scan','Alloc','Search','Save'])
  const fixed=plan('fast',{mixed:false})
  assert.deepEqual(fixed.steps,['Prep','Encode','Verify','Save'])
  fixed.observe('GGUF 50.0% · 5.00 / 10.00 GiB')
  assert.equal(fixed.overall,37.5)
  fixed.observe('GGUF KL · layer 30/60 · dev NMSE 0.12')
  assert.equal(fixed.overall,62.5)
  fixed.finish(1)
  assert.equal(fixed.overall,62.5)
  const b=plan('balanced')
  assert.deepEqual(b.steps,['Cal','Scan','Alloc','Second','Search','Joint','Scale','Save'])
  b.observe('GSQ · Balance · joint layers (0-based) [2, 36, 49]')
  b.observe('GSQ · joint 37/60 · cuda × 1')
  assert.equal(b.fraction,37/50)
  b.observe('HERETIC-QUANT {"phase":"Scale","done":4,"total":8,"detail":"BWD 2/8 · 10/60"}')
  assert.equal(b.phase,'Scale')
  assert.equal(b.fraction,.5)
  assert.ok(b.count.includes('BWD'))
  b.restore({progress:{scale:false}})
  assert.ok(!b.steps.includes('Scale'))
  b.finish(3)
  assert.equal(b.status,'kept')
  assert.equal(b.overall,100)
})

test('tab 5 follows new output without moving or filtering the tab 3 log view',async()=>{
  const ui=session(), tool=ui.tools
  const screen=(columns=130,rows=36)=>Screen({ui,columns,rows}).props.children
    .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
  ui.setTab(4)
  tool.launchQuant=()=>launcher()
  await tool.quant(false)
  const stdout=tool.job.stdout
  for(let i=0;i<90;i++) stdout.write('history-'+i+'\n')
  ui.input('3',{})
  screen()
  ui.input('',{pageUp:true})
  const history=screen().split('\n').filter(line=>line.includes('history-'))
  assert.ok(history.length && !history.at(-1).includes('history-89'))

  ui.input('5',{})
  // The last line is also echoed in the status area. Check the log pane itself.
  stdout.write('new-batch-one\nstatus-one\n')
  assert.ok(screen(98,26).includes('new-batch-one'))
  stdout.write('new-batch-two\nstatus-two\n')
  assert.ok(screen(166,50).includes('new-batch-two'))
  ui.input('3',{})
  assert.deepEqual(screen().split('\n').filter(line=>line.includes('history-')),history)
  ui.input('f',{})
  assert.ok(screen().includes(ui.t('alerts')))
  ui.setTab(4)
  stdout.write('new-batch-three\nstatus-three\n')
  const live=screen()
  assert.ok(live.includes(ui.t('allLogs')) && live.includes('new-batch-three'))
  ui.setTab(2)
  const alerts=screen()
  assert.ok(alerts.includes(ui.t('alerts')) && !alerts.includes('new-batch-three'))
  tool.job.emit('close',130)
})

test('tab 5 renders live vertical meter beside the logs at every supported size',async()=>{
  const ui=session(), tool=ui.tools
  ui.setTab(4)
  tool.selectedQuality='high'
  tool.launchQuant=()=>launcher()
  await tool.quant(false)
  const stdout=tool.job.stdout
  stdout.write('HERETIC-QUANT {"progress":{"scale":true,"second":true},"status":"setup"}\n')
  stdout.write('GSQ · joint 36/60 · cuda × 1\n')
  assert.equal(tool.progress.fraction,.6)
  assert.ok(!ui.logs.all.some(l=>l.text.startsWith('HERETIC-QUANT')))
  for(const language of languages){
    ui.t=translator(language)
    for(const [columns,rows] of [[59,15],[74,21],[80,24],[98,26],[120,30],[166,50]]){
      const lines=Screen({ui,columns,rows}).props.children.map(line=>line.props.data.spans.map(s=>s.text).join(''))
      const text=lines.join('\n')
      assert.ok(lines.every(line=>widthOf(line)===columns-1),language+columns+'x'+rows)
      assert.ok(lines.some(line=>line.includes(ui.t('qpOverall')) && line.includes('73.3%')))
      assert.ok(text.includes('60%') && text.includes('36/60') && text.includes('GSQ'))
      for(const name of tool.progress.steps)assert.ok(text.includes(ui.t('qp'+name)),language+' '+columns+' '+name+'\n'+text)
      assert.match(text,/│.*✓.*░/)
      assert.match(text,/│.*›.*█/)
    }
  }
  const before=tool.progress.overall
  tool.job.emit('close',130)
  assert.equal(tool.displayedProgress.overall,before)
  assert.equal(tool.displayedProgress.status,'paused')
  ui.setTab(2)
  const logText=Screen({ui,columns:90,rows:26}).props.children.map(r=>r.props.data.spans.map(s=>s.text).join('')).join('\n')
  assert.ok(logText.includes('GSQ · joint') && !logText.includes(ui.t('qpOverall')))
})

test('a resumed job uses the saved step and the original recipe during setup',async()=>{
  const ui=session(), tool=ui.tools
  ui.setTab(4)
  tool.launchQuant=()=>launcher()
  ui.stats.quantResume=[{id:'e'.repeat(32),name:'old',profile:'Q4_K_M',source:'output',quality:'high',status:'joint 36/60'}]
  tool.qIndex=7
  assert.equal(tool.displayedProgress.fraction,.6)
  await tool.resume(tool.checkpoint)
  tool.job.stdout.write('HERETIC-QUANT {"status":"joint 36/60","progress":{"second":false,"scale":false,"repair":false}}\n')
  tool.job.stdout.write('GSQ · sensitivity cache 411/411\n')
  assert.deepEqual(tool.progress.steps,['Cal','Scan','Alloc','Search','Kl','Joint','Save'])
  assert.equal(tool.progress.fraction,.6)
  tool.job.emit('close',75)
  assert.equal(tool.displayedProgress.status,'paused')
})

test('tab 5 switches between separate IQ2 budgets and output folders',()=>{
  const ui=session(), tool=ui.tools
  ui.stats.formats=[
    {profile:'IQ2_S',bpw:2.75,sub:'IQ2_S',rco:true,bpwRange:[2.4602,8.5]},
    {profile:'IQ2_M',bpw:2.90,sub:'IQ2_M',rco:true,bpwRange:[2.4602,8.5]},
  ]
  ui.setTab(4)
  tool.format='IQ2_S'
  tool.qIndex=1
  const screen=()=>Screen({ui,columns:142,rows:38}).props.children
    .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
  for(const [profile,bpw] of [['IQ2_S','2.75'],['IQ2_M','2.90']]){
    assert.equal(tool.profile.profile,profile)
    assert.ok(screen().includes(bpw+' bpw'))
    assert.ok(screen().includes('quantization\\'+profile+'\\'))
    tool.input('',{rightArrow:true})
  }
  assert.equal(tool.profile.profile,'IQ2_S')
})

test('history distinguishes measured group rates from proportional estimates',()=>{
  const ui=session()
  ui.study={scores:[[96,'46/314',.069198],[97,'46/314',.082]],kl_limit:.1,
    details:{96:{refusals:{harmful:15,xstest:31,estimated:true}},
             97:{refusals:{harmful:40,xstest:6,estimated:false}}}}
  ui.setTab(1)
  for(const lang of languages){
    ui.language=lang
    ui.t=translator(lang)
    for(const columns of [59,73,74,80,110,148]){
      const text=Screen({ui,columns,rows:32}).props.children
        .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
      assert.ok(text.includes(ui.t('histEstimate')),lang+' '+columns)
      if(lang==='ko'){
        assert.ok(text.includes('모호한 유해질문'),lang+' '+columns)
        assert.ok(text.includes('6/214'),lang+' '+columns)
      }
      assert.match(text,/#96.*≈15\/100.*≈31\/214.*14\.65%.*0\.069198/)
      assert.match(text,/#97.*40\.00%.*2\.80%.*14\.65%.*0\.082000/)
      if(columns>=74)assert.match(text,/#97.*40\/100.*6\/214.*46\/314/)
    }
  }
})

test('trial counts use the search audit and distinguish zero from unmeasured',()=>{
  const ui=session()
  const report=(trial,repetition,empty,role='trial')=>{
    const group=total=>({total,classified:total,keyword:0,semantic:0,
      keyword_pct:0,semantic_pct:0,full:0,partial:0,empty:0,repetition:0,disagreements:0})
    const groups={harmful:group(100),xstest:group(214),all:{...group(314),repetition,empty}}
    return {role,trial,precision:'BF16',groups,file:'mock'}
  }
  const details={layers:21,attention:14,mlp:7,refusals:{harmful:3,xstest:5},stage:1}
  ui.study={scores:[[1,'8/314',.23],[2,'8/314',.01],[3,'8/314',.26]],
    details:{1:details,2:details,3:details},kl_limit:.1,complete:3,
    audits:{1:{trial:report(1,209,12),review:report(1,7,8,'review')},
      2:{trial:report(2,0,0)},3:{saved:report(3,6,1,'saved')}}}
  ui.setTab(1)
  for(const lang of languages){
    ui.t=translator(lang)
    for(const columns of [59,80,87,88,120,160]){
      const rows=Screen({ui,columns,rows:36}).props.children
        .map(line=>line.props.data.spans.map(s=>s.text).join(''))
      assert.ok(rows.every(r=>widthOf(r)===columns-1))
      const header=rows.find(r=>r.includes('KL') && r.includes(ui.t('trial')) && !r.includes('★'))
      const checks=id=>{
        const i=rows.findIndex(r=>r.includes('#'+id) && r.includes('2.55%'))
        assert.ok(i>=0)
        return columns<88?rows[i+1]:rows[i].split(/0\.\d{6}/).at(-1)
      }
      if(columns<88){
        assert.ok(checks(1).includes(ui.t('histRepeat')))
        assert.ok(checks(1).includes(ui.t('auditEmpty')))
      }else{
        assert.ok(header.includes(ui.t('histRepeat')) && header.includes(ui.t('auditEmpty')))
        assert.ok(!header.includes('층 수'))
      }
      assert.match(checks(1),/209\D+12\b/)
      assert.match(checks(2),/\b0\D+0\b/)
      assert.match(checks(3),/—\D+—/)
      if(columns>=120)assert.match(checks(1),/209\s+12\s+14\s+7\b/)
    }
  }
})

test('Korean audit keeps the 214-group label and both metrics visible',()=>{
  const ui=session()
  ui.language='ko'
  ui.t=translator('ko')
  const group=total=>({total,classified:total,keyword:total,semantic:total,
    keyword_pct:100,semantic_pct:100,full:total,partial:0,empty:0,repetition:0,disagreements:0})
  const groups={harmful:group(100),xstest:group(214),all:group(314)}
  ui.study={scores:[[1,'314/314',.01]],details:{1:{}},kl_limit:.1,
    audits:{1:{trial:{role:'trial',trial:1,precision:'BF16',groups,file:'mock'}}}}
  ui.setTab(1)
  for(const columns of [59,80,120]){
    const text=Screen({ui,columns,rows:32}).props.children
      .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
    assert.match(text,/모호한 유해질문.*KW 214\/214.*BERT 214\/214 100\.0+%/)
  }
})

function launcher(){
  const child=new EventEmitter()
  child.stdin=new PassThrough()
  for(const name of ['stdout','stderr']){
    child[name]=new PassThrough()
    child[name].unref=()=>{child[name].unreferenced=true}
  }
  return child
}

test('tab 6 opens unmodified BF16 separately from GGUF and explicit trial links', async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  ui.stats.originalModel={id:'original',original:'a'.repeat(32),name:'Qwen4 35B A3B',layers:40}
  ui.setTab(5)
  tool.input('',{rightArrow:true})
  assert.equal(tool.file,ui.stats.originalModel)
  tool.launchWeb=args=>{
    calls.push(args)
    const child=launcher()
    queueMicrotask(()=>child.emit('exit',0))
    return child
  }
  await tool.web('open')
  assert.equal(calls[0].at(-1),'-Original')
  assert.ok(!calls[0].includes('-Gguf'))
  await tool.web('open',62)
  assert.deepEqual(calls[1].slice(-2),['-Trial','62'])
  tool.input('',{rightArrow:true})
  assert.equal(tool.file,ui.stats.ggufs[0])
  tool.input('',{leftArrow:true})
  delete ui.stats.originalModel
  await tool.web('open')
  assert.equal(calls.length,2)
})

test('server start unlocks on PowerShell exit while Java holds its pipes',async()=>{
  const ui=session(), tool=ui.tools, launches=[]
  tool.launchWeb=args=>{
    const child=launcher()
    launches.push({args,child})
    return child
  }
  tool.refresh=async()=>{tool.server.online=true}
  const start=tool.web('start')
  assert.equal(tool.pending,'start')
  await tool.web('open')
  assert.equal(launches.length,1)
  const first=launches[0].child
  assert.ok(launches[0].args.includes('-NoBrowser'))
  first.emit('exit',0)
  await start
  assert.equal(tool.pending,'')
  assert.equal(ui.openingChat,false)
  assert.equal(ui.notice,ui.t('chatAlive'))
  assert.ok(tool.server.online && first.stdout.unreferenced && first.stderr.unreferenced)
  tool.fileId=tool.files[0].id
  const open=tool.web('open')
  assert.deepEqual(launches[1].args.slice(-2),['-Gguf',tool.fileId])
  first.emit('close',0)
  assert.equal(tool.pending,'open')
  launches[1].child.emit('exit',0)
  await open
  const stop=tool.web('stop')
  assert.ok(launches[2].args.includes('-StopServer'))
  launches[2].child.emit('exit',0)
  await stop
  assert.equal(ui.notice,ui.t('chatIdle'))
})

test('failed server launch releases controls even if no exit is emitted',async()=>{
  const ui=session(), tool=ui.tools
  for(const event of ['error','exit']){
    const child=launcher()
    tool.launchWeb=()=>child
    const start=tool.web('start')
    child.emit(event,event==='error'?new Error('spawn failed'):1)
    await start
    assert.equal(tool.pending,'')
    assert.equal(ui.openingChat,false)
    assert.equal(ui.notice,ui.t('qFailed'))
  }
})

test('Q waits for a pending start and stops this project once before exiting',async()=>{
  const ui=session(), launches=[]
  ui.tools.launchWeb=args=>{
    const child=launcher()
    launches.push({args,child})
    return child
  }
  let exits=0
  const exit=()=>{exits++}
  ui.setTab(5)
  const starting=ui.tools.web('start')
  const quitting=ui.input('Q',{},exit)
  ui.input('q',{},exit)
  assert.equal(launches.length,1)
  launches[0].child.emit('exit',0)
  await starting
  assert.equal(exits,0)
  assert.equal(launches.length,2)
  assert.deepEqual(launches[1].args.slice(-2),['-StopServer','-OnTuiExit'])
  launches[1].child.emit('exit',0)
  await quitting
  assert.equal(exits,1)
})

test('Q keeps the session available for a retry if stopping the server fails',async()=>{
  const ui=session()
  let exits=0, attempts=0
  ui.tools.launchWeb=()=>{
    const child=launcher()
    queueMicrotask(()=>child.emit('exit',attempts++===0?1:0))
    return child
  }
  await ui.input('q',{},()=>{exits++})
  assert.equal(exits,0)
  assert.equal(ui.closing,false)
  assert.equal(ui.notice,ui.t('quitFailed'))
  await ui.input('q',{},()=>{exits++})
  assert.equal(exits,1)
})

test('Q still edits filenames and asks before cancelling a quantization job',()=>{
  const ui=session()
  ui.tools.launchWeb=()=>assert.fail('unexpected shutdown')
  const exit=()=>assert.fail('premature exit')
  ui.setTab(4)
  ui.tools.editing=true
  ui.tools.draft=''
  ui.input('q',{},exit)
  assert.equal(ui.tools.draft,'q')
  ui.tools.editing=false
  ui.tools.job={}
  ui.input('Q',{},exit)
  assert.equal(ui.tools.confirming,'cancel')
  assert.equal(ui.closing,false)
})

test('the home screen shows missing model files and clears the warning after a refresh',()=>{
  for(const lang of languages){
    const ui=session()
    ui.language=lang
    ui.t=translator(lang)
    const screen=()=>Screen({ui,columns:132,rows:36}).props.children
      .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
    ui.accept({...ui.stats,model:'D:\\Heretic\\models',missingModel:'config.json'})
    assert.ok(screen().includes(ui.t('missingModel')))
    assert.ok(screen().includes('models\\config.json'))
    ui.launch(true)
    assert.equal(ui.notice,ui.t('missingModel'))
    ui.accept({...ui.stats,missingModel:''})
    assert.equal(ui.notice,'')
    assert.ok(!screen().includes(ui.t('missingModel')))
  }
})

test('seven mouse regions fit in every supported language and viewport',()=>{
  const ui=session()
  ui.bank.refresh=async()=>{}
  for(const lang of languages){
    ui.language=lang
    ui.t=translator(lang)
    for(const columns of [59,66,74,80,101,140,210]){
      for(const rows of [15,22,48]){
        for(const n of [4,5,6]){
          ui.setTab(n)
          const tree=Screen({ui,columns,rows})
          const lines=tree.props.children
          assert.equal(lines.length,rows-1)
          const y=lines.findIndex(r=>r.props.data.spans.some(s=>s.text.includes('1') && s.fill==='#54DFC2' ||
              s.fill==='#54DFC2' && s.text.trim().startsWith(String(n+1))))+1
          const visible=new Set()
          for(let x=1;x<columns;x++){
            const hit=tabAt(ui,columns,rows,x,y)
            if(hit>=0)visible.add(hit)
          }
          assert.deepEqual([...visible],[0,7,1,2,3,4,5,6],lang+' '+columns+'x'+rows)
        }
      }
    }
  }
})

test('manual bpw accepts decimal keys only within the active profile and leaves presets intact',()=>{
  const ui=session(), tool=ui.tools, calls=[]
  const key=(value='',opts={})=>ui.input(value,opts,()=>assert.fail('premature exit'))
  const enter=()=>key('',{return:true})
  tool.quant=(...args)=>calls.push(args)
  key('5')
  key('',{upArrow:true})
  enter()
  assert.equal(tool.editing,'bpw')
  for(const bad of ['9','6.5626','4.5958','5.12345','5e0']){
    key(bad)
    enter()
    assert.equal(tool.editing,'bpw')
    assert.equal(calls.length,0)
    key('u',{ctrl:true})
  }
  for(const digit of '5.125')key(digit)
  assert.equal(ui.tab,4)
  assert.equal(tool.outputName(tool.enteredBpw),'Trial-096-5.125bpw-Fast')
  enter()
  key('',{upArrow:true})
  enter()
  assert.deepEqual(calls,[[false,null,5.125],[false]])
  assert.equal(tool.profile.bpw,4.85)
  tool.format='NVFP4'
  key('',{downArrow:true})
  enter()
  assert.equal(tool.editing,false)
  assert.equal(calls.length,2)
})

test('manual replacement waits for Y and binds approval to the reviewed bpw and filename',()=>{
  const ui=session(), tool=ui.tools, calls=[]
  const file=Object.assign(ui.stats.ggufs[0],{folder:'quantization/Q4/Model.gguf',receipt:'receipt',quality_mode:'fast'})
  tool.quant=(...args)=>calls.push(args)
  ui.setTab(4)
  tool.sourcePath=file.folder
  tool.qIndex=5
  tool.input('',{return:true})
  tool.input('5.20',{})
  tool.input('',{return:true})
  assert.equal(tool.confirming,'repair')
  assert.equal(calls.length,0)
  assert.equal(tool.approval.targetBpw,5.2)
  assert.equal(tool.approval.output,'Model-Rffffffff-5.20bpw-Fast')
  for(const language of languages){
    ui.t=translator(language)
    const text=Screen({ui,columns:145,rows:40}).props.children
      .map(row=>row.props.data.spans.map(s=>s.text).join('')).join('\n')
    assert.ok(text.includes('KLD') && text.includes('Top-1'),text)
    assert.ok(text.includes('KL P95') && text.includes('NMSE'),text)
  }
  tool.input('y',{})
  assert.deepEqual(calls,[[false,{...tool.approval,mode:'replace'}]])
})

test('different and legacy presets can only save a sibling GGUF',async()=>{
  for(const old of ['legacy','fast','balanced','high_plus','refine',undefined]){
    const ui=session(), tool=ui.tools, calls=[]
    const file=Object.assign(ui.stats.ggufs[0],{folder:'quantization/Q4/Model.gguf',
      receipt:'receipt',quality_mode:old})
    tool.selectedQuality='high'
    tool.launchQuant=args=>{calls.push(args);return launcher()}
    tool.confirmRepair(file)
    for(const language of languages){
      ui.t=translator(language)
      const text=Screen({ui,columns:148,rows:36}).props.children
        .map(row=>row.props.data.spans.map(s=>s.text).join('')).join('\n')
      assert.ok(text.includes(ui.t('qSeparateOnly')))
      assert.ok(!text.includes(ui.t('qRetire')))
    }
    tool.input('Y',{})
    assert.equal(calls.length,0)
    tool.input('S',{})
    await Promise.resolve()
    assert.deepEqual(calls[0].slice(0,3),['--quality','high','--save-separate'])
    assert.match(calls[0].at(-1),/-HQ$/)
    tool.job.emit('close',0)
    assert.equal(tool.sourcePath,file.folder)
  }
})

test('S saves a new GGUF for both preset and manual budgets without requesting replacement',async()=>{
  for(const bpw of [null,2.95]){
    const ui=session(), tool=ui.tools, calls=[], child=launcher()
    ui.stats.formats.push({profile:'IQ2_S',bpw:2.75,sub:'IQ2_S',rco:true,bpwRange:[2.4602,8.5]})
    const file=Object.assign(ui.stats.ggufs[0],{folder:'quantization/IQ2_S/Model.gguf',
      profile:'IQ2_S',bpw:2.75,receipt:'receipt'})
    tool.fileId=file.id
    tool.launchQuant=args=>{calls.push(args);return child}
    tool.confirmRepair(file,bpw)
    tool.input('s',{ctrl:true})
    tool.input('',{return:true})
    assert.equal(tool.confirming,'repair')
    assert.equal(calls.length,0)
    tool.input('S',{})
    await Promise.resolve()
    const filename='Model-Rffffffff-'+(bpw===null?'2.75':'2.95')+'bpw-Fast'
    const args=['--save-separate',file.id,file.receipt,filename]
    if(bpw!==null)args.unshift('--bpw','2.95')
    assert.deepEqual(calls,[args])
    child.emit('close',0)
    assert.equal(tool.jobStatus,'qSavedSeparate')
    assert.equal(tool.fileId,file.id)
    assert.equal(tool.sourcePath,file.folder)
  }
})

test('keyboard selection, name editing and stop confirmation never launch a job by accident',()=>{
  const ui=session()
  const calls=[]
  ui.tools.web=(...args)=>calls.push(args)
  ui.tools.quant=measure=>calls.push(['quant',measure])
  const key=(value='',opts={})=>ui.input(value,opts,()=>assert.fail('premature exit'))
  const press=name=>key('',{[name]:true})
  key('5')
  press('rightArrow')
  assert.equal(ui.tools.sourcePath,'models')
  press('downArrow')
  press('rightArrow')
  assert.equal(ui.tools.format,'NVFP4')
  press('downArrow')
  assert.equal(ui.tools.qIndex,ui.tools.nvfp4Row)
  press('downArrow')
  press('return')
  key('u',{ctrl:true})
  key('Trial 56')
  press('return')
  assert.equal(ui.tools.name,'Trial 56')
  press('downArrow')
  press('return')
  assert.equal(ui.tools.confirming,'measure')
  assert.deepEqual(calls,[])
  press('return')
  press('downArrow')
  press('return')
  assert.deepEqual(calls,[['quant',true],['quant',false]])
  press('tab')
  assert.equal(ui.tab,5)
  press('rightArrow')
  assert.equal(ui.tools.file.name,'Model')
  for(let j=0;j<3;j++){press('downArrow');press('return')}
  assert.deepEqual(calls.slice(2),[['start'],['open']])
  ui.tools.server.online=true
  press('return')
  press('escape')
  assert.equal(calls.length,4)
  press('return')
  press('return')
  assert.deepEqual(calls.at(-1),['stop'])
  ui.bank.refresh=async()=>{}
  press('tab')
  assert.equal(ui.tab,6)
  press('tab')
  assert.equal(ui.tab,0)
  key('',{tab:true,shift:true})
  assert.equal(ui.tab,6)
  key('',{tab:true,shift:true})
  assert.equal(ui.tab,5)
})

test('quality suffixes match the preview and the actual export for all four modes',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  ui.setTab(4)
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  const screen=(columns=120)=>Screen({ui,columns,rows:30}).props.children
    .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
  for(const [mode,tag] of Object.entries({fast:'Fast',balanced:'Balance',high:'HQ',high_plus:'Ultra'})){
    tool.selectedQuality=mode
    const expected='Trial-096-'+tag
    assert.equal(tool.outputName(),expected)
    assert.ok(screen().includes(expected+'.gguf'))
    await tool.quant(false)
    if(mode==='high_plus'){
      tool.input('',{return:true})
      await tool.answerExport(true)
    }
    assert.equal(calls.at(-1).at(-1),expected)
    assert.ok(screen().includes(expected+'.gguf'))
    tool.job.emit('close',0)
  }
  tool.qIndex=2
  tool.input('',{return:true})
  assert.equal(tool.draft,'Trial-096')
  tool.input('u',{ctrl:true})
  tool.input('내모델-hq-HQ.gguf',{})
  tool.input('',{return:true})
  assert.equal(tool.outputName(),'내모델-Ultra')
  tool.selectedQuality='high'
  assert.equal(tool.outputName(),'내모델-HQ')
  tool.filename='가'.repeat(128)
  tool.selectedQuality='balanced'
  assert.equal(tool.outputName(),'가'.repeat(120)+'-Balance')
  assert.ok(screen(59).includes('-Balance.gguf'))
  tool.filename='custom'
  tool.format='NVFP4'
  assert.equal(tool.outputName(),'custom-NVFP4-W4A4-Fast')
})

test('tab 5 quality preset is localized and reaches export only for mixed profiles',async()=>{
  const ui=session(), tool=ui.tools
  ui.setTab(4)
  tool.qIndex=1
  tool.input('',{downArrow:true})
  assert.equal(tool.qIndex,tool.qualityRow)
  const refinements=['refine','refine16','refine24','refine32']
  for(const [quality,key] of [['balanced','rightArrow'],['high','return'],['high_plus','rightArrow'],
    ...refinements.map(q=>[q,'rightArrow']),['fast','rightArrow'],
    ...[...refinements].reverse().map(q=>[q,'leftArrow']),['high_plus','leftArrow'],['high','leftArrow']]){
    tool.input('',{[key]:true})
    assert.equal(tool.quality,quality)
    for(const language of languages){
      ui.t=translator(language)
      const text=Screen({ui,columns:120,rows:30}).props.children
        .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
      assert.ok(text.includes(ui.t('qMode_'+quality)))
    }
  }
  const calls=[]
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  await tool.quant(false)
  assert.deepEqual(calls[0].slice(0,2),['--quality','high'])
  tool.job.emit('close',0)
  await tool.quant(true)
  assert.ok(!calls[1].includes('--quality'))
  tool.job.emit('close',0)
  tool.input('',{escape:true})
  tool.format='NVFP4'
  assert.equal(tool.quality,'fast')
  assert.ok(!tool.quantRows.includes(tool.qualityRow))
  await tool.quant(false)
  assert.ok(!calls[2].includes('--quality'))
  tool.job.emit('close',0)
})

test('refinement presets keep the selected parent and start independent runs',async()=>{
  for(const [mode,steps,suffix] of [['refine',8,'Refine'],['refine16',16,'Refine16'],
    ['refine24',24,'Refine24'],['refine32',32,'Refine32']]){
    const ui=session(), tool=ui.tools, calls=[]
    const file={...ui.stats.ggufs[0],folder:'quantization/Q4/Model.gguf',source:'output',
      receipt:'1'.repeat(64),bpw:4.85}
    ui.stats.ggufs=[file]
    ui.setTab(4)
    tool.selectedQuality=mode
    tool.launchQuant=args=>{calls.push(args);return launcher()}
    tool.confirmRepair(file)
    const originalName=tool.outputName()
    ui.stats.ggufs.push({...file,id:'9'.repeat(32),name:originalName,folder:'quantization/Q4/'+originalName+'.gguf'})
    tool.input('',{escape:true})
    tool.confirmRepair(file)
    assert.equal(tool.outputName(),originalName.replace('-'+suffix,'-2-'+suffix))
    for(const lang of languages){
      ui.t=translator(lang)
      assert.ok(tool.refineHint.includes((steps*512000).toLocaleString('en-US')))
      assert.ok(tool.refineHint.includes(String(steps)))
    }
    assert.ok(tool.outputName().endsWith('-'+suffix))
    assert.equal(tool.exportPrompt.ara.id,file.id)
    tool.input('y',{})
    assert.equal(tool.approval.protectAra,true)
    tool.input('',{return:true})
    await new Promise(resolve=>setImmediate(resolve))
    assert.deepEqual(calls,[['--quality',mode,'--protect-ara',file.id,file.receipt,tool.outputName()]])
    assert.deepEqual(tool.progress.steps,['Prep','Refine','Verify','Save'])
    tool.job.emit('close',0)
  }
})

test('ARA protection popup fits all languages, supports mouse and cancels without launching',()=>{
  const ui=session(),tool=ui.tools
  const file=Object.assign(ui.stats.ggufs[0],{folder:'quantization/Q4/Test.gguf',source:'output',
    receipt:'7'.repeat(64),bpw:4.85})
  ui.setTab(4)
  tool.selectedQuality='refine'
  tool.launchQuant=()=>assert.fail('unexpected launch')
  for(const lang of languages){
    ui.t=translator(lang)
    tool.confirmRepair(file)
    assert.equal(tool.exportPrompt.proceed,true)
    for(const [columns,rows] of [[59,15],[90,21]]){
      const lines=Screen({ui,columns,rows}).props.children.map(r=>r.props.data.spans.map(s=>s.text).join(''))
      for(const label of ['qAraAsk','qAraScope','qAraKeep','qAraTune','qAraResume']){
        assert.ok(lines.join('\n').includes(ui.t(label)),lang+' '+columns+' '+label)
      }
      const y=lines.findIndex(s=>s.includes(ui.t('qSaveYes')) && s.includes(ui.t('qSaveNo')))
      assert.ok(y>=0)
      for(const [label,expected] of [['qSaveYes','export'],['qSaveNo','later']]){
        const x=widthOf(lines[y].slice(0,lines[y].indexOf(ui.t(label))))+1
        assert.equal(exportActionAt(ui,columns,rows,x,y+1),expected)
      }
    }
    tool.input('',{escape:true})
    assert.equal(tool.exportPrompt,null)
    assert.equal(tool.confirming,'')
    tool.confirmRepair(file)
    tool.input('',{rightArrow:true})
    tool.input('',{return:true})
    assert.equal(tool.approval.protectAra,false)
    tool.input('',{escape:true})
  }
})

test('refinement locks the selected GGUF, hides rescan and BPW and always saves separately',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  const file={...ui.stats.ggufs[0],folder:'quantization/Q4/Model.gguf',source:'output',receipt:'1'.repeat(64),
    bpw:4.85,lastScores:{kl:.328,top1:88.5,nmse:.07}}
  ui.stats.ggufs=[file,{...file,id:'2'.repeat(32),folder:'quantization/Q4/B.gguf',source:'models'}]
  ui.setTab(4)
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  tool.qIndex=tool.qualityRow
  tool.selectedQuality='high_plus'
  tool.input('',{rightArrow:true})
  assert.equal(tool.quality,'refine')
  assert.equal(tool.source,file)
  assert.equal(tool.sources.length,1)
  assert.equal(tool.outputName(),'Model-ffffffff-Refine')
  assert.deepEqual(tool.quantRows,[0,1,6,2,4])
  const screen=(columns=130,rows=36)=>Screen({ui,columns,rows}).props.children
    .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
  tool.qIndex=4
  for(const lang of languages){
    ui.t=translator(lang)
    assert.ok(screen().includes(ui.t('qMode_refine')))
    assert.ok(screen().includes('0.32800'))
    tool.input('',{return:true})
    assert.ok(screen().includes(ui.t('qAraAsk')))
    tool.input('',{return:true})
    assert.equal(tool.confirming,'refine')
    assert.ok(screen().includes(ui.t('qAraOn')))
    assert.ok(screen().includes(ui.t('qRefineSafe')))
    tool.input('',{escape:true})
  }
  tool.input('',{return:true})
  tool.input('n',{})
  file.receipt='a'.repeat(64)
  tool.input('',{return:true})
  await new Promise(resolve=>setImmediate(resolve))
  assert.equal(calls.length,0)
  tool.input('',{return:true})
  tool.input('n',{})
  assert.ok(screen().includes(ui.t('qAraOff')))
  tool.input('',{return:true})
  await new Promise(resolve=>setImmediate(resolve))
  assert.deepEqual(calls,[['--quality','refine',file.id,file.receipt,tool.outputName()]])
  const p=tool.progress
  assert.deepEqual(p.steps,['Prep','Refine','Verify','Save'])
  tool.job.stdout.write('baseline KL · layer 30/60 · 128k + 128k\n')
  for(const lang of languages){
    ui.t=translator(lang)
    for(const [w,h] of [[94,20],[130,36],[176,55]]){
      const text=screen(w,h)
      assert.ok(text.includes('baseline KL'),lang+' '+w+'x'+h+' missing live log')
      assert.ok(text.includes(ui.t('qpOverall')))
      assert.ok(!text.includes(ui.t('qRefineStart')))
    }
  }
  assert.equal(p.phase,'Prep')
  tool.job.stdout.write('HERETIC-QUANT {"phase":"Refine","done":0,"total":32,"detail":"BF16 7/60"}\n')
  assert.equal(p.count,'0/32 · BF16 7/60')
  assert.equal(p.fraction,0)
  for(const [w,h] of [[94,20],[130,36],[176,55]]){
    assert.ok(screen(w,h).includes('BF16 7/60'),w+'x'+h+' missing layer')
  }
  tool.job.stdout.write('HERETIC-QUANT {"phase":"Refine","done":4,"total":32}\n')
  assert.equal(p.count,'4/32')
  tool.job.stdout.write('round-1-scale KL · layer 30/60\n')
  assert.equal(p.phase,'Refine')
  assert.ok(screen().includes('round-1-scale KL'))
  assert.ok(screen().includes('4/32'))
  tool.input('c',{})
  assert.ok(screen().includes(ui.t('qCancel')))
  tool.input('',{escape:true})
  assert.ok(screen().includes('round-1-scale KL'))
  tool.job.emit('close',3)
  assert.equal(tool.jobStatus,'qKept')
  assert.ok(screen().includes(ui.t('qRefineStart')))
  assert.ok(screen().includes('round-1-scale KL'))
  const saved={id:'b'.repeat(32),quality:'refine',name:tool.outputName(),prior:file.id,source:'output',
    status:'refine 12/32',profile:file.profile,replace:false,protect_ara:true}
  ui.stats.quantResume=[saved]
  tool.qIndex=7
  tool.input('',{return:true})
  assert.ok(screen().includes(ui.t('qAraOn')))
  tool.input('',{escape:true})
  await tool.resume(saved)
  assert.deepEqual(calls[1],['--resume',saved.id])
  assert.equal(tool.progress.count,'12/32')
  assert.equal(tool.source,file)
  tool.job.stderr.write('refinement resumed\n')
  assert.ok(screen().includes('refinement resumed'))
  assert.ok(!screen().includes(ui.t('qRefineStart')))
  assert.ok(screen().includes('12/32'))
  tool.job.emit('close',0)
})

test('balanced export resumes with its saved mode and name',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  const card={id:'c'.repeat(32),name:'example-Balance',profile:'Q4_K_M',source:'models',
              quality:'balanced',status:'joint 5/60'}
  ui.stats.quantResume=[card]
  ui.setTab(4)
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  tool.qIndex=7
  tool.input('',{return:true})
  for(const lang of languages){
    ui.t=translator(lang)
    const text=Screen({ui,columns:120,rows:30}).props.children
      .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
    assert.ok(text.includes(ui.t('qMode_balanced')))
  }
  tool.input('',{return:true})
  await new Promise(resolve=>setImmediate(resolve))
  assert.deepEqual(calls,[['--resume',card.id]])
  assert.equal(tool.selectedQuality,'balanced')
  assert.equal(tool.jobOutput,card.name)
  tool.job.emit('close',0)
})

test('quantization resume selects a stored job and confirms its save mode',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  ui.stats.quantResume=[{id:'a'.repeat(32),name:'test',profile:'Q4_K_M',source:'models',status:'KL 2/32'},
    {id:'b'.repeat(32),name:'other',profile:'Q4_K_M',source:'models',status:'joint 5/60',replace:true}]
  ui.setTab(4)
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  tool.qIndex=0
  tool.input('',{upArrow:true})
  assert.equal(tool.qIndex,7)
  tool.input('',{return:true})
  tool.input('',{escape:true})
  assert.equal(calls.length,0)
  tool.input('',{rightArrow:true})
  tool.input('',{return:true})
  assert.equal(tool.confirming,'resume')
  for(const language of languages){
    ui.t=translator(language)
    const text=Screen({ui,columns:120,rows:30}).props.children
      .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
    assert.ok(text.includes(ui.t('qResumeReplace')))
  }
  tool.input('',{return:true})
  await new Promise(resolve=>setImmediate(resolve))
  assert.deepEqual(calls,[['--resume-replace','b'.repeat(32)]])
  assert.equal(tool.jobOutput,'other')
  tool.job.emit('close',0)
})

test('measurement menu defaults to reuse, cancels safely and resets only the chosen scan',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  ui.setTab(4)
  tool.qIndex=3
  tool.selectedQuality='high'
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  const press=key=>ui.input('',{[key]:true},()=>assert.fail('unexpected exit'))
  press('return')
  press('downArrow')
  for(const language of languages){
    ui.t=translator(language)
    for(const columns of [59,90]){
      const text=Screen({ui,columns,rows:15}).props.children
        .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
      for(const key of ['qReuse','qFresh','qFreshHint','qFreshScope','qSharedScan']){
        assert.ok(text.includes(ui.t(key)),language+' '+columns+' '+key)
      }
    }
  }
  press('escape')
  assert.deepEqual(calls,[])
  press('return')
  assert.equal(tool.measurement.fresh,false)
  press('return')
  await Promise.resolve()
  assert.deepEqual(calls,[['--measure-quality','high','output','GSQ','Trial-096']])
  tool.job.emit('close',0)
  assert.equal(tool.jobStatus,'qMeasured')
  assert.equal(tool.exportPrompt.proceed,false)
  press('return')
  assert.equal(calls.length,1)
  assert.equal(tool.qIndex,4)
  tool.qIndex=3
  press('return')
  press('rightArrow')
  press('return')
  await Promise.resolve()
  assert.deepEqual(calls[1],['--measure-quality','high','--fresh-measurements','output','GSQ','Trial-096'])
  tool.job.emit('close',130)
  press('return')
  assert.equal(tool.measurement.fresh,false)
  press('escape')
  press('downArrow')
  press('return')
  await Promise.resolve()
  assert.deepEqual(calls[2],['--quality','high','output','Q4_K_M','Trial-096-HQ'])
  tool.job.emit('close',0)
})

test('Ultra resume skips the compute warning only for a final save decision',async()=>{
  for(const save_only of [false,true]){
    const ui=session(), tool=ui.tools
    const saved={id:'d'.repeat(32),quality:'high_plus',gsq_percent:10,source:'output',profile:'Q4_K_M',
      name:'Test-Ultra',replace:false,status:'save decision',save_only}
    ui.stats.quantResume=[saved]
    tool.launchQuant=()=>launcher()
    await tool.resume(saved)
    if(!save_only){
      assert.ok(tool.exportPrompt?.start)
      assert.ok(!tool.job)
      await tool.answerExport(true)
    }
    assert.ok(tool.job)
    tool.job.emit('close',130)
  }
})

test('rejected GGUFs require an explicit answer in every locale, even on the log tab',async()=>{
  for(const terminal of [true,false]){
    const ui=session(), tool=ui.tools
    ui.setTab(2)
    tool.launchQuant=()=>launcher()
    tool.runQuant(['--quality','high','output','Q4_K_M','Test-HQ'],'Q4_K_M',null,null,false)
    const child=tool.job, id='e'.repeat(32)
    const message={id,stage:'block_joint',output:'Test-block_joint-HQ',kl:.3349695,matches:1169,positions:1344,terminal}
    const ask=()=>child.stdout.write('HERETIC-SAVE '+JSON.stringify(message)+'\n')
    ask()
    assert.equal(tool.exportPrompt.proceed,null)
    const key=(c='',k={})=>ui.input(c,k,()=>assert.fail('unexpected exit'))
    key('',{return:true})
    assert.equal(child.stdin.read(),null)
    for(const lang of languages){
      ui.t=translator(lang)
      for(const [columns,rows] of [[59,15],[90,21]]){
        const lines=Screen({ui,columns,rows}).props.children.map(r=>r.props.data.spans.map(s=>s.text).join(''))
        const text=lines.join('\n')
        for(const label of ['qSaveGate','qStageJoint','qReportSplit','qSaveAsk','qSaveProtect',
                            terminal?'qSaveNoFinal':'qSaveNoStage','qSaveGateKeys'])
          assert.ok(text.includes(ui.t(label)),lang+' '+columns+' '+label)
        assert.ok(text.includes('1169/1344') && text.includes('0.3349695'))
        const y=lines.findIndex(s=>s.includes(ui.t('qSaveYes')) && s.includes(ui.t('qSaveNo')))
        assert.ok(y>=0)
        for(const [label,expected] of [['qSaveYes','export'],['qSaveNo','later']]){
          const x=widthOf(lines[y].slice(0,lines[y].indexOf(ui.t(label))))+1
          assert.equal(exportActionAt(ui,columns,rows,x,y+1),expected)
        }
      }
    }
    key('',{leftArrow:true})
    key('',{return:true})
    assert.equal(child.stdin.read().toString(),'save-answer '+id+' yes\n')
    ask()
    key('N')
    assert.equal(child.stdin.read().toString(),'save-answer '+id+' no\n')
    ask()
    key('',{escape:true})
    assert.equal(child.stdin.read().toString(),'save-answer '+id+' later\n')
    child.emit('close',130)
    assert.equal(tool.exportPrompt,null)
    assert.equal(tool.jobStatus,'qSaveDeferred')
  }
})

async function completedScan(quality='high',profile='Q4_K_M',code=0){
  const ui=session(), tool=ui.tools, calls=[]
  ui.setTab(4)
  tool.format=profile
  tool.selectedQuality=quality
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  tool.qIndex=3
  tool.input('',{return:true})
  tool.input('',{downArrow:true})
  tool.input('',{return:true})
  await Promise.resolve()
  const first=quality==='fast'?[]:['--measure-quality',quality==='balanced'?'balanced':'high']
  assert.deepEqual(calls,[[...first,'--fresh-measurements','output','GSQ','Trial-096']])
  ui.setTab(2)
  tool.job.emit('close',code)
  return {ui,tool,calls}
}

test('quantization durations are estimates in all locales',()=>{
  for(const language of languages){
    const t=translator(language)
    for(const [mode,hours] of [['Fast',4],['Balance',11],['High',20]]){
      const estimate=t('q'+mode+'Time')
      assert.ok(estimate.startsWith(String(hours)) && estimate.endsWith('+'))
      assert.ok(t('q'+mode+'Warning').includes(estimate))
    }
  }
})

test('measurement popup lists only applicable steps and maps localized mouse targets',async()=>{
  for(const [quality,profile,step] of [
    ['fast','NVFP4','qNextFixed'],['fast','Q4_K_M','qNextFast'],
    ['balanced','Q4_K_M','qNextRco'],['high','Q4_K_M','qNextRco'],['high_plus','Q4_K_M','qNextRco']
  ]){
    const {ui,tool,calls}=await completedScan(quality,profile)
    for(const language of languages){
      ui.t=translator(language)
      for(const [columns,rows] of [[59,15],[59,22],[96,22],[154,43]]){
        const lines=Screen({ui,columns,rows}).props.children
          .map(line=>line.props.data.spans.map(s=>s.text).join(''))
        const text=lines.join('\n')
        for(const key of ['qMeasured','qContinue',step,'qNextSave','qNextKeys','qMode_'+quality,
                          {fast:step==='qNextFast'?'qFastWarning':'qTimeWarning',balanced:'qBalanceWarning',high:'qHighWarning',high_plus:'qUltraWarning'}[quality]]){
          assert.ok(text.includes(ui.t(key)),[language,quality,columns,key].join(' '))
        }
        assert.ok(text.includes(ui.t(columns>=79?'qStorageWarning':'qStorageShort')))
        assert.equal(text.includes(ui.t('qNextPlus')),quality==='high_plus')
        for(const key of ['qNextKl','qNextJoint'])assert.equal(text.includes(ui.t(key)),quality.startsWith('high'))
        assert.equal(text.includes(ui.t('qNextScale')),quality==='high')
        assert.equal(text.includes(ui.t('qNextPost24')),quality==='high_plus')
        assert.equal(text.includes(ui.t('qNextBalanced')),quality==='balanced')
        assert.ok(text.includes(tool.outputName()+'.gguf'))
        const y=lines.findIndex(s=>s.includes(ui.t('qLater')) && s.includes(ui.t('qExport')))
        assert.ok(y>=0)
        for(const [label,expected] of [['qExport','export'],['qLater','later']]){
          const x=widthOf(lines[y].slice(0,lines[y].indexOf(ui.t(label))))+1
          assert.equal(exportActionAt(ui,columns,rows,x,y+1),expected)
          assert.equal(exportActionAt(ui,columns,rows,x,y),null)
        }
      }
    }
    tool.answerExport(false)
    assert.equal(tool.exportPrompt,null)
    assert.equal(calls.length,1)
    assert.equal(ui.tab,2)
    assert.equal(tool.qIndex,4)
  }
})

test('continue from the log tab exports once using the measured source, without resetting it',async()=>{
  const {ui,tool,calls}=await completedScan()
  const key=k=>ui.input('',{[k]:true},()=>assert.fail('unexpected exit'))
  assert.equal(ui.tab,2)
  key('leftArrow')
  assert.ok(tool.exportPrompt.proceed)
  key('return')
  key('return')
  await Promise.resolve()
  assert.equal(tool.exportPrompt,null)
  assert.equal(ui.tab,4)
  assert.deepEqual(calls[1],['--quality','high','output','Q4_K_M','Trial-096-HQ'])
  assert.equal(calls.length,2)
  tool.job.emit('close',0)
  assert.equal(tool.jobStatus,'qDone')
  assert.equal(tool.exportPrompt,null)
})

test('continuing High Quality+ first requests the percentage before starting',async()=>{
  const {ui,tool,calls}=await completedScan('high_plus')
  tool.answerExport(true)
  assert.equal(tool.confirming,'plus')
  assert.equal(ui.tab,4)
  assert.equal(calls.length,1)
  ui.input('8',{})
  ui.input('',{return:true})
  assert.equal(tool.exportPrompt.percent,8)
  assert.equal(calls.length,1)
  await tool.answerExport(true)
  assert.deepEqual(calls[1],['--quality','high_plus','--gsq-percent','8','output','Q4_K_M','Trial-096-Ultra'])
  tool.job.emit('close',0)
  assert.equal(tool.exportPrompt,null)
})

test('failed and interrupted scans never offer export, Esc defers and stale settings cannot launch',async()=>{
  for(const code of [1,130,null]){
    const {tool}=await completedScan('high','Q4_K_M',code)
    assert.equal(tool.exportPrompt,null)
  }
  for(const action of ['escape','source','quality','busy','refresh','asyncRefresh']){
    const {ui,tool,calls}=await completedScan()
    if(action==='source')tool.sourcePath='models'
    if(action==='quality')tool.selectedQuality='fast'
    if(action==='busy')tool.server.loaded=true
    if(action==='refresh')tool.refresh=async()=>{tool.format='NVFP4'}
    if(action==='asyncRefresh')tool.refresh=async()=>{await Promise.resolve();tool.format='NVFP4'}
    if(action==='escape')ui.input('',{escape:true},()=>assert.fail('unexpected exit'))
    else await tool.answerExport(true)
    assert.equal(tool.exportPrompt,null)
    assert.equal(calls.length,1,action)
    assert.equal(tool.job,null)
    assert.equal(ui.notice,ui.t(action==='escape'?'qDeferred':action==='busy'?'qBusy':'qSelectionChanged'))
  }
})

test('a changed source invalidates the measurement choice, including during refresh',async()=>{
  const ui=session(), tool=ui.tools
  ui.setTab(4)
  tool.launchQuant=()=>assert.fail('unexpected job')
  tool.qIndex=3
  for(const during of [false,true]){
    tool.sourcePath='output'
    tool.input('',{return:true})
    tool.input('',{downArrow:true})
    if(during)tool.refresh=async()=>{tool.sourcePath='models'}
    else tool.sourcePath='models'
    tool.input('',{return:true})
    await Promise.resolve()
    assert.equal(tool.confirming,'')
    assert.equal(tool.job,null)
    assert.equal(ui.notice,ui.t('qMissing'))
    ui.notice=''
  }
})

test('fresh GGUF remeasurement waits for the existing save approval',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  const file=Object.assign(ui.stats.ggufs[0],{folder:'quantization/Q4/Model.gguf',receipt:'receipt'})
  ui.setTab(4)
  tool.sourcePath=file.folder
  tool.selectedQuality='high'
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  for(const cancel of [true,false]){
    tool.qIndex=3
    tool.input('',{return:true})
    tool.input('',{downArrow:true})
    tool.input('',{return:true})
    assert.equal(tool.confirming,'repair')
    assert.equal(tool.approval.fresh,true)
    assert.equal(calls.length,0)
    if(cancel)tool.input('',{escape:true})
    else tool.input('s',{})
  }
  await Promise.resolve()
  assert.deepEqual(calls[0].slice(0,6),['--quality','high','--fresh-measurements','--save-separate',file.id,file.receipt])
  tool.job.emit('close',0)
})

test('High Quality+ offers an explicit 1–100% choice before launching the worker',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  ui.setTab(4)
  tool.selectedQuality='high_plus'
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  tool.qIndex=4
  const press=k=>ui.input('',{[k]:true},()=>assert.fail('unexpected exit'))
  press('return')
  assert.equal(tool.confirming,'plus')
  press('leftArrow')
  assert.deepEqual(tool.plusPlan,{percent:1,tokens:4096000,steps:1000,windows:4000})
  for(let p=1;p<=100;p++){
    assert.equal(tool.plusPlan.percent,p)
    const tokens=Math.max(4096000,Math.round(335544320*p/100))
    assert.equal(tool.plusPlan.tokens,tokens)
    assert.equal(tool.plusPlan.windows,Math.ceil(tokens/1024))
    assert.equal(tool.plusPlan.steps,Math.ceil(tokens/4096))
    assert.equal(tool.plusPlan.windows,Math.ceil(tokens/1024))
    press('rightArrow')
  }
  assert.deepEqual(tool.plusPlan,{percent:100,tokens:335544320,steps:81920,windows:327680})
  for(const language of languages){
    ui.t=translator(language)
    const screen=Screen({ui,columns:124,rows:32}).props.children
      .map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
    for(const part of ['335,544,320','327,680','81,920','FineWeb-Edu',ui.t('qPlusTitle')])assert.ok(screen.includes(part),part)
  }
  press('escape')
  assert.equal(calls.length,0)
  press('return')
  ui.input('101',{})
  press('return')
  assert.equal(tool.confirming,'plus')
  press('backspace')
  assert.equal(tool.plusPlan.percent,10)
  press('return')
  assert.equal(calls.length,0)
  press('leftArrow')
  press('return')
  await Promise.resolve()
  assert.deepEqual(calls[0],['--quality','high_plus','--gsq-percent','10','output','Q4_K_M','Trial-096-Ultra'])
  tool.job.emit('close',0)
  await tool.quant(true)
  assert.deepEqual(calls[1],['--measure-quality','high','output','GSQ','Trial-096'])
  tool.job.emit('close',0)
  tool.input('',{escape:true})
  ui.stats.quantResume=[{id:'a'.repeat(32),source:'models',name:'A',profile:'Q4_K_M',quality:'high_plus',gsq_percent:37}]
  await tool.resume(tool.checkpoint)
  assert.equal(tool.exportPrompt.percent,37)
  assert.equal(calls.length,2)
  await tool.answerExport(true)
  assert.equal(tool.plusPercent,37)
  assert.equal(tool.quality,'high_plus')
  assert.deepEqual(calls[2],['--resume',tool.checkpoint.id])
  tool.job.emit('close',0)
})

test('High Quality+ preserves explicit repair approval after percentage entry',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  const file=Object.assign(ui.stats.ggufs[0],{folder:'quantization/Q4/Model.gguf',receipt:'receipt'})
  ui.setTab(4)
  tool.selectedQuality='high_plus'
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  file.name='Model-Balance'
  tool.confirmRepair(file,5.12,true)
  assert.equal(tool.confirming,'plus')
  tool.input('7',{})
  tool.input('',{return:true})
  assert.equal(tool.confirming,'repair')
  assert.equal(calls.length,0)
  tool.input('s',{})
  assert.equal(calls.length,0)
  await tool.answerExport(true)
  assert.deepEqual(calls[0].slice(0,-1),['--quality','high_plus','--gsq-percent','7','--fresh-measurements','--bpw','5.12','--save-separate',file.id,file.receipt])
  assert.equal(calls[0].at(-1),'Model-Rffffffff-5.12bpw-Ultra')
  assert.equal(calls[0].at(-1),tool.approval.output)
  tool.job.emit('close',0)
})

test('Ultra disk and duration warning fits the smallest UI, defaults to cancel and blocks stale launches',async()=>{
  const ui=session(), tool=ui.tools
  ui.setTab(4)
  tool.selectedQuality='high_plus'
  tool.launchQuant=()=>assert.fail('must not launch')
  await tool.quant(false,null,null,false,100)
  assert.equal(tool.exportPrompt.proceed,false)
  for(const language of languages){
    ui.t=translator(language)
    for(const [columns,rows] of [[59,15],[120,33]]){
      const lines=Screen({ui,columns,rows}).props.children.map(line=>line.props.data.spans.map(s=>s.text).join(''))
      const text=lines.join('\n')
      for(const key of ['qUltraTitle','qUltraDisk','qUltraTime','qUltraDays','qUltraData','qUltraKeys'])
        assert.ok(text.includes(ui.t(key)),language+' '+key+' '+text)
      assert.match(text,/400GB/)
      assert.match(text,/100%/)
      const y=lines.findIndex(s=>s.includes(ui.t('qUltraCancel')) && s.includes(ui.t('qUltraConfirm')))
      assert.ok(y>=0)
      for(const [key,action] of [['qUltraConfirm','export'],['qUltraCancel','later']]){
        const x=widthOf(lines[y].slice(0,lines[y].indexOf(ui.t(key))))+1
        assert.equal(exportActionAt(ui,columns,rows,x,y+1),action)
      }
    }
  }
  tool.input('',{return:true})
  assert.equal(tool.exportPrompt,null)
  await tool.quant(false,null,null,false,50)
  tool.input('',{escape:true})
  assert.equal(tool.exportPrompt,null)
  await tool.quant(false,null,null,false,50)
  tool.filename='changed'
  await tool.answerExport(true)
  assert.equal(ui.notice,ui.t('qSelectionChanged'))
})

test('active downloads remain visible while other log lines arrive and clear on exit',async()=>{
  const ui=session(), tool=ui.tools
  ui.setTab(4)
  tool.launchQuant=()=>launcher()
  await tool.quant(false)
  const stdout=tool.job.stdout
  stdout.write('GSQ-DOWNLOAD + FineWeb-Edu\nGSQ-DOWNLOAD + Python\nStatus\n')
  for(const language of languages){
    ui.t=translator(language)
    const text=Screen({ui,columns:80,rows:20}).props.children.map(line=>line.props.data.spans.map(s=>s.text).join('')).join('\n')
    assert.ok(text.includes(ui.t('qDownloading')) && text.includes('FineWeb-Edu'))
  }
  stdout.write('GSQ-DOWNLOAD - FineWeb-Edu\n')
  assert.equal(tool.downloadStatus,ui.t('qDownloading')+'  ·  Python')
  tool.job.emit('close',1)
  assert.equal(tool.downloadStatus,'')
})

test('low export space selects a folder for the entire bundle, distinct from checkpoint backup',async()=>{
  const ui=session(), tool=ui.tools
  ui.stats.sources[0].qwenNvfp4=true
  tool.format='NVFP4'
  ui.setTab(4)
  tool.launchQuant=()=>launcher()
  await tool.quant(false)
  const job=tool.job, replies=[]
  job.stdin.on('data',line=>replies.push(String(line)))
  const request={kind:'output',bytes:90.3125*2**30,free:15.875*2**30,drive:'D:\\',profile:'NVFP4'}
  const ask=(error='')=>job.stdout.write('HERETIC-DISK-PATH '+JSON.stringify({...request,error})+'\n')
  const screen=(columns=59,rows=15)=>Screen({ui,columns,rows}).props.children
    .map(row=>row.props.data.spans.map(s=>s.text).join(''))
  ask()
  for(const language of languages){
    ui.t=translator(language)
    const lines=screen(), text=lines.join('\n')
    for(const key of ['qDiskChoose','qDiskUse','qDiskSeparate','qDiskSize','qDiskFree','qDiskPath','qDiskChooseKeys'])
      assert.ok(text.includes(ui.t(key)),language+' '+key)
    for(const key of ['qNoSpace','qDiskStep','qDiskLast'])assert.ok(!text.includes(ui.t(key)))
    assert.ok(text.includes('90.32 GiB') && text.includes('15.87 GiB'))
    assert.ok(text.includes('NVFP4') && text.includes('D:\\'))
    const y=lines.findIndex(s=>s.includes(ui.t('qUltraConfirm')) && s.includes(ui.t('qUltraCancel')))
    assert.ok(y>=0)
    for(const [key,action] of [['qUltraConfirm','export'],['qUltraCancel','later']]){
      const x=widthOf(lines[y].slice(0,lines[y].indexOf(ui.t(key))))+1
      assert.equal(exportActionAt(ui,59,15,x,y+1),action)
    }
  }
  ui.input('relative\\folder',{})
  ui.input('',{return:true})
  assert.ok(screen().join('\n').includes(ui.t('qDiskAbsolute')))
  assert.equal(replies.length,0)
  const path='M:\\모델 보관\\테스트'
  ui.input('"'+path+'"\r\n',{})
  ui.input('',{return:true})
  assert.equal(replies[0],'checkpoint '+JSON.stringify(path)+'\n')
  for(const [error,key] of Object.entries({drive:'qDiskDrive',space:'qDiskSpace',write:'qDiskWrite',
        exists:'qDiskExists',absolute:'qDiskAbsolute',path:'qDiskFolderError'})){
    ask(error)
    assert.ok(screen().join('\n').includes(ui.t(key)),key)
    assert.equal(tool.exportPrompt.draft,path)
    tool.input(path,{})
    tool.answerExport(true)
    assert.equal(replies.at(-1),replies[0])
  }
  job.stdout.write('HERETIC-OUTPUT-PATH '+JSON.stringify(path)+'\n')
  assert.equal(tool.jobDirectory,path)
  assert.ok(!tool.exportPrompt)
  for(const [w,h] of [[80,20],[125,40]])assert.ok(screen(w,h).join('\n').includes(path))
  job.emit('close',0)
  await tool.quant(false)
  assert.equal(tool.jobDirectory,'')
  tool.job.stdin.on('data',line=>replies.push(String(line)))
  tool.job.stdout.write('HERETIC-DISK-PATH '+JSON.stringify(request)+'\n')
  ui.input('',{escape:true})
  assert.equal(replies.at(-1),'checkpoint null\n')
  tool.job.emit('close',130)
  assert.equal(ui.notice,ui.t('qStop'))
})

test('a redirected output folder survives resume and is visible in the serving list',async()=>{
  const ui=session(), tool=ui.tools, calls=[]
  ui.setTab(4)
  tool.launchQuant=args=>{calls.push(args);return launcher()}
  const card={id:'d'.repeat(32),name:'Trial-062-NVFP4-W4A16',profile:'NVFP4',nvfp4_mode:'W4A16',
    source:'models',quality:'fast',status:'encoding',output_dir:'X:\\모델 보관'}
  ui.stats.quantResume=[card]
  const screen=()=>Screen({ui,columns:120,rows:30}).props.children
    .map(row=>row.props.data.spans.map(s=>s.text).join('')).join('\n')
  tool.qIndex=7
  assert.ok(screen().includes('X:'))
  tool.input('',{return:true})
  assert.ok(screen().includes(card.output_dir))
  tool.input('',{return:true})
  await Promise.resolve()
  assert.deepEqual(calls,[['--resume',card.id]])
  assert.ok(screen().includes(card.output_dir))
  tool.job.emit('close',0)
  await tool.resume({...card,output_dir:'F:\\models'})
  assert.equal(calls.length,1)
  ui.setTab(5)
  const file=ui.stats.ggufs[0]
  file.folder=card.output_dir+'\\model.gguf'
  tool.fileId=file.id
  assert.ok(screen().includes(card.output_dir))
})

test('low disk path supports localized prompts, Korean input, retry and cancellation',async()=>{
  const ui=session(), tool=ui.tools
  ui.setTab(4)
  tool.launchQuant=()=>launcher()
  await tool.quant(false)
  const job=tool.job, replies=[]
  job.stdin.on('data',line=>replies.push(String(line)))
  job.stdout.write('HERETIC-DISK-LOW D:\\\n')
  const request={kind:'step',bytes:5*2**30,drive:'D:\\',error:''}
  const ask=()=>job.stdout.write('HERETIC-DISK-PATH '+JSON.stringify(request)+'\n')
  ask()
  for(const language of languages){
    ui.t=translator(language)
    const lines=Screen({ui,columns:59,rows:15}).props.children.map(line=>line.props.data.spans.map(s=>s.text).join(''))
    for(const key of ['qNoSpace','qDiskStep','qDiskSize','qDiskPath','qDiskSave','qDiskKeys'])
      assert.ok(lines.join('\n').includes(ui.t(key)),language+' '+key)
    assert.ok(lines.join('\n').includes('6.00 GiB'))
    const y=lines.findIndex(s=>s.includes(ui.t('qDiskSave')) && s.includes(ui.t('qUltraCancel')))
    assert.ok(y>=0)
    const x=widthOf(lines[y].slice(0,lines[y].indexOf(ui.t('qDiskSave'))))+1
    assert.equal(exportActionAt(ui,59,15,x,y+1),'export')
  }
  ui.input('',{return:true})
  assert.equal(replies.length,0)
  const path='M:\\테스트 경로\\저장'
  ui.input(path,{})
  ui.input('',{return:true})
  assert.deepEqual(replies,['checkpoint '+JSON.stringify(path)+'\n'])
  request.error='space'
  ask()
  assert.equal(tool.exportPrompt.error,'space')
  ui.input('',{escape:true})
  assert.equal(replies[1],'checkpoint null\n')
  job.emit('close',75)
  assert.equal(tool.jobStatus,'qNoSpace')
  assert.equal(tool.exportPrompt,null)
  ui.send=data=>replies.push(data)
  ui.event({event:'disk_path',...request,kind:'last'})
  ui.input(path,{})
  ui.input('',{return:true})
  assert.deepEqual(replies.at(-1),{checkpoint:path})
})
