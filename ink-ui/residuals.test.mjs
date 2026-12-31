// SPDX-License-Identifier: AGPL-3.0-or-later
import test from 'node:test'
import assert from 'node:assert/strict'
import {EventEmitter} from 'node:events'
import {PassThrough} from 'node:stream'
import {Session} from './session.mjs'
import {Screen} from './view.mjs'
import {languages,translator} from './i18n.mjs'

const render=(ui,columns=115,rows=45)=>Screen({ui,columns,rows}).props.children
  .map(line=>line.props.data.spans.map(part=>part.text).join('')).join('\n')
const child=()=>Object.assign(new EventEmitter(),{stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough()})
function local(){
  const ui=new Session()
  ui.ready=true
  ui.stats={modelLabel:'Qwen4 35B A3B',sources:[{qwenNvfp4:true,folder:'models',name:'Qwen4',layers:40},
    {qwenNvfp4:true,folder:'output/saved',name:'Trial',layers:40}]}
  ui.study={scores:[[1,'2/314',.05]],details:{},precision:'BF16',layer_model:'a'.repeat(64),run_id:'c'.repeat(32),
    references:[{trial:102,title:'Oathburn 2.2.0rc2 · ARA #33',exportHash:'b'.repeat(64),localARA:true,notes:['16–38','rank 50']}]}
  return ui
}

test('overview 0, diagnostics 1, history 2 and both Qwen4 conditions',()=>{
  const ui=local()
  ui.input('0',{})
  assert.equal(ui.tab,0)
  ui.input('',{tab:true})
  for(const lang of languages){
    ui.t=translator(lang)
    assert.ok(render(ui).includes(ui.t('analysis')))
    assert.ok(render(ui,59,15).includes('ARA'))
  }
  ui.input('',{tab:true})
  assert.equal(ui.tab,1)
  ui.input('1',{})
  ui.input('',{rightArrow:true})
  ui.input('p',{})
  const proc=child()
  ui.residuals.run((_python,args,opts)=>{
    assert.deepEqual(args.slice(-3),['--source','output/saved','--pairs'])
    assert.equal(opts.env.HF_HUB_OFFLINE,'1')
    return proc
  })
  const m={delta:1,variance:.8,pca:[Array(256).fill(0),Array(256).fill(0)],experts:[Array(256).fill(1),Array(256).fill(1)]}
  for(let layer=0;layer<2;layer++){
    const row={layer,attention:'linear_attention',groups:{'ko OFF':m,'ko ON':m},comparisons:{'ko OFF / ko ON':.3}}
    proc.stdout.write(JSON.stringify({event:'layer',row,samples:2,total:2})+'\n')
  }
  assert.ok(render(ui).includes('PCA'))
  ui.input('',{upArrow:true})
  assert.equal(ui.residuals.cursor,0)
  ui.input('m',{})
  assert.equal(ui.residuals.mode,1)
  assert.ok(render(ui).includes('ko ON  ·  2 × 2'))
  proc.stdout.write('{"event":"done","file":"analysis/ok.json"}\n')
  proc.emit('close',0)
  assert.ok(render(ui).includes('ok.json'))
})

test('unscored #102 defaults to a local adapter and separately confirms merged BF16',()=>{
  for(const kind of ['adapter','merged']){
    const ui=local(),proc=child()
    const enter=()=>ui.input('',{return:true})
    ui.input('2',{})
    let calls=0
    ui.startTrialSave=p=>Session.prototype.startTrialSave.call(ui,p,(_python,args)=>{
      calls++
      assert.equal(args[args.indexOf('--reference-sha256')+1],'b'.repeat(64))
      assert.equal(args[args.indexOf('--kind')+1],kind)
      assert.equal(args[args.indexOf('--trial')+1],'102')
      return proc
    })
    enter()
    assert.equal(ui.trialSave.merged,false)
    assert.equal(calls,0)
    for(const lang of languages){
      ui.t=translator(lang)
      assert.ok(render(ui,59,15).includes('#102'))
    }
    if(kind==='merged')ui.input('',{downArrow:true})
    enter()
    assert.equal(calls,1)
    proc.stdout.write('{"event":"calibrate","percent":42}\n')
    assert.ok(render(ui).includes('42%'))
    proc.stdout.write('{"event":"done","folder":"Trial-102-test"}\n')
    proc.emit('close',0)
    assert.ok(render(ui).includes('Trial-102-test'))
  }
})
