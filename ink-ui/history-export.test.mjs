// SPDX-License-Identifier: AGPL-3.0-or-later
import test from 'node:test'
import assert from 'node:assert/strict'
import {EventEmitter} from 'node:events'
import {PassThrough} from 'node:stream'
import {Session} from './session.mjs'
import {Screen} from './view.mjs'
import {languages,translator} from './i18n.mjs'

function history(){
  const ui=new Session()
  ui.ready=true
  ui.stats={modelLabel:'Qwen4 35B A3B'}
  ui.study={scores:[[3,'9/314',.12],[22,'2/314',.05],[46,'8/314',.07]],details:{},
    precision:'BF16',layer_model:'a'.repeat(64),run_id:'c'.repeat(32),kl_limit:.10,staged:true}
  ui.input('2',{})
  return ui
}
const enter=ui=>ui.input('',{return:true})
const render=(ui,columns=100,rows=30)=>Screen({ui,columns,rows}).props.children
  .map(line=>line.props.data.spans.map(part=>part.text).join('')).join('\n')

test('select a filtered Trial while search runs, save the displayed ID, not its position',()=>{
  const ui=history()
  ui.worker={}
  ui.input('k',{})
  ui.input('',{upArrow:true})
  assert.ok(render(ui).includes('Enter '+ui.t('trialOutput')))
  enter(ui)
  assert.equal(ui.trialSave.trial,22)
  assert.equal(ui.trialSave.merged,false)
  ui.study.scores.push([49,'1/314',.04])
  ui.scrollHistory(3)
  ui.input('4',{})
  assert.equal(ui.tab,1)
  ui.input('',{downArrow:true})
  assert.equal(ui.trialSave.merged,true)
  for(const lang of languages){
    ui.t=translator(lang)
    const mini=render(ui,59,15)
    assert.ok(mini.includes(ui.t('trialMerged')))
    assert.ok(mini.includes('#22'))
    assert.ok(mini.includes('output'))
    assert.ok(mini.includes(ui.t('chooseKeys')))
  }
  const child=Object.assign(new EventEmitter(),{stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough()})
  let calls=0
  ui.startTrialSave=p=>Session.prototype.startTrialSave.call(ui,p,(python,args,opts)=>{
    calls++
    assert.ok(args.includes('heretic.history_export'))
    assert.equal(args[args.indexOf('--trial')+1],'22')
    assert.equal(args[args.indexOf('--kind')+1],'merged')
    assert.equal(opts.env.CUDA_VISIBLE_DEVICES,'-1')
    return child
  })
  enter(ui)
  enter(ui)
  assert.equal(calls,1)
  child.stdout.write('{"event":"weights","percent":56}\n')
  assert.ok(render(ui).includes('56%'))
  child.stdout.write('{"event":"done","folder":"Trial-022-BF16-Merged"}\n')
  child.emit('close',0)
  assert.ok(render(ui).includes('output\\Trial-022-BF16-Merged'))
  enter(ui)
  assert.equal(ui.trialSave,null)
  assert.equal(ui.historyRows[ui.historyIndex][0],22)
})

test('cancel, empty history, stale selection and failed saves are safe',()=>{
  const ui=history()
  enter(ui)
  ui.input('',{escape:true})
  assert.equal(ui.trialSave,null)
  assert.equal(ui.tab,1)
  enter(ui)
  ui.study.run_id='f'.repeat(32)
  enter(ui)
  assert.equal(ui.trialSave,null)
  assert.equal(ui.notice,ui.t('qSelectionChanged'))
  enter(ui)
  const child=Object.assign(new EventEmitter(),{stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough()})
  ui.startTrialSave(ui.trialSave,()=>child)
  child.stdout.write('{"event":"error","message":"Wrong weights"}\n')
  child.emit('close',1)
  assert.ok(render(ui).includes('Wrong weights'))
  enter(ui)
  ui.study.scores=[]
  enter(ui)
  assert.equal(ui.trialSave,null)
  assert.equal(ui.notice,ui.t('noResults'))
})
