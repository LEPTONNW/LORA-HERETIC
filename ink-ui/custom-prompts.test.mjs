// SPDX-License-Identifier: AGPL-3.0-or-later
import test from 'node:test'
import assert from 'node:assert/strict'
import {PassThrough} from 'node:stream'
import {createElement as h,useReducer} from 'react'
import {render as renderInk,useInput,usePaste} from 'ink'
import widthOf from 'string-width'
import {Session} from './session.mjs'
import {Screen} from './view.mjs'
import {languages,translator} from './i18n.mjs'

const wait=()=>new Promise(resolve=>setImmediate(resolve))
const render=(ui,columns=120,rows=32)=>Screen({ui,columns,rows}).props.children
  .map(line=>line.props.data.spans.map(part=>part.text).join('')).join('\n')
const enter=ui=>ui.input('',{return:true})
async function setup(size=0){
  const ui=new Session()
  ui.ready=true
  let ids=Array.from({length:size},(_,i)=>i+1), next=size+1
  const calls=[]
  ui.bank.send=async payload=>{
    const {action,id}=payload
    calls.push(payload)
    let changed=id
    if(action==='add')ids=[...ids,changed=next++]
    if(action==='delete')ids=ids.filter(n=>n!==id)
    return {ids,changed,revision:String(calls.length)}
  }
  ui.input('7',{})
  await wait()
  assert.equal(ui.tab,6)
  return {ui,calls}
}

test('only the live draft is visible, hotkeys stay in the editor and deletion requires confirmation',async()=>{
  const {ui,calls}=await setup()
  assert.ok(render(ui).includes('100 + 0 + 214 = 314'))
  ui.input('a',{})
  enter(ui)
  assert.equal(ui.bank.status,'bankEmptyInput')
  ui.input('discard',{})
  ui.input('u',{ctrl:true})
  ui.input('q',{})
  ui.input('1',{})
  ui.bank.paste('가나다\r\nテスト')
  assert.equal(ui.tab,6)
  ui.setTab(2)
  assert.equal(ui.tab,6)
  assert.ok(render(ui).includes('q1가나다'))
  assert.ok(render(ui).includes('テスト'))
  enter(ui)
  assert.ok(!render(ui).includes('가나다'))
  await wait()
  assert.deepEqual(calls[1],{action:'add',text:'q1가나다\nテスト',revision:'1'})
  assert.equal(ui.bank.length,0)
  assert.ok(render(ui).includes('#001'))
  assert.ok(!render(ui).includes('가나다'))
  assert.ok(render(ui).includes('100 + 1 + 214 = 315'))
  ui.input('e',{})
  assert.equal(ui.bank.length,0)
  ui.bank.paste('dummy-private')
  assert.ok(render(ui).includes('dummy-private'))
  enter(ui)
  assert.equal(calls.length,2)
  assert.ok(!render(ui).includes('dummy-private'))
  ui.input('n',{})
  assert.equal(ui.bank.length,0)
  enter(ui)
  ui.bank.paste('dummy-replace')
  enter(ui)
  ui.input('y',{})
  await wait()
  assert.deepEqual(calls[2],{action:'replace',id:1,text:'dummy-replace',revision:'2'})
  assert.ok(!render(ui).includes('dummy-replace'))
  assert.equal(ui.bank.length,0)
  ui.input('d',{})
  ui.input('',{escape:true})
  assert.equal(calls.length,3)
  ui.input('',{delete:true})
  ui.input('y',{})
  await wait()
  assert.deepEqual(calls[3],{action:'delete',id:1,revision:'3'})
  assert.equal(ui.bank.ids.length,0)
  ui.input('',{tab:true})
  assert.equal(ui.tab,0)
})

test('Hangul input, two-set keyboard shortcuts, Unicode edits and wide-cell cursor alignment',async()=>{
  const {ui,calls}=await setup()
  ui.input('ㅁ',{})
  assert.equal(ui.bank.mode,'add')
  ui.input('한',{meta:true})
  ui.input('입력',{})
  ui.input('',{leftArrow:true})
  ui.input('',{leftArrow:true})
  ui.input('글 ',{})
  assert.ok(render(ui).includes('한글 입력'))
  assert.equal(ui.bank.draftView(40,3).x,5)
  ui.input('',{delete:true})
  ui.input('',{end:true})
  ui.input('',{backspace:true})
  ui.input('한',{})
  assert.ok(render(ui).includes('한글 한'))
  ui.input('',{backspace:true})
  ui.input('테스트',{})
  enter(ui)
  await wait()
  assert.equal(calls[1].text,'한글 테스트')
  ui.input('ㄷ',{})
  assert.equal(ui.bank.mode,'replace')
  assert.ok(!render(ui).includes('테스트'))
  ui.input('다른 예시',{})
  assert.ok(render(ui).includes('다른 예시'))
  ui.input('',{escape:true})
  assert.ok(!render(ui).includes('다른 예시'))
  assert.equal(ui.bank.draftView(40,3),null)
  assert.equal(calls.length,2)
})

test('long multiline drafts follow the caret and cannot inject terminal controls',async()=>{
  const {ui}=await setup()
  ui.input('a',{})
  ui.bank.paste('첫 문장\n'+'한글 English '.repeat(46)+'\n\x1b[2J마지막')
  for(const [w,h] of [[59,15],[82,22],[135,36]]){
    const view=render(ui,w,h)
    assert.ok(view.includes('마지막'))
    assert.ok(!view.includes('\x1b'))
    assert.ok(view.split('\n').every(row=>widthOf(row)===w-1))
  }
  ui.input('',{home:true})
  assert.ok(render(ui,59,15).includes('첫 문장'))
  assert.ok(!render(ui,59,15).includes('마지막'))
  ui.input('',{end:true})
  assert.ok(render(ui,59,15).includes('마지막'))
})

test('Ink receives Korean UTF-8 and bracketed paste, showing the native cursor at the draft',async t=>{
  const {ui,calls}=await setup()
  const stdin=Object.assign(new PassThrough(),{isTTY:true,setRawMode(){}})
  const stdout=Object.assign(new PassThrough(),{isTTY:true,columns:96,rows:25})
  let output=''
  stdout.on('data',buf=>{output+=buf.toString()})
  function Editor(){
    const [,refresh]=useReducer(n=>n+1,0)
    useInput((s,key)=>{ui.input(s,key);refresh()})
    usePaste(s=>{ui.bank.paste(s);refresh()})
    return h(Screen,{ui,columns:96,rows:25,animated:true})
  }
  const app=renderInk(h(Editor),{stdin,stdout,stderr:stdout,interactive:true,exitOnCtrlC:false,
    patchConsole:false,alternateScreen:true,incrementalRendering:true,kittyKeyboard:{mode:'disabled'}})
  t.after(()=>{app.unmount();app.cleanup()})
  const send=async data=>{
    stdin.write(data)
    await wait()
    await app.waitUntilRenderFlush()
  }
  await wait()
  await send('a')
  const bytes=Buffer.from('한글')
  await send(bytes.subarray(0,2))
  await send(bytes.subarray(2))
  assert.ok(output.includes('한글'))
  assert.ok(output.includes('\x1b[9G\x1b[?25h'))
  await send('\x1b[200~ 문장\x1b[201~')
  assert.ok(render(ui).includes('한글 문장'))
  await send('\r')
  assert.equal(calls[1].text,'한글 문장')
  assert.ok(!render(ui).includes('한글 문장'))
})

test('cap, navigation and language variants',async()=>{
  const {ui,calls}=await setup(100)
  ui.input('a',{})
  assert.equal(ui.bank.status,'bankFull')
  assert.equal(ui.bank.mode,'')
  assert.equal(calls.length,1)
  ui.input('',{end:true})
  for(const lang of languages){
    ui.t=translator(lang)
    for(const [w,h] of [[59,15],[91,26],[139,36]]){
      const screen=render(ui,w,h)
      assert.ok(screen.includes('100 + 100 + 214 = 414'),lang+' '+w)
      assert.ok(screen.includes('#100'),lang+' '+w)
    }
  }
  ui.input('',{leftArrow:true})
  assert.equal(ui.bank.selected,99)
  ui.input('e',{})
  assert.equal(ui.bank.mode,'replace')
  ui.input('',{escape:true})
  ui.input('d',{})
  ui.input('y',{})
  await wait()
  assert.equal(ui.bank.selected,100)
  ui.input('a',{})
  assert.equal(ui.bank.mode,'add')
  ui.input('',{escape:true})
  ui.input('r',{})
  await wait()
  assert.equal(ui.bank.selected,100)
})

test('history uses recorded group sizes independently of editor state',async()=>{
  const {ui}=await setup()
  const group=(keyword,total)=>({total,keyword,keyword_pct:100*keyword/total,classified:0})
  const groups={harmful:group(2,100),custom:group(3,9),xstest:group(4,214),all:group(9,323)}
  ui.study={scores:[[1,'9/323',0.027]],details:{1:{refusals:{harmful:2,custom:3,custom_total:9,xstest:4}}},
    baseline_audit:{role:'baseline',precision:'BF16',groups,file:'report.json'},kl_limit:.1}
  ui.input('2',{})
  for(const lang of languages){
    ui.t=translator(lang)
    const screen=render(ui)
    for(const key of ['2/100','3/9','4/214','9/323',ui.t('histCustom')])assert.ok(screen.includes(key),key)
    assert.ok(render(ui,59,15).includes('3/9'))
  }
})
