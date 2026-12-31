// SPDX-License-Identifier: AGPL-3.0-or-later
import {createElement as h, useEffect, useReducer, useState} from 'react'
import {render, useApp, useInput, usePaste, useWindowSize} from 'ink'
import {Session} from './session.mjs'
import {FPS} from './instruments.mjs'
import {Screen, tabAt, exportActionAt} from './view.mjs'
import {watchMouse} from './mouse.mjs'
import {readLanguage, translator} from './i18n.mjs'

function App() {
  const [ui] = useState(()=>new Session())
  const [,refresh] = useReducer(n=>n+1,0)
  const {exit} = useApp()
  const {columns,rows} = useWindowSize()
  useEffect(()=>{
    ui.start(process.argv[2])
    // Throttle native log bursts independently of the interactive key path.
    const tick=setInterval(()=>{
      if (ui.dirty) {ui.dirty=false; refresh()}
    },200)
    // Ink's key object currently omits function keys.
    function functionKeys(bytes) {
      if(ui.tab===6 && ui.bank.locked)return
      const seq=String(bytes)
      if (/^\x1b(?:OS|\[14~|\[\[D|\[S)$/.test(seq) && !ui.trialSave && !ui.tools.exportPrompt && !ui.editing && !ui.tools.editing) {
        ui.telemetry.mode=(ui.telemetry.mode+1)%3
        refresh()
      }
      if (/^\x1b(?:OQ|\[12~|\[\[B|\[Q)$/.test(seq)) ui.input('',{filterLog:true},exit)
      if (/^\x1b(?:OR|\[13~|\[\[C|\[R)$/.test(seq)) ui.input('',{expandLog:true},exit)
    }
    process.stdin.on('data',functionKeys)
    const stopMouse=watchMouse((x,y)=>{
      if(ui.tab===6 && ui.bank.locked)return
      if ((ui.stopping && !ui.tools.exportPrompt?.disk) || ui.closing) return
      if(ui.tools.exportPrompt){
        const action=exportActionAt(ui,process.stdout.columns,process.stdout.rows,x,y)
        if(action){ui.tools.answerExport(action==='export'); refresh()}
        return
      }
      if(ui.trialSave)return
      const tab=tabAt(ui,process.stdout.columns,process.stdout.rows,x,y)
      if (tab<0 || tab===ui.tab) return
      ui.notice=''
      ui.setTab(tab)
      refresh()
    },direction=>{
      if(ui.tab===6 && !ui.tools.exportPrompt){ui.bank.move(direction*ui.bank.columns);refresh();return}
      if (ui.tools.exportPrompt || ui.tab!==1 || ui.stopping) return
      ui.scrollHistory(direction*3)
      refresh()
    })
    return ()=>{
      stopMouse()
      process.stdin.off('data',functionKeys)
      clearInterval(tick)
      ui.close()
    }
  },[ui])
  useInput((input,key)=>{
    if(key.eventType==='release') return
    ui.input(input,key,exit)
    refresh()
  })
  usePaste(text=>{
    if(ui.tab===6 && ui.bank.locked){ui.bank.paste(text);refresh();return}
    if(ui.tools.exportPrompt?.disk){ui.tools.input(text,{});refresh();return}
    if(ui.tools.exportPrompt || ui.trialSave)return
    if (ui.tab===4 && ui.tools.editing) {ui.tools.input(text,{});refresh();return}
    if (ui.editing && !ui.tab) {ui.edit(text,{}); refresh()}
  })
  return h(Screen,{ui,columns,rows,animated:true})
}

if (!process.stdin.isTTY || !process.stdout.isTTY) {
  console.error(translator(readLanguage())('tty'))
  process.exitCode=1
} else {
  const view=render(h(App),{
    // The plots own their 30 Hz clock. Allow an extra flush between frames
    // for input and status changes, avoiding a second 34 ms rate limiter.
    exitOnCtrlC:false, alternateScreen:true, incrementalRendering:true, maxFps:FPS*2,
    kittyKeyboard:{mode:'disabled'},
  })
  await view.waitUntilExit()
}
