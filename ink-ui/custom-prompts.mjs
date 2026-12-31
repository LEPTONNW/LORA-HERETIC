// SPDX-License-Identifier: AGPL-3.0-or-later
import {spawn} from 'node:child_process'
import widthOf from 'string-width'
import {panel,raised,soft,ink,gold,mint,blue,red,clamp,piece,sub,muted,title,chip,rule,fit,split,inset,meter} from './cells.mjs'

const limit=100
const graphemes=new Intl.Segmenter('ko',{granularity:'grapheme'})
// Two-set Korean keyboard equivalents, only for commands outside the editor.
const koreanKeys={'ㅁ':'a','ㄷ':'e','ㅇ':'d','ㄱ':'r','ㅛ':'y','ㅜ':'n'}
const errors={stale:'bankStale',file:'bankError',invalid:'bankEmptyInput',full:'bankFull',
  long:'bankLong',protection:'bankProtection',busy:'bankBusy'}
const label=id=>'#'+String(id).padStart(3,'0')

// Keep private text off the command line, log stream and shared Session fields.
function request(python,options,payload) {
  return new Promise(resolve=>{
    const proc=spawn(python,['-B','-m','heretic.custom_prompts'],{...options,stdio:['pipe','pipe','ignore']})
    let output=''
    const fail=()=>resolve({error:'file'})
    proc.once('error',fail)
    proc.stdin.on('error',fail)
    proc.stdout.setEncoding('utf8').on('data',chunk=>{if(output.length<8192)output+=chunk})
    proc.once('close',code=>{
      if(code!==0)return fail()
      try{resolve(JSON.parse(output))}catch{fail()}
    })
    proc.stdin.end(JSON.stringify(payload),'utf8')
  })
}

export class CustomPrompts {
  #draft=''
  #caret=0
  ids=[]
  revision=null
  focus=0
  columns=10
  page=100
  mode=''
  status=''
  busy=false
  constructor(ui,python,options){
    this.ui=ui
    this.send=payload=>request(python,options,payload)
  }
  get selected(){return this.ids[this.focus]}
  get editing(){return this.mode==='add'||this.mode==='replace'}
  get length(){return Array.from(this.#draft).length}
  get locked(){return !!this.mode || this.busy}
  cancel(){
    this.#draft=''
    this.#caret=0
    this.mode=''
    this.status=''
  }
  async refresh(){
    if(this.locked)return
    this.cancel()
    return this.submit('list')
  }
  async submit(action) {
    if(this.busy)return
    const id=this.selected
    const payload={action,revision:this.revision}
    if(action==='replace'||action==='delete')payload.id=id
    if(action==='add'||action==='replace')payload.text=this.#draft
    this.busy=true
    this.status=''
    try{
      const reply=await this.send(payload)
      if(reply?.error){
        this.status=errors[reply.error]||'bankError'
        if(['stale','file'].includes(reply.error)||action==='list'){
          this.cancel()
          this.revision=null
          this.ids=[]
          this.status=errors[reply.error]||'bankError'
        }
        return
      }
      if(!Array.isArray(reply.ids)||reply.ids.length>limit||typeof reply.revision!=='string'
         ||!reply.ids.every((n,i)=>Number.isSafeInteger(n)&&n>0&&(!i||n>reply.ids[i-1])))throw Error()
      this.cancel()
      this.ids=reply.ids
      this.revision=reply.revision
      const selected=this.ids.indexOf(reply.changed??id)
      this.focus=selected>=0?selected:clamp(this.focus,0,Math.max(0,this.ids.length-1))
      this.status=({add:'bankAdded',replace:'bankReplaced',delete:'bankDeleted'})[action]||''
      this.changed=reply.changed
    }catch{
      this.cancel()
      this.status='bankError'
      this.revision=null
      this.ids=[]
    }finally{
      this.busy=false
      this.ui.dirty=true
    }
  }
  move(delta){
    if(!this.locked)this.focus=clamp(this.focus+delta,0,Math.max(0,this.ids.length-1))
  }
  paste(value){
    if(this.busy||!this.editing)return
    const text=value.replace(/\r\n?/g,'\n')
    const next=this.#draft.slice(0,this.#caret)+text+this.#draft.slice(this.#caret)
    if(next.includes('\0')||Buffer.byteLength(next)>65536){this.status='bankLong';return}
    this.#draft=next
    this.#caret+=text.length
    this.status=''
  }
  #editKey(key){
    const at=this.#caret
    const parts=graphemes.segment(this.#draft)
    const prev=parts.containing(at-1)?.index??0
    const following=parts.containing(at)
    const next=following?following.index+following.segment.length:this.#draft.length
    if(key.home)this.#caret=0
    else if(key.end)this.#caret=this.#draft.length
    else if(key.leftArrow)this.#caret=prev
    else if(key.rightArrow)this.#caret=next
    else if(key.backspace){
      this.#draft=this.#draft.slice(0,prev)+this.#draft.slice(at)
      this.#caret=prev
    }else if(key.delete)this.#draft=this.#draft.slice(0,at)+this.#draft.slice(next)
    this.status=''
  }
  // Keep the current line in view. Indices are UTF-16 offsets, x is a terminal cell.
  draftView(width,height){
    if(!this.editing||this.busy)return null
    const rows=['']
    let x=0,caretX=0,caretY=0
    for(const {index,segment} of graphemes.segment(this.#draft)){
      // Prevent control sequences from pasted text reaching the terminal.
      const cell=segment==='\t'?'    ':segment.normalize('NFC').replace(/[\p{Cc}\p{Bidi_Control}\u2028\u2029]/gu,'�')
      const size=widthOf(cell)
      if(segment!=='\n' && x+size>width){rows.push('');x=0}
      if(index<=this.#caret){caretX=x;caretY=rows.length-1}
      if(segment==='\n'){rows.push('');x=0}
      else {rows[rows.length-1]+=cell;x+=size}
    }
    if(this.#caret===this.#draft.length){caretX=x;caretY=rows.length-1}
    const start=clamp(caretY-height+1,0,Math.max(0,rows.length-height))
    return {lines:rows.slice(start,start+height),x:caretX,y:caretY-start,start,total:rows.length}
  }
  input(value,key){
    if(this.busy)return true
    const c=(!this.editing && koreanKeys[value])||value.toLowerCase()
    if(this.mode){
      if(key.escape || (key.ctrl && c==='c')){this.cancel();return true}
      if(this.editing){
        if(key.return){
          if(!this.#draft.trim()){this.status='bankEmptyInput';return true}
          if(this.mode==='add')void this.submit('add')
          else {this.mode='confirm';this.status=''}
        }else if(key.backspace||key.delete||key.leftArrow||key.rightArrow||key.home||key.end){
          this.#editKey(key)
        }else if(key.ctrl && c==='u'){this.#draft='';this.#caret=0;this.status=''}
        else if(value&&!key.tab&&((!key.ctrl&&!key.meta)||/\p{Script=Hangul}/u.test(value)))this.paste(value)
      }else if(!key.ctrl && !key.meta){
        if(c==='y')void this.submit(this.mode==='confirm'?'replace':'delete')
        else if(c==='n')this.cancel()
      }
      return true
    }
    if(key.ctrl||key.meta||key.tab)return false
    if(c==='r'){void this.refresh();return true}
    if(this.revision===null)return false
    if(c==='a'||(key.return&&!this.ids.length)){
      if(this.ids.length>=limit){this.status='bankFull';return true}
      this.mode='add'
    }else if((key.return||c==='e')&&this.selected)this.mode='replace'
    else if((key.delete||c==='d')&&this.selected)this.mode='delete'
    else if(key.home)this.focus=0
    else if(key.end)this.focus=Math.max(0,this.ids.length-1)
    else if(key.pageUp||key.pageDown)this.move(key.pageUp?-this.page:this.page)
    else if(key.upArrow||key.downArrow)this.move(key.upArrow?-this.columns:this.columns)
    else if(key.leftArrow||key.rightArrow)this.move(key.leftArrow?-1:1)
    else return false
    this.status=''
    return true
  }
}

export function bankView(ui,w,space){
  const bank=ui.bank, t=ui.t, n=bank.ids.length, inner=w-4
  const lines=[]
  const line=(...spans)=>lines.push(inset(w,panel,...spans))
  const item=bank.selected?label(bank.selected):'—'
  const heading=bank.revision===null?'—':n+' / '+limit
  const hint=bank.busy?'bankBusy':bank.editing?'bankEditKeys':bank.mode?'bankConfirmKeys':'bankKeys'
  const status=bank.status && t(bank.status,bank.changed?label(bank.changed):'')
  const good=['bankAdded','bankReplaced','bankDeleted'].includes(bank.status)
  lines.push(inset(w,raised,split(inner,[chip('07',mint),'  ',title(t('bankTitle'))],title(heading,gold))))
  const sum=bank.revision===null?'—':'100 + '+n+' + 214 = '+(314+n)
  line(split(inner,[sub(t('bankNext')+'   '),title(sum,mint)],meter(Math.min(32,Math.floor(inner/4)),n/limit)))
  if(space>=13)line(muted('prompts/custom.parquet'),'   ',piece(t('bankPrivate'),blue))
  line(rule(inner))
  if(bank.busy){
    line(title(t('bankBusy'),gold))
  }else if(bank.editing){
    const draft=bank.draftView(inner-4,Math.max(1,space-lines.length-5))
    const range=draft.total>draft.lines.length?(draft.start+1)+'–'+(draft.start+draft.lines.length)+' / '+draft.total+'    ':''
    line(split(inner,title(bank.mode==='add'?t('bankAdd'):t('bankReplace',item),gold),sub(range+t('bankChars',bank.length))))
    for(const [i,text] of draft.lines.entries()){
      const row=inset(w,raised,title(i===draft.y?'› ':'  ',mint),piece(text,ink))
      if(i===draft.y)row.caretX=4+draft.x
      lines.push(row)
    }
    line(muted(t('bankPaste')))
  }else if(bank.mode){
    line(title(t(bank.mode==='delete'?'bankDelete':'bankOverwrite',item),red))
    line(sub(t('bankUndo')))
    line(chip(' Y ',gold),'  ',title(t('bankYes')),'      ',chip(' N ',soft),'  ',sub(t('bankNo')))
  }else{
    line(split(inner,[title(t('bankNumbers')),'  ',title(item,gold)],muted(t('bankNoRead'))))
    bank.columns=clamp(Math.floor(inner/8),1,10)
    bank.page=bank.columns*Math.max(1,space-lines.length-5)
    const start=Math.floor(bank.focus/bank.page)*bank.page
    const visible=bank.ids.slice(start,start+bank.page)
    if(!n)line(sub(t(bank.revision===null?'bankRetry':'bankFirst')))
    for(let i=0;i<visible.length;i+=bank.columns){
      line(visible.slice(i,i+bank.columns).map(id=>fit(Math.floor(inner/bank.columns),
        id===bank.selected?chip(label(id),mint):piece(' '+label(id),soft))))
    }
    if(n>bank.page)line(muted('PgUp / PgDn   '+(start+1)+'–'+(start+visible.length)+' / '+n))
    if(space-lines.length>=5)line(rule(inner))
    if(space-lines.length>=4)line(title('A ',mint),sub(t('bankAdd')),'    ',title('E ',gold),sub(t('bankEdit')),'    ',title('D ',red),sub(t('bankRemove')))
  }
  if(status)line(title(status,good?mint:red))
  if(n && lines.length<space)line(bank.mode?piece(t('bankResume'),gold):muted(t('bankResume')))
  return {body:lines,help:t(hint)}
}
