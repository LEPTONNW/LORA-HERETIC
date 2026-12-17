// SPDX-License-Identifier: AGPL-3.0-or-later
import widthOf from 'string-width'

const bg='#0D131F', panel='#151F30', raised='#203047', ink='#EDF3FC', soft='#A6B7CB',
      faint='#8094AD', line='#33455D', gold='#FFD274', mint='#54DFC2', violet='#B9AAFF',
      blue='#81BDFF', red='#FF918B', black='#101928'
const clamp = (v,min,max) => Math.max(min, Math.min(max,v))
const pad = n => ' '.repeat(Math.max(0,n))
const piece = (value, color=ink, bold=false, fill) => ({text:String(value), color, bold, fill})
const parts = (...args) => args.flat(Infinity).filter(x=>x!=null && x!==false).map(x=>typeof x==='object'?x:piece(x))
const size = a => a.reduce((n,s)=>n+widthOf(s.text),0)
const sub = t=>piece(t,soft)
const muted = t=>piece(t,faint)
const title = (t,c=ink)=>piece(t,c,true)
const chip = (t,c=gold)=>piece(' '+t+' ',black,true,c)
const rule = n=>piece('─'.repeat(Math.max(0,n)),line)
const time = n => {
  if (!Number.isFinite(n) || n<0) return '—'
  const sec = Math.floor(n)
  return [Math.floor(sec/3600), Math.floor(sec/60)%60, sec%60].map(x=>String(x).padStart(2,'0')).join(':')
}
function trim(text,n) {
  if (n<=0) return ''
  if (widthOf(text)<=n) return text
  if (widthOf(text.trimEnd())<=n) return text.trimEnd()+pad(n-widthOf(text.trimEnd()))
  let out='',w=0
  for (const c of text) {
    w+=widthOf(c)
    if (w>=n) break
    out+=c
  }
  return out+'…'
}
function fileTail(text,n) {
  if(widthOf(text)<=n)return text
  let suffix='', used=1
  for(const c of Array.from(text).reverse()){
    used+=widthOf(c)
    if(used>n)break
    suffix=c+suffix
  }
  return '…'+suffix
}
function fit(w, ...content) {
  let left = w
  const out=[]
  for (const part of parts(content)) {
    if (left<=0) break
    const text = trim(part.text,left)
    out.push({...part,text})
    left -= widthOf(text)
  }
  if (left>0) out.push(piece(pad(left)))
  return out
}
function split(w,left,right) {
  const r=parts(right)
  return [...fit(Math.max(0,w-size(r)),left),...r]
}
function row(w,fill,...data) {return {fill,spans:fit(w,...data)}}
function inset(w,fill,...data) {return row(w,fill,'  ',fit(w-4,...data),'  ')}
function meter(n,value,c=mint) {
  const marks = Math.round(n*clamp(value,0,1))
  return [piece('━'.repeat(marks),c),piece('━'.repeat(n-marks),line)]
}

export {bg,panel,raised,ink,soft,faint,line,gold,mint,violet,blue,red,black,clamp,pad,piece,parts,size,sub,muted,title,chip,rule,time,trim,fileTail,fit,split,row,inset,meter}
