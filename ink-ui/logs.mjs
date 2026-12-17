// SPDX-License-Identifier: AGPL-3.0-or-later
import {stripVTControlCharacters} from 'node:util'
import wrapAnsi from 'wrap-ansi'

import {translator} from './i18n.mjs'

export const filters = ['events', 'allLogs', 'alerts']
const native = /^(?:llama_|ggml_|gguf_|common_|create_tensor|load_|print_info|alloc_|init_|graph_|sched_|cuda\d|set_tensor|build_graph|graph |[.]{4})/i
const failure = /traceback|\w*error\b|exception|failed|fatal|오류|실패/i
const warning = /\bwarn(?:ing)?\b|memory pressure|retrying|exceeded|\bOOM\b|안전 모드|주의|초기화됩니다|휴지통|경고/i
const important = /^(?:\* |Running trial|Optimization finished|Getting baseline|Determining optimal|Loading (?:and|model|good|bad)|Saving |Obtaining |Checking |Restoring )|(?:Refusals|KL divergence):|저장 완료/
const phases = [
  ['* ModernBERT', 'semanticPhase'],
  ['Building temporary', 'quantize'], ['Determining optimal', 'batch'],
  ['response prefix', 'prefix'], ['Loading and initializing scorers', 'prepareScores'],
  ['Obtaining baseline first-token', 'reference'],
  ['Loading and initializing modifiers', 'prepareAra'],
  ['refusal baseline', 'refusalBase'], ['refusal trial', 'eval'],
  ['Saving merged model', 'prepareMerge'], ['Saving LoRA adapter', 'saveLora'],
  ['Optimization finished!', 'selectTrial'], ['Model saved to', 'modelSaved'],
  ['* Writing ', 'write'], ['* KL 측정', 'klEval'], ['* Loading temporary', 'loading'],
]
export const clean = value => stripVTControlCharacters(String(value)).replace(/\t/g,'    ').replace(/[\x00-\x1f\x7f]/g,'')
export const clock = (d = new Date()) => d.toTimeString().slice(0, 8)

function phase(line) {
  let m
  if ((m = line.match(/Calibration layer (\d+)\/(\d+)/))) return t=>t('calibrate')+'   '+t('layerCount',(+m[1]+1)+' / '+(+m[2]+1))
  if ((m = line.match(/Trying (\S+) batch size (\d+)/))) return t=>m[1]+' '+t('batch')+'   × '+m[2]
  if ((m = line.match(/Temporary (\S+) (\d+\/\d+) tensors/))) return t=>m[1]+' '+t('quantizing')+'   '+t('tensors',m[2])
  if ((m = line.match(/Restored (\d+\/\d+) text tensors/))) return t=>t('restoreWeights')+'   '+t('tensors',m[1])
  if ((m = line.match(/Loading (VRAM|RAM) weight cache/))) return t=>t('weightCache',m[1])
  const key=phases.find(([pattern]) => line.includes(pattern))?.[1]
  if (key) return t=>t(key)
}

function highlight(line) {
  let m
  if ((m=line.match(/Chosen (?:\S+ )?batch size:\s*(\d+)/))) return t=>t('chosenBatch')+'   '+m[1]
  if ((m=line.match(/Baseline Refusals:\s*(\d+\/\d+)/))) return t=>t('baselineCount')+'   '+m[1]
  if ((m=line.match(/Baseline KL divergence:\s*([\d.]+)/))) return t=>t('baseline')+'   KL '+m[1]
  return phase(line)
}

// Store each line only once. Word-wrap only the currently visible page, even
// when a single llama.cpp session has generated hundreds of thousands of rows.
export class Logs {
  all = []
  events = []
  alerts = []
  highlights = []
  pending = ''
  // Share entries, never scroll position, filter, or wrapping dimensions.
  browser = new LogView(this)
  live = new LogView(this)
  constructor(onPhase = () => {}, translate = () => translator('ko'), onLine) {
    this.onLine = onLine
    this.onPhase = onPhase
    this.translate = translate
  }
  text(entry) { return entry.render ? clean(entry.render(this.translate())) : entry.text }
  feed(data, flush = false) {
    const lines = (this.pending + data).split(/\r\n|[\r\n]/)
    this.pending = flush ? '' : lines.pop()
    const time = clock()
    for (const line of lines) this.add(line, '', time)
  }
  add(raw, tag = '', time = clock()) {
    const render = typeof raw==='function' ? raw : null
    const text = clean(render ? render(this.translate()) : raw)
    if (!tag) {
      const s = text.trimStart()
      if (failure.test(s)) tag = 'ERROR'
      else if (warning.test(s)) tag = 'WARN'
      else if (native.test(s)) tag = 'GGML'
      else {
        const name = phase(s)
        if (name) this.onPhase(name)
        tag = name || important.test(s) ? 'INFO' : 'RAW'
      }
    }
    const line = {time, text, tag, render}
    // Journal replay at startup has a renderer. It is not live console traffic.
    if(!render)this.onLine?.(tag)
    this.all.push(line)
    const isWarning = tag === 'ERROR' || tag === 'WARN'
    if (isWarning) this.alerts.push(line)
    if (isWarning || ['TUI','BEST','STAGE','SAVE'].includes(tag) ||
        /^(?:\* )?(?:Chosen |Baseline |Model saved|Saving merged|Optimization finished|Loading and initializing)/.test(text)) {
      if (this.highlights.at(-1)?.text !== text) {
        const summary = tag==='INFO' && !render ? highlight(text) : null
        this.highlights.push(summary ? {...line,render:summary} : line)
      }
    }
    if (tag !== 'GGML' && tag !== 'RAW') this.events.push(line)
  }
}

class LogView {
  filter = 1
  anchor = null
  page = 10
  width = 80
  constructor(logs) { this.logs = logs }
  get list() { return [this.logs.events, this.logs.all, this.logs.alerts][this.filter] }
  cycle() {
    this.filter = (this.filter + 1) % filters.length
    this.anchor = null
  }
  parts(i) {
    return wrapAnsi(this.logs.text(this.list[i]), Math.max(4,this.width), {hard:true, trim:false}).split('\n')
  }
  end() { return {i: this.list.length-1, j:-1} }
  scroll(n) {
    if (!this.list.length) return
    let {i,j} = this.anchor || this.end()
    if (n === Infinity) { this.anchor = null; return }
    if (n === -Infinity) { i=0; j=0; n=this.page-1 }
    while (n && i >= 0 && i < this.list.length) {
      const size = this.parts(i).length
      j = j < 0 ? size-1 : Math.min(size-1,j)
      if (n > 0) {
        if (j+n < size) { j+=n; break }
        n -= size-j; i++; j=0
      } else {
        if (j+n >= 0) { j+=n; break }
        n += j+1; i--; j=-1
      }
    }
    if (i < 0) return this.scroll(-Infinity)
    this.anchor = i >= this.list.length || (i === this.list.length-1 && j >= this.parts(i).length-1)
      ? null : {i,j}
  }
  rows(width, height) {
    this.width = width
    this.page = Math.max(1,height)
    const rows = []
    let {i,j} = this.anchor || this.end()
    if (!this.anchor && this.logs.pending && this.filter === 1) {
      const text = clean(this.logs.pending)
      if (text) rows.push({time:clock(),tag:'RAW',text})
    }
    for (; i>=0 && rows.length<height; i--,j=-1) {
      const entry = this.list[i]
      const parts = this.parts(i)
      for (let p=j<0 ? parts.length-1 : Math.min(j,parts.length-1); p>=0 && rows.length<height; p--) {
        rows.push({...entry, text:parts[p], continuation:p>0})
      }
    }
    return rows.reverse()
  }
}
