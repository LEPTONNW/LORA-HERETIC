// SPDX-License-Identifier: AGPL-3.0-or-later
'use strict'

// Only markdown-it creates markup. Raw model output is text, including any
// attributes or scripts in examples. Never fetch images from a model response.
const markdown = window.markdownit({html:false, breaks:true, maxNesting:24}).disable('image')
markdown.validateLink = url => /^(https?:\/\/|mailto:)/i.test(url)
for (const tag of ['td','th']) {
  markdown.renderer.rules[tag+'_open']=(tokens,i)=>{
    const align=tokens[i].attrGet('style')?.match(/^text-align:(left|center|right)$/)?.[1]
    return align?'<'+tag+' class="align-'+align+'">':'<'+tag+'>'
  }
}

// Standalone HTML table snippets can use the same view as Markdown tables.
// Accept only structural tags, never attributes, scripts or embedded media.
markdown.block.ruler.before('paragraph','table_snippet',(s,start,end,silent)=>{
  const line=n=>s.src.slice(s.bMarks[n]+s.tShift[n],s.eMarks[n])
  if (!/^<table>/i.test(line(start))) return false
  let last=start
  while(last<end && !/<\/table>\s*$/i.test(line(last)))last++
  if(last===end)return false
  if(silent)return true
  const token=s.push('table_snippet','table',0)
  token.content=s.getLines(start,last+1,s.blkIndent,false)
  token.map=[start,last+1]
  s.line=last+1
  return true
})
markdown.renderer.rules.table_snippet=(tokens,i)=>markdown.utils.escapeHtml(tokens[i].content)
  .replace(/&lt;(\/?(?:table|caption|thead|tbody|tfoot|tr|td|th))&gt;/gi,'<$1>')

function thoughtDelta(item,event) {
  let panel=item.querySelector('.thought')
  if(!panel && !event.reasoning)return
  if(!panel) {
    panel=document.getElementById('thoughtTemplate').content.firstElementChild.cloneNode(true)
    item.querySelector('.body').before(panel)
  }
  const output=panel.querySelector('.thoughtText')
  if(event.reasoning) {
    const follow=output.scrollHeight-output.clientHeight-output.scrollTop<36
    output.append(document.createTextNode(event.reasoning))
    if(panel.open && follow)output.scrollTop=output.scrollHeight
  }
  ui.put(panel.querySelector('.thoughtCount'),'tokenCount',ui.format(event.thoughts))
  ui.put(panel.querySelector('.phase'),event.thinking?'reasoning':'thought')
  panel.classList.toggle('live',event.thinking)
}

function codeBlock(pre,previous,complete) {
  const source=pre.querySelector('code')
  const language=source.className.match(/(?:^|\s)language-([^\s]+)/)?.[1] || 'text'
  const block=previous || document.getElementById('codeTemplate').content.firstElementChild.cloneNode(true)
  const code=block.querySelector('code')
  block.querySelector('.code-head span').textContent=language
  if(code.textContent!==source.textContent)code.textContent=source.textContent
  if(complete && window.hljs?.getLanguage(language)) {
    code.className='language-'+language
    window.hljs.highlightElement(code)
  }
  pre.replaceWith(block)
}

function renderAnswer(item,answer,complete=false) {
  const body=item.querySelector('.body')
  const fragment=document.createElement('template')
  try {
    fragment.innerHTML=markdown.render(answer)
    const blocks=body.querySelectorAll('.code-block')
    const horizontal=Array.from(body.querySelectorAll('pre,.table-scroll'),node=>node.scrollLeft)
    fragment.content.querySelectorAll('pre').forEach((pre,i)=>codeBlock(pre,blocks[i],complete))
    for(const table of fragment.content.querySelectorAll('table')) {
      const wrap=document.createElement('div')
      wrap.className='table-scroll'
      wrap.tabIndex=0
      wrap.setAttribute('role','region')
      wrap.dataset.aria='table'
      wrap.setAttribute('aria-label',ui.t('table'))
      table.replaceWith(wrap)
      wrap.append(table)
    }
    for(const link of fragment.content.querySelectorAll('a')) {
      link.target='_blank'
      link.rel='noopener noreferrer'
    }
    body.replaceChildren(fragment.content)
    body.querySelectorAll('pre,.table-scroll').forEach((node,i)=>{
      if(horizontal[i])node.scrollLeft=horizontal[i]
    })
  } catch {
    body.textContent=answer
  }
}

document.getElementById('messages').addEventListener('click',async event=>{
  const button=event.target.closest('.copyCode')
  if(!button)return
  const code=button.closest('.code-block').querySelector('code')
  try {
    await navigator.clipboard.writeText(code.textContent)
    ui.put(button,'copied')
  } catch {
    const range=document.createRange()
    range.selectNodeContents(code)
    const selection=window.getSelection()
    selection.removeAllRanges()
    selection.addRange(range)
    ui.put(button,'copyManually')
  }
  setTimeout(()=>ui.put(button,'copy'),1600)
})
