// SPDX-License-Identifier: AGPL-3.0-or-later
// Track work units. A layer, candidate, or optimizer step is not a time estimate.
function stages({mixed,measure,quality,repair,second,scale}){
  if(quality?.startsWith('refine'))return ['Prep','Refine','Verify','Save']
  if(!mixed && !measure && !repair)return ['Prep','Encode','Verify','Save']
  const steps=['Cal','Scan',repair?'Repair':'Alloc']
  if(second ?? quality!=='fast')steps.push('Second')
  if(measure)return steps
  steps.push('Search')
  const high=quality==='high' || quality==='high_plus'
  if(high)steps.push('Kl')
  if(high || quality==='balanced')steps.push('Joint')
  if(high && scale!==false)steps.push('Scale')
  steps.push('Save')
  return steps
}

export class QuantProgress {
  constructor(config,card=null){
    this.config=config
    this.steps=stages(config)
    this.phase=this.steps[0]
    this.fraction=0
    this.count=''
    this.status='ready'
    if(card)this.restore(card)
  }
  get index(){return this.steps.indexOf(this.phase)}
  get overall(){
    if(this.status==='done' || this.status==='kept')return 100
    return Math.min(99.9,Math.floor((this.index+this.fraction)*1000/this.steps.length)/10)
  }
  finish(code){
    this.status=code===0?'done':code===3?'kept':code===130 || code===75?'paused':'failed'
    if(code===0 || code===3)this.move(this.steps.at(-1),1)
  }
  move(phase,fraction=0,count=''){
    // Resume loads earlier caches and retries may log earlier substeps again.
    if(this.steps.indexOf(phase)<this.index || !Number.isFinite(fraction))return
    if(phase===this.phase && (fraction<this.fraction || fraction===this.fraction && !count))return
    this.phase=phase
    this.fraction=Math.min(1,Math.max(0,fraction))
    this.count=count
  }
  units(phase,done,total){
    if(total>0 && done>=0 && done<=total)this.move(phase,done/total,done+'/'+total)
  }
  restore(card){
    const saved=card.progress
    if(saved){
      Object.assign(this.config,saved)
      this.steps=stages(this.config)
      if(!this.steps.includes(this.phase)){
        this.phase=this.steps[0]
        this.fraction=0
        this.count=''
      }
    }
    const s=card.status||''
    let m
    if((m=s.match(/^refine (\d+)\/(\d+)/)))this.units('Refine',+m[1],+m[2])
    else if((m=s.match(/^(joint|KL|scale KL) (\d+)\/(\d+)/))){
      this.units({joint:'Joint',KL:'Kl','scale KL':'Scale'}[m[1]],+m[2],+m[3])
    }else if((m=s.match(/^GSQ\+ (\d+) · Lion (\d+)/))){
      const n=+m[1], step=+m[2], steps=saved?.lionSteps
      this.move('Joint',(n-1+(steps?step/steps:0))/60,n+'/60 · '+step)
    }else if(s.startsWith('KL'))this.move('Kl')
    else if(s==='joint')this.move('Joint')
    else if(s==='scale KL')this.move('Scale')
    else if(s==='GSQ · second pass')this.move('Second')
    else if(s==='repair')this.move('Repair',1)
    else if(s==='selection' || s.startsWith('encode ·'))this.move('Search')
    else if(s==='GGUF · evaluation')this.move('Verify')
    else if(['Fast · GGUF','publish','manifest'].includes(s))this.move('Save')
  }
  candidatePart(fraction){
    const c=this.candidate
    if(c && this.phase==='Search')this.move('Search',(c.n-1+fraction)/c.total,c.n+'/'+c.total)
  }
  observe(text){
    let m
    const prefix='HERETIC-QUANT '
    if(text.startsWith(prefix)){
      let data
      try{data=JSON.parse(text.slice(prefix.length))}catch{return false}
      if(!data || typeof data!=='object')return false
      if(data.phase==='Save' && data.total>1)
        this.move('Save',data.done/data.total,data.done>data.total/2?'SHA-256':'GGUF')
      else if(data.phase==='Refine' && data.detail && data.total>0)
        this.move('Refine',data.done/data.total,data.done+'/'+data.total+' · '+data.detail)
      else if(data.phase)this.units(data.phase,data.done,data.total)
      else this.restore(data)
      return true
    }
    if(text.startsWith('GGUF · resume · '))this.restore({status:text.slice('GGUF · resume · '.length)})
    else if((m=text.match(/^GSQ · calibration(?: cache)? (\d+)\/(\d+)(?: · (\d+)\/(\d+) windows)?/))){
      const n=+m[1], total=+m[2]
      this.move('Cal',(m[3]?n-1+m[3]/m[4]:n)/total,n+'/'+total)
    }else if((m=text.match(/^(?:GSQ · sensitivity(?: cache)? |sensitivity \d+\/\d+: )(\d+)\/(\d+)/))){
      this.units('Scan',+m[1],+m[2])
    }else if(text==='SCAN OK')this.move('Scan',1)
    else if(text.startsWith('GSQ · RCO OK'))this.move('Alloc',1)
    else if((m=text.match(/^GSQ · (\d+)\/(\d+) · .* rows$/)))this.units('Repair',+m[1],+m[2])
    else if(text.startsWith('GSQ · 2/2 · Fast'))this.move('Second')
    else if((m=text.match(/^GSQ · second pass (\d+)\/(\d+)/)))this.units('Second',+m[1],+m[2])
    else if(text.startsWith('GSQ · 2/2 · '))this.move('Second',1)
    else if((m=text.match(/^GGUF · (?:fast|balanced|high) · (.+?) · (\d+)\/(\d+)$/))){
      this.move('Search')
      this.candidate={tag:m[1],n:+m[2],total:+m[3]}
      this.candidatePart(0)
    }else if((m=text.match(/^GGUF ([\d.]+)%/))){
      if(this.steps.includes('Encode'))this.move('Encode',+m[1]/100)
      else this.candidatePart(+m[1]/200)
    }else if((m=text.match(/^(\S+) KL · layer (\d+)\/(\d+)/)) ||
             (m=text.replaceAll(',','').match(/^Bench · (\S+) · logits (\d+)\/(\d+)/))){
      if(m[1]==='previous')return
      const logits=text.startsWith('Bench · ')
      const fraction=logits ? (60+m[2]/m[3])/61 : +m[2]/(+m[3]+Number(text.includes('128k + 128k')))
      const count=logits?'logits '+Math.round(100*m[2]/m[3])+'%':m[2]+'/'+m[3]
      if(this.config.quality?.startsWith('refine')){
        if(m[1]==='baseline')this.move('Prep',fraction,count)
      }else if(this.steps.includes('Verify'))this.move('Verify',fraction,count)
      else if(m[1]===this.candidate?.tag)this.candidatePart(.5+.5*fraction)
    }else if(/^GGUF · \S+ · selection KL /.test(text))this.candidatePart(1)
    else if((m=text.match(/^RCO · KL (saved |backward )?(\d+)\/(\d+)/))){
      this.units('Kl',+m[2]-(m[1]?0:1),+m[3])
    }else if(/^RCO · (?:actual KL|KL (?:options|cache|adjacent|neighborhood))/.test(text))this.move('Kl')
    else if(text.startsWith('GSQ · ') && text.includes(' · joint Attention + MLP · '))this.move('Joint')
    else if((m=text.match(/^GSQ · Balance · joint layers \(0-based\) \[([0-9, ]+)\]/))){
      this.lastLayer=Math.max(...m[1].split(',').map(Number))+1
    }else if((m=text.match(/^GSQ · (?:resume joint|parallel resume · joint|Balance · forward|joint|block) (\d+)\/(\d+)(?: · Lion (\d+)\/(\d+))?/))){
      const n=+m[1], total=this.lastLayer||+m[2]
      if(text.startsWith('GSQ · block ')){
        const part=m[3]?m[3]/m[4]:0
        this.move('Joint',(n-1+part)/total,n+'/'+total+(m[3]?' · '+m[3]+'/'+m[4]:''))
      }else this.units('Joint',n,total)
    }else if((m=text.match(/^GGUF · scale KL (· )?(\d+)\/(\d+) · (.*)/))){
      const completed=m[1] || m[4].startsWith('KL ') || m[4].startsWith('calibration loss ')
      this.units('Scale',+m[2]-(completed?0:1),+m[3])
    }else if(/^GGUF · (?:선택한 파일 저장 중|저장한 파일 SHA-256)/.test(text))this.move('Save')
    return false
  }
}
