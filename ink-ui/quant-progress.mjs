// SPDX-License-Identifier: AGPL-3.0-or-later
export const refineSteps={refine:8,refine16:16,refine24:24,refine32:32}
// The moving cursor always trails or matches an observed position. An optimizer
// step and the live layer inside that step are independent counters.
export function layerAt(motion,now){
  if(!motion.ms || now>=motion.at+motion.ms)return motion.target
  const x=Math.max(0,(now-motion.at)/motion.ms)
  return motion.from+(motion.target-motion.from)*x*(1.4-.4*x)
}

// Track work units. A layer, candidate, or optimizer step is not a time estimate.
function stages({mixed,measure,quality,repair,second,scale,portable,nvfp4Refine}){
  if(nvfp4Refine)return ['Prep','Cal','Verify','Refine','Save']
  if(portable){
    if(quality?.startsWith('refine'))return ['Cal','Verify','Refine','Save']
    const steps=mixed || measure?['Cal','Scan']:repair?['Cal']:['Prep']
    if((mixed || measure) && quality!=='fast')steps.push('Second')
    if(measure)return steps
    steps.push('Alloc','Encode','Verify')
    if(quality==='high' || quality==='high_plus')steps.push('Kl')
    if(mixed && quality!=='fast')steps.push('Joint','Scale')
    return [...steps,'Save']
  }
  if(quality?.startsWith('refine'))return ['Prep','Refine','Verify','Save']
  if(!mixed && !measure && !repair)return ['Prep','Encode','Verify','Save']
  const steps=['Cal','Scan',repair?'Repair':'Alloc']
  if(second ?? quality!=='fast')steps.push('Second')
  if(measure)return steps
  steps.push('Search')
  const high=quality==='high' || quality==='high_plus'
  if(high)steps.push('Kl')
  if(high || quality==='balanced')steps.push('Joint')
  if((high || quality==='balanced') && scale!==false)steps.push('Scale')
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
    this.rotation=this.angle(performance.now())
    this.endedAt=performance.now()
    this.motion=null
    this.pulses=[]
    this.activity=null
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
  // W4A16 logs the same positions that it saves for restart. A pending
  // forward/backward pass names its target token count, not completed work.
  nvfp4Status(text,onEvent){
    const total=refineSteps[this.config.quality]
    const s=text.replaceAll(',','')
    let m
    if((m=s.match(/^Refine · KL (\d+)\/(\d+)(.*)$/))){
      const n=+m[1], rest=m[3]
      if(+m[2]!==total || n<1 || n>total)return
      const step=n+'/'+total
      const h=rest.match(/^ · Local-Hessian (\d+\/\d+)/)
      const tokens=rest.match(/^ · (\d+)\/(\d+)(.*)$/)
      if(h)this.move('Refine',n/total,step+' · Hessian · '+h[1])
      else if(tokens && +tokens[2]>0 && +tokens[1]<=+tokens[2]){
        const kl=tokens[3].match(/^ · calibration KLD ([\d.eE+-]+)/)
        const ratio=kl || !tokens[3]?tokens[1]/tokens[2]:0
        this.move('Refine',(n-1+ratio)/total,step+' · KL '+Math.floor(ratio*100)+'%')
        if(kl)onEvent?.({calibration:{step:n,loss:+kl[1]}})
      }else if(!rest)this.units('Refine',n,total)
    }else if((m=s.match(/^Refine · round-(\d+)-(scale|hessian-kl) · retained /))){
      this.units('Refine',8*+m[1]-(m[2]==='scale'?4:0),total)
    }else if(s.startsWith('Refine · baseline · retained '))this.move('Verify',1)
    else if(s==='NVFP4 publish')this.move('Save')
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
    if(this.config.nvfp4Refine)this.nvfp4Status(s)
    let m
    if((m=s.match(/^refine (\d+)\/(\d+)/)))this.units('Refine',+m[1],+m[2])
    else if((m=s.match(/^(joint|KL|scale KL) (\d+)\/(\d+)/))){
      this.units({joint:'Joint',KL:'Kl','scale KL':'Scale'}[m[1]],+m[2],+m[3])
    }else if((m=s.match(/^GSQ\+ (\d+) · Lion (\d+)/))){
      const n=+m[1], step=+m[2], steps=saved?.lionSteps
      const layers=this.config.layers || 60
      this.move('Joint',(n-1+(steps?step/steps:0))/layers,n+'/'+layers+' · '+step)
    }else if(this.config.portable && s==='GSQ activation capture')this.move('Cal')
    else if(this.config.portable && s==='allocation')this.move('Alloc',1)
    else if(this.config.portable && s==='encode')this.move('Encode')
    else if(this.config.portable && s==='verify')this.move('Verify')
    else if(s.startsWith('KL'))this.move('Kl')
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
  // Integrate motion from real worker timestamps. Each new event continues
  // from the previous orientation, including when the pass changes direction.
  angle(now){
    if(!Number.isFinite(this.activity))return this.rotation??0
    const dt=Math.max(0,Math.min(3400,now-this.activity))
    return (this.rotation??0)+(this.direction??1)*1.33*(1-Math.exp(-dt/1150))
  }
  track(kind,target,total,key,at){
    if(!Number.isInteger(target) || !Number.isInteger(total) || target<1 || target>total || total>4096)return
    const prev=this.motion
    const same=prev && prev.key===key && prev.kind===kind && prev.total===total && target>=prev.target
    if(!same)this.pulses=[]
    const from=same?layerAt(prev,at):target
    const ms=from===target?0:Math.min(1100,Math.max(100,(target-from)*84,Math.min(260,(at-prev.at)*.8)))
    this.motion={kind,key,at,total,from,target,ms}
  }
  observe(text,onEvent,at=performance.now()){
    const phase=this.phase, count=this.count, fraction=this.fraction
    const result=this.parse(text,data=>{
      if(Array.isArray(data.layer)){
        const [kind,n,total]=data.layer
        if(['BF16','FWD','BWD'].includes(kind))this.track(kind,n,total,phase,at)
      }
      onEvent?.(data)
    })
    const changed=this.phase!==phase || this.count!==count || this.fraction!==fraction
    let m
    if(this.config.nvfp4Refine && (m=text.match(/^Refine · (.+) · Verify (\d+) · layer (\d+)\/(\d+)/))){
      this.track('KL',+m[3],+m[4],m[1]+'-'+m[2],at)
    }else if(this.config.nvfp4Refine && (m=text.match(/^Refine · KL (\d+\/\d+) · Local-Hessian (\d+)\/(\d+)/))){
      this.track('KL',+m[2],+m[3],'hessian-'+m[1],at)
    }else if((m=text.match(/^([^ ]+) KL · layer (\d+)\/(\d+)/))){
      this.track('KL',+m[2],+m[3],m[1],at)
    }else if(changed){
      if(['Scale','Refine'].includes(this.phase) && (m=this.count.match(/^(.* · (BF16|FWD|BWD) .*?) · (\d+)\/(\d+)$/))){
        this.track(m[2],+m[3],+m[4],m[1],at)
      }else if(this.phase==='Joint' && (m=this.count.match(/^(\d+)\/(\d+)/))){
        this.track('GSQ',+m[1],+m[2],this.phase,at)
      }else this.motion=null
    }else if(/^Bench · .* · logits |^Refine · .* · (selection|report) KLD? |^GGUF · scale KL /.test(text)){
      this.motion=null
    }
    if(changed || this.motion?.at===at){
      this.rotation=this.angle(at)%(Math.PI*2)
      this.direction=this.motion?.kind==='BWD'?-1:1
      this.activity=at
      if(this.phase!==phase && !this.motion)this.pulses=[]
      const pulses=this.pulses??=[]
      // A closely spaced burst keeps an earlier packet in flight until it
      // reaches the sphere. Never restart the same connector every frame.
      if(!pulses.length || at-pulses.at(-1)>=150){
        pulses.push(at)
        while(at-pulses[0]>1050 || pulses.length>8)pulses.shift()
      }
    }
    return result
  }
  parse(text,onEvent){
    let m
    const prefix='HERETIC-QUANT '
    if(text.startsWith(prefix)){
      let data
      try{data=JSON.parse(text.slice(prefix.length))}catch{return false}
      if(!data || typeof data!=='object')return false
      onEvent?.(data)
      if(data.calibration || data.report || data.layer || data.checkpoint)return true
      if(data.phase==='Capture')this.units('Scan',data.done,data.total)
      else if(data.phase==='KL')this.units('Kl',data.done,data.total)
      else if(this.config.nvfp4Refine && this.phase==='Refine' && data.phase==='Verify' && data.total>0)
        this.move('Refine',this.fraction,this.count.split(' · ')[0]+' · KL '+Math.round(100*data.done/data.total)+'%')
      else if(data.phase==='Save' && data.total>1 && !this.config.nvfp4Refine)
        this.move('Save',data.done/data.total,data.done>data.total/2?'SHA-256':'GGUF')
      else if(['Scale','Refine'].includes(data.phase) && data.detail && data.total>0)
        this.move(data.phase,data.done/data.total,data.done+'/'+data.total+' · '+data.detail)
      else if(data.phase)this.units(data.phase,data.done,data.total)
      else this.restore(data)
      return true
    }
    // Only the held-out benchmark carries the "report" label. Keep calibration
    // loss and selection metrics out of the benchmark display.
    if(this.config.nvfp4Refine && text.startsWith('Refine · '))this.nvfp4Status(text,onEvent)
    if(onEvent && text.includes('report KL ') &&
      (m=text.match(/^Refine · ([a-z0-9-]+) · report KL ([\d.eE+-]+) nats .*? Top-1 ([\d.]+)% .*?mean layer NMSE ([\d.eE+-]+)/)))
      onEvent({fromLog:true,report:{tag:m[1],kl:+m[2],top1:+m[3],nmse:+m[4]}})
    if(onEvent && (m=text.match(/^GGUF · scale KL (\d+)\/\d+ · calibration loss \(pre-update\) ([\d.eE+-]+) nats/)))
      onEvent({calibration:{step:+m[1],loss:+m[2]}})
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
      if(!logits)this.benchLayers=+m[3]
      const layers=this.benchLayers || this.config.layers || 60
      const fraction=logits ? (layers+m[2]/m[3])/(layers+1) : +m[2]/(+m[3]+Number(text.includes('128k + 128k')))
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
