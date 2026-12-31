# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run with Windows Python and Playwright. No running service or GPU required."""
import json
import mimetypes
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

STATIC = Path(__file__).resolve().parents[1] / "src" / "main" / "resources" / "static"
URL = "http://127.0.0.1:18769/"
catalog = dict(precision="NVFP4", run="a"*32, levels=dict(low=256, medium=1024, high=2048),
               context=16384, contexts=[n*1024 for n in (16,32,64,128,160,256)],
               caches=["Q4","NVFP4","Q8","FP16"], blackwell=True, limit=0.1, finished=True, total=1,
               trials=[dict(id=96,refused=46,kl=0.069198,layers=20)], nativeFp4=True,
               ggufs=[dict(id="d"*32,profile="Q4_K_M",size=18*2**30,name="Gemma-4-31B-it-Heretic-Trial-096"),
                      dict(id="e"*32,profile="NVFP4",size=16*2**30,name="테스트 NVFP4")])


def route(request):
    name = request.request.url.split("?",1)[0][len(URL):] or "index.html"
    if name == "api/trials":
        return request.fulfill(json=catalog)
    file = (STATIC/name).resolve()
    if not file.is_relative_to(STATIC) or not file.is_file():
        return request.abort()
    mime = mimetypes.guess_type(file.name)[0] or "text/plain"
    request.fulfill(body=file.read_bytes(),content_type=mime+";charset=UTF-8",
                    headers={"Content-Security-Policy":"default-src 'self'; object-src 'none'; base-uri 'none'"})


MOCK = """
const nativeFetch = window.fetch;
let sink, active = {trial:96,context:16384,kv:'Q8',gpuLayers:61,cpuLayers:0,loaded:true};
window.sent = [];
window.chunk = e => sink.enqueue(new TextEncoder().encode(JSON.stringify(e)+'\\n'));
window.endChat = () => {chunk({...active,type:'done',reason:'stop'});sink.close()};
window.fetch = async (url,opts={})=>{
  if(url==='/api/health')return Response.json(active);
  if(url==='/api/unload'){active.loaded=false;return new Response('')}
  if(url==='/api/load'){
    const req=JSON.parse(opts.body);
    window.lastLoad=req;
    active={...active,loaded:true,trial:req.trial,gguf:req.gguf,original:req.original,context:req.context,kv:req.kv,activation:req.activation};
    return new Response(JSON.stringify({...active,type:'done'})+'\\n')
  }
  if(url!=='/api/chat')return nativeFetch(url,opts);
  sent.push(JSON.parse(opts.body));
  const stream=new ReadableStream({start(ctrl){sink=ctrl}});
  opts.signal.addEventListener('abort',()=>sink.error(opts.signal.reason));
  return new Response(stream)
}
"""


def run(browser, width):
    page=browser.new_page(viewport=dict(width=width,height=840), locale="ko-KR")
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("console",lambda e: errors.append(e.text) if e.type=="error" else None)
    page.route("**/*",route)
    page.add_init_script(MOCK)
    page.goto(URL+"?trial=96")
    prompt=page.locator("#prompt")
    expect(prompt).to_be_enabled()
    unload=page.locator("#unload")
    def expect_glow(enabled):
        if enabled:
            expect(unload).to_be_enabled()
            expect(unload).not_to_have_css("box-shadow","none")
            expect(unload).to_have_css("color","rgb(48, 32, 8)")
        else:
            expect(unload).to_be_disabled()
            expect(unload).to_have_css("box-shadow","none")
            expect(unload).to_have_css("background-image","none")
    expect_glow(True)
    expect(page.locator("#activation")).to_have_value("fp4")
    def ask(text):
        prompt.fill(text)
        prompt.press("Enter")
    def emit(**data):
        page.evaluate("event=>chunk(event)",data)
    def delta(text="",reasoning="",thinking=False):
        emit(type="delta",text=text,reasoning=reasoning,thinking=thinking,
             used=8192,context=16384,thoughts=6,answers=12,rate=25.0)
    ask("A")
    delta(reasoning="첫 조각",thinking=True)
    panel=page.locator(".thought")
    expect(panel.locator(".thoughtText")).to_be_visible()
    panel.locator("summary").click()
    delta(reasoning=" + 다음",thinking=True)
    expect(panel.locator(".thoughtText")).not_to_be_visible()
    expect(page.locator("#contextPercent")).to_have_text("50.00%")
    expect_glow(True)
    page.select_option("#level","low")
    ask("B")
    ask("취소할 항목")
    page.select_option("#level","high")
    ask("C")
    page.locator("#pending button").nth(1).click()
    expect(page.locator("#pending li")).to_have_count(2)
    assert len(page.evaluate("sent"))==1
    prompt.fill("남겨둘 입력")
    language=page.locator("#language")
    language.select_option("en")
    expect(page.locator("html")).to_have_attribute("lang","en")
    expect(page.locator("#state")).to_have_text("Thinking…")
    expect(page.locator("#queueCount")).to_have_text("Queued · 2")
    expect(page.locator("#pending button").first).to_have_text("Cancel")
    expect(page.locator("#unload")).to_have_text("Free GPU")
    expect(page.locator("#pending li").first).to_contain_text("Low")
    expect(page.locator("#level")).to_have_value("high")
    expect(prompt).to_have_value("남겨둘 입력")
    expect(panel.locator(".thoughtText")).not_to_be_visible()
    expect(page.locator("#contextPercent")).to_have_text("50.00%")
    assert len(page.evaluate("sent"))==1
    emit(type="status",text="대화 압축 중 · 요약 27 토큰")
    expect(page.locator("#state")).to_have_text("Compacting chat · Summary 27 tokens")
    language.select_option("zh-CN")
    expect(page.locator("#state")).to_have_text("正在压缩对话 · 摘要 27 个词元")
    expect(page.locator("#send")).to_have_attribute("aria-label","加入队列")
    expect(page.locator("#unload")).to_have_text("释放 GPU")
    answer="**결과**\n\n|형식|수치|\n|---|---:|\n|Q4|5|\n\n```python\nprint('표')\n```\n\n<script>alert(1)</script>\n\n<table><tr><th>열</th></tr><tr><td>행</td></tr></table>"
    delta(answer)
    expect(page.locator(".body table")).to_have_count(2)
    expect(page.locator(".copyCode")).to_have_text("复制代码")
    language.select_option("ja")
    expect(page.locator(".copyCode")).to_have_text("コードをコピー")
    expect(page.locator("#state")).to_have_text("回答中…")
    expect(page.locator(".table-scroll").first).to_have_attribute("aria-label","回答の表")
    expect(page.locator(".thought .phase")).to_have_text("思考過程")
    expect(page.locator("#pending li")).to_have_count(2)
    language.select_option("ko")
    page.evaluate("endChat()")
    expect(page.locator("article.user")).to_have_count(2)
    expect(page.locator(".body .hljs")).to_have_count(1)
    expect(page.locator(".body .copyCode")).to_have_text("코드 복사")
    expect(page.locator(".body script")).to_have_count(0)
    expect(panel.locator(".thoughtText")).not_to_be_visible()
    panel.locator("summary").click()
    expect(panel.locator(".thoughtText")).to_have_text("첫 조각 + 다음")
    req=page.evaluate("sent[1]")
    assert req["thinking"]=="low" and [m["content"] for m in req["messages"]]==["A",answer,"B"]
    emit(type="compacted",prefix=[dict(role="user",content="기록"),dict(role="assistant",content="요약")],
         before=16555,used=380,context=16384,cut=2)
    delta("두 번째 답")
    page.evaluate("endChat()")
    expect(page.locator("article.user")).to_have_count(3)
    req=page.evaluate("sent[2]")
    assert req["thinking"]=="high" and [m["content"] for m in req["messages"]]==["기록","요약","B","두 번째 답","C"]
    delta("세 번째 답")
    page.evaluate("endChat()")
    expect(page.locator("#state")).to_have_text("응답 완료")
    expect(prompt).to_have_value("남겨둘 입력")
    expect(page.locator("#queue")).not_to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    ask("중단")
    ask("대기")
    unload.click()
    expect(page.locator("#connect")).to_be_visible()
    expect_glow(False)
    expect(page.locator("#pending li")).to_have_count(1)
    page.select_option("#ctxSelect","163840")
    page.select_option("#kvSelect","NVFP4")
    page.select_option("#activation","q8")
    page.locator("#connect").click()
    expect(page.locator("#resumeQueue")).to_be_enabled()
    expect_glow(True)
    page.locator("#resumeQueue").click()
    expect(page.locator("article.user")).to_have_count(5)
    req=page.evaluate("sent[4]")
    assert req["activation"]=="q8"
    assert req["context"]==163840 and req["kv"]=="NVFP4" and req["messages"][-1]["content"]=="대기"
    delta("이어서 답변")
    page.evaluate("endChat()")
    expect(page.locator("#state")).to_have_text("응답 완료")
    language.select_option("en")
    expect(page.locator("#state")).to_have_text("Response complete")
    expect(page.locator(".compact-note")).to_contain_text("Context compacted")
    expect(page.locator(".assistant small").first).to_contain_text("Thinking 6 · Answer 12")
    expect(panel.locator(".thoughtText")).to_have_text("첫 조각 + 다음")
    expect(page.locator(".body .hljs")).to_contain_text("print('표')")
    assert page.evaluate("Object.entries(localStorage)")==[["heretic.trialChat.language","en"]]
    page.reload()
    expect(language).to_have_value("en")
    expect(page.locator("html")).to_have_attribute("lang","en")
    expect(page.locator("#messages article")).to_have_count(0)
    expect(prompt).to_have_value("")
    for lang in ("en","ja","zh-CN","ko"):
        language.select_option(lang)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert page.evaluate("sent")==[]
    assert not errors,errors
    print("PASS",width,"4 languages, persistence, fold, FIFO, cancel, context, compression, draft, code, tables, unload and resume")
    page.close()


def saved_gguf(browser, width):
    page=browser.new_page(viewport=dict(width=width,height=840),locale="ko-KR")
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.route("**/*",route)
    page.add_init_script(MOCK)
    page.goto(URL+"?gguf="+"d"*32)
    expect(page.locator("#gguf")).to_have_value("d"*32)
    expect(page.locator("#activation")).to_have_value("q8")
    expect(page.locator("#activation")).to_be_disabled()
    assert page.evaluate("!window.lastLoad")
    page.locator("#connect").click()
    expect(page.locator("#prompt")).to_be_enabled()
    payload=page.evaluate("lastLoad")
    assert payload["trial"]==0 and payload["gguf"]=="d"*32 and "run" not in payload
    page.locator("#prompt").fill("안녕")
    page.locator("#prompt").press("Enter")
    page.wait_for_function("sent.length===1")
    assert page.evaluate("sent[0].gguf")=="d"*32
    page.evaluate("chunk({type:'delta',text:'OK',thoughts:0,answers:1,rate:8});endChat()")
    expect(page.locator(".body").last).to_contain_text("OK")
    page.locator("#fresh").click()
    if width<=820:
        page.locator("#drawer").click()
    page.select_option("#gguf","e"*32)
    expect(page.locator("#activation")).to_have_value("fp4")
    expect(page.locator("#activation")).to_be_enabled()
    for lang in ("en","ja","zh-CN","ko"):
        page.select_option("#language",lang)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errors,errors
    page.close()
    print("PASS",width,"GGUF connect, send, switch and FP4")


def original_bf16(browser, width):
    page=browser.new_page(viewport=dict(width=width,height=840), locale="ko-KR")
    original=dict(id="original",original="e"*32,name="Qwen4 35B A3B",layers=40)
    meta=dict(catalog, modelName=original["name"], originalRequests=True, originalModel=original,
              bf16Kv=["BF16","Q8","NVFP4"],
              precision=None, run=None, trials=[], total=0, ggufs=[])
    page.route("**/*",route)
    page.route(URL+"api/trials",lambda r:r.fulfill(json=meta))
    page.add_init_script(MOCK+"\nactive={loaded:false};")
    page.goto(URL+"?original=1")
    expect(page.locator("#gguf")).to_have_value("original")
    expect(page.locator("#title")).to_have_text("원본 모델")
    expect(page.locator("#kvSelect")).to_have_value("BF16")
    expect(page.locator("#activation")).to_have_value("bf16")
    assert not page.evaluate("window.lastLoad")
    expect(page.locator("#kvSelect")).to_be_enabled()
    expect(page.locator("#activation")).to_be_disabled()
    assert page.eval_on_selector_all("#kvSelect option:enabled", "opts=>opts.map(o=>o.value).sort()")==["BF16","NVFP4","Q8"]
    page.select_option("#kvSelect","NVFP4")
    page.locator("#connect").click()
    expect(page.locator("#prompt")).to_be_enabled()
    req=page.evaluate("lastLoad")
    assert req["original"]==original["original"] and req["trial"]==0
    assert req["kv"]=="NVFP4" and req["activation"]=="bf16"
    expect(page.locator("#kvSelect")).to_be_disabled()
    assert "run" not in req and "gguf" not in req
    page.locator("#prompt").fill("안녕")
    page.locator("#prompt").press("Enter")
    page.wait_for_function("sent.length===1")
    assert page.evaluate("sent[0].original")==original["original"]
    assert page.evaluate("sent[0].kv")=="NVFP4"
    page.evaluate("chunk({type:'delta',text:'안녕',reasoning:'',thoughts:0,answers:1,rate:1});endChat()")
    expect(page.locator("#active")).to_contain_text("원본 모델")
    page.close()
    print("PASS",width,"original BF16 without trial records")


def bf16_choices(browser, width):
    """Inspect load requests in the browser mock. No model or HTTP server is used."""
    page=browser.new_page(viewport=dict(width=width,height=840), locale="ko-KR")
    meta=dict(catalog, precision="BF16", modelName="Qwen4 35B A3B", blackwell=False,
              bf16Kv=["BF16","Q8","NVFP4"],
              bf16Trials=[62], bf16Adapters=True, bf16TrialRequests=True, bf16Requests=True, nvfp4Inputs=True,
              trials=[dict(id=i,refused=10,kl=0.037,layers=40) for i in (61,62)],total=2,
              ggufs=[dict(id=key,profile="NVFP4",nvfp4_mode=mode,size=17*2**30,name="Qwen4 "+mode)
                     for key,mode in (("a"*32,"W4A4"),("b"*32,"W4A16"))])
    page.route("**/*",route)
    page.route(URL+"api/trials",lambda request:request.fulfill(json=meta))
    page.add_init_script(MOCK+"\nactive={loaded:false};")
    page.goto(URL+"?trial=62")
    expect(page.locator("#modelName")).to_have_text("Qwen4 35B A3B")
    expect(page.locator("#gguf")).to_have_value("trial-62")
    assert page.evaluate("!window.lastLoad")
    for key,kv,activation in (("trial-62","BF16","bf16"),("a"*32,"Q8","fp4"),("b"*32,"Q8","bf16")):
        if width<=820:
            page.locator("#drawer").click()
        page.select_option("#gguf",key)
        if width<=820 and page.evaluate("document.body.classList.contains('open')"):
            page.locator("#shade").click(position={"x":width-5,"y":300})
        page.locator("#connect").click()
        expect(page.locator("#prompt")).to_be_enabled()
        req=page.evaluate("lastLoad")
        assert (req["kv"],req["activation"])==(kv,activation)
        if key=="trial-62":
            assert req["trial"]==62 and req["run"]==meta["run"] and "gguf" not in req
        else:
            assert req["trial"]==0 and req["gguf"]==key and "run" not in req
        page.locator("#unload").click()
        expect(page.locator("#connect")).to_be_enabled()
    if width<=820:
        page.locator("#drawer").click()
    page.locator('#trials [data-id="61"]').click()
    expect(page.locator("#precision")).to_have_text("BF16 · LoRA")
    expect(page.locator("#connect")).to_be_enabled()
    page.select_option("#kvSelect","Q8")
    page.locator("#connect").click()
    expect(page.locator("#prompt")).to_be_enabled()
    req=page.evaluate("lastLoad")
    assert req["trial"]==61 and req["run"]==meta["run"] and "gguf" not in req
    assert req["activation"]=="bf16" and req["kv"]=="Q8"
    assert not page.evaluate("sent.length")
    page.close()
    print("PASS",width,"Qwen4 BF16 LoRA / merged / W4A4 / W4A16 routing")


if __name__=="__main__":
    with sync_playwright() as p:
        chrome=p.chromium.launch(channel="chrome",headless=True)
        for width in (1360,390):
            run(chrome,width)
            saved_gguf(chrome,width)
            bf16_choices(chrome,width)
            original_bf16(chrome,width)
        chrome.close()
