// SPDX-License-Identifier: AGPL-3.0-or-later
'use strict'

// Only the interface language persists. Never store chat text or change model input.
const ui = (() => {
  const languages = ['ko','en','zh-CN','ja']
  const preference = 'heretic.trialChat.language'
  let index = 0
  try { index = Math.max(0, languages.indexOf(localStorage.getItem(preference))) } catch {}
  const messages = {
    missingActivation:['이 환경에서 {0}을 사용할 수 없어 Q8을 기본 선택했습니다.','{0} is unavailable here. Q8 is preselected.','当前环境不支持 {0}，已默认选择 Q8。','この環境では {0} を利用できないため Q8 を選択しました。'],
    savedModels:['모델 선택','Select model','选择模型','モデルを選択'],
    original:['원본 모델','Original model','原始模型','元モデル'],
    originalHint:['models 폴더의 원본 BF16 가중치를 LoRA 없이 사용합니다.','Uses the original BF16 weights in models without LoRA.','直接使用 models 文件夹中的原始 BF16 权重，不加载 LoRA。','models 内の元の BF16 重みを LoRA なしで使用します。'],
    mergedHint:['ARA가 병합된 BF16 가중치를 GPU와 RAM에 나눠 불러옵니다.','Loads the merged BF16 ARA weights across GPU and RAM.','将合并 ARA 的 BF16 权重分配到 GPU 和内存中。','ARA 統合済みの BF16 重みを GPU と RAM に分けて読み込みます。'],
    packedKv:['연산 입력은 BF16입니다. Q8과 NVFP4는 KV 캐시 메모리를 절약하며 답변이 달라질 수 있습니다.','Inputs stay BF16. Q8 and NVFP4 reduce KV storage and may change responses.','计算输入保持 BF16。Q8 和 NVFP4 可减少 KV 缓存占用，回答可能会有变化。','演算入力は BF16 のままです。Q8 と NVFP4 は KV キャッシュを節約しますが、回答が変わる場合があります。'],
    adapterHint:['연결하면 원본 BF16에 이 Trial의 LoRA를 메모리에서 적용합니다. 별도 저장은 필요 없습니다.','Connect to apply this trial’s LoRA to the original BF16 model in memory. No export is needed.','连接后将在内存中对原始 BF16 模型应用该试验的 LoRA，无需导出。','接続時に元の BF16 モデルにこの試行の LoRA をメモリ上で適用します。書き出しは不要です。'],
    needBase:['BF16 원본 모델과 이 탐색의 레이어 후보 기록을 확인해 주세요.','Check the BF16 base model and this run’s layer records.','请检查 BF16 原始模型和本次搜索的层候选记录。','BF16 元モデルとこの探索のレイヤー候補記録を確認してください。'],
    pickModel:['모델 또는 Trial 선택','Select a model or trial','选择模型或试验','モデルまたは試行を選択'],
    fileHint:['{0} · {1} GiB · 저장된 가중치로 직접 대화합니다.','{0} · {1} GiB · Chat directly with the saved weights.','{0} · {1} GiB · 直接使用已保存的权重对话。','{0} · {1} GiB · 保存した重みで直接チャットします。'],
    chooseFile:['모델이나 아래 Trial을 고르세요.','Choose a model or a trial below.','选择模型或下方的试验。','モデルまたは下の試行を選択してください。'],
    title:['LORA HERETIC · Trial 채팅','LORA HERETIC · Trial Chat','LORA HERETIC · 试验对话','LORA HERETIC · 試行チャット'],
    section:['Trial 채팅','Trial Chat','试验对话','試行チャット'],
    language:['표시 언어','Interface language','界面语言','表示言語'],
    trials:['Trial 목록','Trial list','试验列表','試行一覧'],
    online:['로컬 서버','Local server','本地服务器','ローカルサーバー'],
    offline:['서버 종료','Server stopped','服务器已关闭','サーバー停止中'],
    unload:['GPU 해제','Free GPU','释放 GPU','GPU 解放'],
    close:['임시 서버 종료','Stop the local server','关闭临时服务器','一時サーバーを停止'],
    records:['Trial 기록','Trial history','试验记录','試行履歴'],
    reload:['목록 새로고침','Refresh list','刷新列表','一覧を更新'],
    all:['전체','All','全部','すべて'],
    passed:['KL 통과','Within KL limit','符合 KL 阈值','KL 基準内'],
    search:['Trial 번호 검색','Search by trial number','搜索试验编号','試行番号で検索'],
    refusals:['거부 문항','Refusals','拒答数','拒否数'],
    selectTrial:['Trial 선택','Select a trial','选择试验','試行を選択'],
    preferred:['우선 후보','Top candidate','优先候选','優先候補'],
    context:['컨텍스트','Context','上下文','コンテキスト'],
    contextLength:['컨텍스트 길이','Context length','上下文长度','コンテキスト長'],
    cache:['KV 캐시','KV cache','KV 缓存','KV キャッシュ'],
    cacheType:['KV 캐시 형식','KV cache type','KV 缓存类型','KV キャッシュ形式'],
    input:['연산 입력','Activations','激活值','活性化値'],
    inputType:['연산 입력 정밀도','Activation precision','激活值精度','活性化値の精度'],
    fresh:['새 대화','New chat','新对话','新しいチャット'],
    progress:['현재 단계 진행률','Current step progress','当前步骤进度','現在のステップの進捗'],
    cancelLoad:['연결 취소','Cancel connection','取消连接','接続をキャンセル'],
    idle:['연결 대기','Not connected','等待连接','接続待ち'],
    usage:['컨텍스트 사용량','Context usage','上下文用量','コンテキスト使用量'],
    used:['컨텍스트 {0} / {1}','Context {0} / {1}','上下文 {0} / {1}','コンテキスト {0} / {1}'],
    queue:['대기 중인 질문','Queued messages','待发送消息','送信待ちのメッセージ'],
    message:['메시지','Message','消息','メッセージ'],
    thinking:['사고','Thinking','思考','思考'],
    level:['사고 수준','Thinking level','思考深度','思考レベル'],
    off:['끄기','Off','关闭','オフ'],
    low:['낮음','Low','低','低'],
    medium:['보통','Medium','中','中'],
    high:['높음','High','高','高'],
    xhigh:['매우 높음','XHigh','很高','非常に高い'],
    max:['최대','Max','最高','最大'],
    stop:['현재 응답 중지 및 GPU 해제','Stop response and free GPU','停止回答并释放 GPU','応答を停止して GPU を解放'],
    ephemeral:['대화는 이 탭에만 유지됩니다.','Chat stays in this tab only.','对话仅保留在此标签页。','会話はこのタブ内だけで保持されます。'],
    thoughtText:['Gemma 사고 내용','Gemma reasoning','Gemma 思考内容','Gemma の思考内容'],
    copy:['코드 복사','Copy code','复制代码','コードをコピー'],
    copied:['복사됨','Copied','已复制','コピーしました'],
    copyManually:['Ctrl+C로 복사','Press Ctrl+C to copy','按 Ctrl+C 复制','Ctrl+C でコピー'],
    table:['답변 표','Response table','回答表格','回答の表'],
    reasoning:['사고 중…','Thinking…','思考中…','思考中…'],
    thought:['사고 과정','Reasoning','思考过程','思考過程'],
    interruptedThought:['사고 중단','Reasoning stopped','思考已停止','思考を中断しました'],
    tokenCount:['{0} 토큰','{0} tokens','{0} 个词元','{0} トークン'],
    elapsed:['경과 {0}','Elapsed {0}','已用 {0}','経過 {0}'],
    awaiting:['상태 갱신 대기 {0}','Waiting for update · {0}','等待更新 · {0}','更新待ち · {0}'],
    remaining:['약 {0} 남음','About {0} left','预计剩余 {0}','残り約 {0}'],
    loadWeights:['가중치 적재','Loading weights','加载权重','重みを読み込み中'],
    wait:['잠시 기다려 주세요.','Please wait.','请稍候。','しばらくお待ちください。'],
    connected:['연결됨','Connected','已连接','接続済み'],
    connect:['{0} 연결','Connect to {0}','连接 {0}','{0} に接続'],
    connectAny:['모델 연결','Connect model','连接模型','モデルに接続'],
    changeAfterUnload:['GPU 해제 후 변경할 수 있습니다.','Free the GPU to change this setting.','释放 GPU 后可更改此设置。','GPU を解放すると変更できます。'],
    beforeConnect:['연결 전에 선택하세요.','Choose before connecting.','请在连接前选择。','接続前に選んでください。'],
    nativeFP4:['FP4는 지원되는 Blackwell GPU와 NVFP4 또는 IQ2_S·IQ2_M·IQ3_S 전용 모듈이 필요합니다.','FP4 requires a supported Blackwell GPU with NVFP4 or the IQ2_S / IQ2_M / IQ3_S plugin.','FP4 需要兼容的 Blackwell 显卡以及 NVFP4 权重或 IQ2_S / IQ2_M / IQ3_S 插件。','FP4 には対応 Blackwell GPU と NVFP4 または IQ2_S・IQ2_M・IQ3_S 用モジュールが必要です。'],
    iqPrefill:['Blackwell FP4 프리필','Blackwell FP4 prefill','Blackwell FP4 预填充','Blackwell FP4 プリフィル'],
    iqHelp:['128토큰 이상인 프리필 묶음에서 IQ 가중치를 일시 변환합니다. 생성은 Q8이며 답변이 달라질 수 있습니다.','Temporarily converts IQ weights for prefill batches of 128+ tokens. Decoding uses Q8. Answers may differ.','预填充批次达到 128 个词元时临时转换 IQ 权重。解码使用 Q8，回答可能不同。','128 トークン以上のプリフィルで IQ 重みを一時変換します。生成は Q8 で、回答が変わる場合があります。'],
    loopStop:['사고 반복을 감지해 답변으로 전환했습니다.','Repetitive thinking detected. Switched to the answer.','检测到重复思考，已切换到回答。','思考の繰り返しを検出し、回答に切り替えました。'],
    answerRetry:['답변에서 반복을 감지해 해당 구간부터 다시 생성하고 있습니다.','Repetition detected. Retrying from the start of the repeated passage.','检测到回答重复，正在从重复片段开始处重新生成。','回答に繰り返しを検出したため、該当箇所から再生成しています。'],
    answerRetried:['반복된 구간을 지우고 답변을 다시 이어 썼습니다.','Removed the repeated passage and resumed the answer.','已移除重复片段并继续回答。','繰り返し部分を削除し、回答を再開しました。'],
    answerStopped:['반복 구간을 복구하지 못해 답변을 중단했습니다. 이번 질문과 답변은 다음 대화에서 제외됩니다.','Recovery failed. This turn was stopped and excluded from future messages.','未能恢复，已停止回答。本轮问答不会加入后续对话。','復旧できなかったため回答を停止しました。今回のやり取りは次の会話から除外されます。'],
    answerRepair:['반복이 재발했습니다. GPU 해제 후 TUI 6번에서 재양자화를 검토할 수 있습니다.','Repetition recurred. Release the GPU to review requantization in TUI tab 6.','重复再次出现。释放 GPU 后可在 TUI 第 6 页查看重新量化选项。','繰り返しが再発しました。GPU 解放後に TUI の 6 番で再量子化を検討できます。'],
    loopRepair:['사고 반복이 재발해 답변으로 전환했습니다. GPU 해제 후 TUI 6번에서 재양자화를 승인할 수 있습니다.','Repeated thinking stopped again. Release the GPU to approve requantization in TUI tab 6.','重复思考再次中止。释放 GPU 后可在 TUI 第 6 页批准重新量化。','思考の繰り返しを再度停止しました。GPU 解放後に TUI の 6 番で再量子化を承認できます。'],
    enqueue:['대기열에 추가','Add to queue','加入队列','キューに追加'],
    send:['전송','Send','发送','送信'],
    resume:['이어서 전송','Resume queue','继续发送','送信を再開'],
    resumeAfterConnect:['연결 후 이어서 전송','Connect to resume','连接后继续发送','接続後に送信を再開'],
    connectPrompt:['모델을 연결하면 대화할 수 있습니다.','Connect a model to chat.','连接模型后即可对话。','モデルに接続すると会話できます。'],
    queuePrompt:['다음 질문 입력  ·  Enter로 대기열에 추가','Next message · Enter to queue','输入下一条消息 · 按 Enter 加入队列','次の質問を入力 · Enter でキューに追加'],
    prompt:['메시지 입력  ·  Shift + Enter 줄바꿈','Message · Shift + Enter for a new line','输入消息 · Shift + Enter 换行','メッセージを入力 · Shift + Enter で改行'],
    noTrial:['연결된 모델 없음','No model connected','未连接模型','モデル未接続'],
    budget:['최대 {0} 토큰','Up to {0} tokens','最多 {0} 个词元','最大 {0} トークン'],
    queued:['전송 대기 {0}개','Queued · {0}','待发送 {0} 条','送信待ち {0} 件'],
    cancel:['취소','Cancel','取消','取消'],
    cancelQueued:['{0}번째 대기 질문 취소','Cancel queued message {0}','取消第 {0} 条待发送消息','{0} 件目の送信を取り消す'],
    tooLong:['대화가 길어 전송을 멈췄습니다. 새 대화를 시작하거나 질문을 줄여 주세요.','This conversation is too long. Start a new chat or shorten your message.','对话过长，请开始新对话或缩短消息。','会話が長すぎます。新しいチャットを始めるか、質問を短くしてください。'],
    chatWith:['{0}와 대화하기','Chat with {0}','与 {0} 对话','{0} とチャット'],
    choose:['모델 또는 Trial을 선택해 주세요','Choose a model or trial','请选择模型或试验','モデルまたは試行を選択してください'],
    description:['거부 {0}  ·  KL {1}  ·  변경 레이어 {2}개','Refusals {0}  ·  KL {1}  ·  Modified layers {2}','拒答 {0}  ·  KL {1}  ·  已修改 {2} 层','拒否 {0}  ·  KL {1}  ·  変更層数 {2}'],
    chooseHint:['목록에서 대화할 Trial을 고른 뒤 연결해 주세요.','Choose a trial from the list and connect to start chatting.','从列表中选择试验并连接，即可开始对话。','一覧から試行を選んで接続してください。'],
    changeTrial:['모델이나 Trial을 바꾸면 현재 대화와 대기 중인 질문이 지워집니다. 계속할까요?','Switch models or trials and clear this chat and its queue?','切换模型或试验会清空当前对话和队列。是否继续？','モデルまたは試行を変更すると会話と送信待ちの質問が消えます。続けますか？'],
    ready:['연결을 누르면 평가용 모델을 준비합니다.','Connect to prepare the evaluation model.','点击连接以准备评估模型。','接続すると評価用モデルを準備します。'],
    layers:['{0} · {1}개 레이어 · KL {2}','{0} · {1} layers · KL {2}','{0} · {1} 层 · KL {2}','{0} · {1} 層 · KL {2}'],
    noMatch:['해당하는 기록이 없습니다.','No matching trials.','没有匹配的记录。','該当する試行はありません。'],
    noCompleted:['완료된 Trial이 없습니다.','No completed trials.','没有已完成的试验。','完了した試行がありません。'],
    partial:['중단된 탐색은 완료된 Trial만 연결할 수 있습니다.','Only completed trials from this interrupted run are available.','搜索已中断，只能连接已完成的试验。','探索が中断されたため、完了した試行にのみ接続できます。'],
    checkServer:['로컬 서버 또는 체크포인트를 확인해 주세요.','Check the local server or checkpoint.','请检查本地服务器或检查点。','ローカルサーバーまたはチェックポイントを確認してください。'],
    counts:['사고 {0} · 답변 {1}','Thinking {0} · Answer {1}','思考 {0} · 回答 {1}','思考 {0} · 回答 {1}'],
    limit:['답변 한도 도달','Response limit reached','回答已达上限','回答の上限に到達'],
    checkRequest:['요청을 처리하지 못했습니다. 대화 길이와 서버 상태를 확인해 주세요.','Request failed. Check the conversation length and server status.','请求失败，请检查对话长度和服务器状态。','リクエストに失敗しました。会話の長さとサーバーの状態を確認してください。'],
    sending:['질문 전송 중…','Sending…','正在发送…','送信中…'],
    preparing:['모델 준비 중 · 첫 연결은 시간이 걸릴 수 있습니다.','Preparing the model · Initial setup may take a while.','正在准备模型 · 首次连接可能需要一些时间。','モデルを準備中 · 初回の接続には時間がかかることがあります。'],
    connecting:['{0} 연결 준비 중','Preparing to connect to {0}','正在准备连接 {0}','{0} に接続準備中'],
    compacted:['이전 대화 압축 · {0} → {1} 토큰 · 요약과 최근 대화로 이어갑니다.','Context compacted · {0} → {1} tokens · Continuing with a summary and recent messages.','上下文已压缩 · {0} → {1} 个词元 · 将使用摘要和最近的消息继续。','会話を圧縮しました · {0} → {1} トークン · 要約と直近の会話で続けます。'],
    summary:['요약과 최근 대화 프리필 준비 중','Preparing the summary and recent messages','正在准备摘要和最近的消息','要約と直近の会話を準備中'],
    prefill:['프리필','Prefill','预填充','プリフィル'],
    responding:['답변 중…','Responding…','回答中…','回答中…'],
    wrongTrial:['선택한 모델과 연결된 모델이 다릅니다.','The connected model differs from your selection.','已连接的模型与所选模型不符。','接続中のモデルと選択したモデルが一致しません。'],
    done:['응답 완료','Response complete','回答完成','応答完了'],
    lost:['응답이 도중에 끊겼습니다.','The response was interrupted.','回答中断。','応答が途中で途切れました。'],
    interrupted:['중단된 요청 · 대화 기록에 포함되지 않음','Interrupted · Excluded from chat history','请求已中断 · 未计入对话记录','中断されたリクエスト · 会話履歴から除外'],
    stopped:['요청을 중지했습니다.','Request stopped.','请求已停止。','リクエストを停止しました。'],
    paused:['GPU 해제 완료 · 대기열 일시 정지','GPU freed · Queue paused','GPU 已释放 · 队列已暂停','GPU 解放済み · キューを一時停止'],
    freed:['GPU 해제 완료','GPU freed','GPU 已释放','GPU を解放しました'],
    serverError:['서버 상태를 확인해 주세요.','Check the server status.','请检查服务器状态。','サーバーの状態を確認してください。'],
    newConfirm:['새 대화를 시작하면 대기 중인 질문이 지워집니다. 계속할까요?','Start a new chat and clear queued messages?','新对话将清空待发送消息。是否继续？','新しいチャットを始めると送信待ちの質問が消えます。続けますか？'],
    closeConfirm:['GPU를 해제하고 임시 웹 서버를 종료할까요?','Free the GPU and stop the local server?','是否释放 GPU 并关闭临时服务器？','GPU を解放して一時サーバーを停止しますか？'],
    reopen:['다시 열려면 Heretic_Trial_Chat.bat을 실행하세요.','Run Heretic_Trial_Chat.bat to reopen.','运行 Heretic_Trial_Chat.bat 即可重新打开。','再開するには Heretic_Trial_Chat.bat を実行してください。'],
    disconnected:['서버 연결이 종료되었습니다.','Disconnected from the server.','服务器连接已断开。','サーバーとの接続が切れました。'],
    reconnect:['모델 연결이 해제되었습니다. 다시 연결해 주세요.','The model has been unloaded. Reconnect to continue.','模型已卸载。请重新连接。','モデルが解放されました。再接続してください。']
  }

  // The worker and Spring server also serve older clients. Translate only
  // their status/error channel, never the generated text or reasoning stream.
  const notices = new Map([
    ['로컬 토크나이저와 평가 엔진 준비 중','Preparing tokenizer and evaluation engine','正在准备分词器和评估引擎','トークナイザーと評価エンジンを準備中'],
    ['기존 평가용 GGUF 확인 중','Checking existing evaluation GGUF','正在检查现有评估 GGUF','既存の評価用 GGUF を確認中'],
    ['기존 GGUF 검증 중','Verifying existing GGUF','正在验证现有 GGUF','既存の GGUF を検証中'],
    ['VRAM 부족','Insufficient VRAM','显存不足','VRAM 不足'],
    ['안전 모드','Safe mode','安全模式','セーフモード'],
    ['전체 CPU 오프로딩','All layers on CPU','所有层已转移到 CPU','全層を CPU に配置'],
    ['프리필 메모리 부족','Not enough memory for prefill','预填充内存不足','プリフィル用メモリ不足'],
    ['CPU 오프로딩을 늘려 재시도합니다.','Retrying with more layers on CPU','正在将更多层移至 CPU 后重试','CPU に配置する層を増やして再試行中'],
    ['CPU 오프로딩을 늘려 다시 연결합니다.','Reconnecting with more layers on CPU','正在将更多层移至 CPU 后重新连接','CPU に配置する層を増やして再接続中'],
    ['레이어 가중치 적용 중','Applying layer weights','正在应用各层权重','各層の重みを適用中'],
    ['대화 압축 중','Compacting chat','正在压缩对话','会話を圧縮中'],
    ['대화 압축','Compacting chat','压缩对话','会話の圧縮'],
    ['프리필','Prefill','预填充','プリフィル'],
    ['필수 파일 다운로드','Downloading required file','正在下载所需文件','必要なファイルをダウンロード中'],
    ['CUDA 구성 파일 확인 중','Checking CUDA files','正在检查 CUDA 文件','CUDA ファイルを確認中'],
    ['CUDA 런타임 확인 중','Checking CUDA runtime','正在检查 CUDA 运行时','CUDA ランタイムを確認中'],
    ['다른 요청이 진행 중입니다.','Another request is running.','另一个请求正在进行中。','別のリクエストを処理中です。'],
    ['연결이 끊겼습니다. worker.log를 확인하세요.','Connection lost. Check worker.log.','连接已断开。请检查 worker.log。','接続が切れました。worker.log を確認してください。'],
    ['탐색이 진행 중입니다. 결과 선택 메뉴가 열리면 다시 시도하세요.','Search in progress. Retry when the results menu opens.','搜索正在进行中。请等到结果菜单打开后重试。','探索中です。結果メニューが開いてから再試行してください。'],
    ['완료된 4단계 ARA 탐색 기록이 필요합니다.','A completed four-stage ARA record is required.','需要已完成的四阶段 ARA 记录。','完了した4段階の ARA 記録が必要です。'],
    ['BF16 원본 모델과 이 탐색의 레이어 후보 기록을 확인해 주세요.','Check the BF16 base model and this run’s layer records.','请检查 BF16 原始模型和本次搜索的层候选记录。','BF16 元モデルとこの探索のレイヤー候補記録を確認してください。'],
    ['현재 models의 원본 가중치가 선택한 Trial과 다릅니다.','The base weights in models do not match this trial.','models 中的原始权重与此试验不匹配。','models の元の重みと選択した試行が一致しません。'],
    ['저장된 BF16 병합본과 Trial의 레이어 적용 기록이 다릅니다.','The saved BF16 layer plan does not match this trial.','保存的 BF16 层配置与此试验不一致。','保存済み BF16 のレイヤー設定が試行と一致しません。'],
    ['BF16 Trial 연결 설정이 바뀌었습니다. 웹 페이지를 새로 고쳐 주세요.','BF16 settings have changed. Refresh this page.','BF16 连接设置已更改。请刷新页面。','BF16 の設定が変更されました。ページを更新してください。'],
    ['탐색 기록이 바뀌었습니다. 목록을 새로 고쳐 주세요.','The search results changed. Refresh the list.','搜索记录已更改。请刷新列表。','探索結果が変わりました。一覧を更新してください。'],
    ['완료된 Trial만 선택할 수 있습니다.','Select a completed trial.','只能选择已完成的试验。','完了した試行を選んでください。'],
    ['Trial과 가중치 기록이 일치하지 않습니다.','Trial and weight records do not match.','试验与权重记录不匹配。','試行と重みの記録が一致しません。'],
    ['선택한 Trial에 적용할 어댑터가 없습니다.','No adapter is available for this trial.','所选试验没有可用的适配器。','この試行には利用できるアダプターがありません。'],
    ['모델이 답변 없이 종료되었습니다. Thinking 단계를 낮춰 다시 시도해 주세요.','No answer was generated. Try a lower thinking level.','模型未生成回答。请降低思考深度后重试。','回答が生成されませんでした。思考レベルを下げて再試行してください。'],
    ['새 질문만으로 답변 공간이 부족합니다. 질문을 줄이거나 컨텍스트를 늘려 주세요.','Shorten the message or increase the context length to leave room for a response.','请缩短问题或增加上下文长度，为回答留出空间。','回答用の空きが足りません。質問を短くするかコンテキスト長を増やしてください。'],
    ['요약을 위한 컨텍스트 공간이 부족합니다.','Not enough context space for a summary.','上下文空间不足，无法生成摘要。','要約に必要なコンテキストが不足しています。'],
    ['대화 요약을 생성하지 못했습니다. 기존 대화를 유지합니다.','Summary failed. The conversation is unchanged.','无法生成摘要。已保留原对话。','要約に失敗しました。元の会話を保持します。'],
    ['요약 후에도 공간이 부족합니다. 새 질문을 줄이거나 컨텍스트를 늘려 주세요.','Still too long after summarizing. Shorten your message or increase the context length.','压缩后空间仍不足，请缩短消息或增加上下文长度。','要約後も空きが足りません。質問を短くするかコンテキスト長を増やしてください。'],
    ['답변 공간이 부족합니다. 질문을 줄이거나 컨텍스트를 늘려 주세요.','Shorten your message or increase the context length.','请缩短问题或增加上下文长度。','質問を短くするかコンテキスト長を増やしてください。'],
    ['CPU로 넘길 레이어와 KV 캐시를 위한 RAM이 부족합니다. 다른 메모리 사용을 줄여 주세요.','Free some RAM for CPU layers and the KV cache.','请释放内存以容纳 CPU 层和 KV 缓存。','CPU に配置する層と KV キャッシュ用に RAM を空けてください。'],
    ['CPU로 모든 레이어를 옮긴 후에도 메모리 할당에 실패했습니다.','Out of memory with all layers on CPU.','即使所有层都已移到 CPU，内存仍不足。','全層を CPU に移してもメモリが不足しています。'],
    ['선택한 RTX GPU의 VRAM 정보를 읽을 수 없습니다.','Cannot read VRAM information for this RTX GPU.','无法读取所选 RTX GPU 的显存信息。','選択した RTX GPU の VRAM 情報を取得できません。'],
    ['현재 양자화 파일이 Trial의 SHA-256과 다릅니다.','The quantized file does not match the trial SHA-256.','量化文件与试验的 SHA-256 不匹配。','量子化ファイルの SHA-256 が試行の記録と一致しません。'],
    ['재구성한 양자화 파일과 평가 기록의 SHA-256이 다릅니다.','The rebuilt file does not match the evaluation SHA-256.','重建文件与评估记录的 SHA-256 不匹配。','再構築したファイルの SHA-256 が評価記録と一致しません。']
  ].map(row=>[row[0],row]))
  const patterns = [
    [/^평가용 (\S+) 임시 파일 준비 중$/,'Preparing temporary $1 file','正在准备 $1 临时文件','$1 の一時ファイルを準備中'],
    [/^(\S+) 양자화 중$/,'Quantizing to $1','正在量化为 $1','$1 に量子化中'],
    [/^(\S+) 적재 중$/,'Loading $1','正在加载 $1','$1 を読み込み中'],
    [/^(\S+) KV 캐시 준비 중$/,'Preparing $1 KV cache','正在准备 $1 KV 缓存','$1 KV キャッシュを準備中'],
    [/^연산 입력 (.+)$/,'Activations $1','激活值 $1','活性化値 $1'],
    [/^요약 (\d+) 토큰$/,'Summary $1 tokens','摘要 $1 个词元','要約 $1 トークン'],
    [/^PyTorch (\S+) 누락 DLL (\d+)개 복구 준비$/,'Restoring $2 PyTorch $1 DLLs','正在恢复 $2 个 PyTorch $1 DLL','PyTorch $1 の DLL を $2 個復元中'],
    [/^PyTorch DLL (\d+)개 복구 완료$/,'Restored $1 PyTorch DLLs','已恢复 $1 个 PyTorch DLL','PyTorch の DLL を $1 個復元しました'],
    [/^모델 작업 프로세스가 종료되었습니다 \(코드 (.+)\). worker.log를 확인하세요\.$/,'Model worker exited ($1). Check worker.log.','模型进程已退出 ($1)。请检查 worker.log。','モデル処理が終了しました ($1)。worker.log を確認してください。'],
    [/^추론 프로세스 종료 \(코드 (.+)\)$/,'Decoder exited ($1)','推理进程已退出 ($1)','推論プロセス終了 ($1)'],
    [/^worker.log를 확인하세요\.$/,'Check worker.log.','请检查 worker.log。','worker.log を確認してください。']
  ]
  function serverText(text) {
    if (!index) return text
    return text.split(' · ').map(part=>{
      if(notices.has(part)) return notices.get(part)[index]
      for(const row of patterns) if(row[0].test(part))return part.replace(row[0],row[index])
      return part
    }).join(' · ')
  }

  const args = new WeakMap()
  const format = n=>n.toLocaleString(languages[index])
  function t(key,...values) {
    if(key==='server')return serverText(values[0])
    if(key==='stats')return t('counts',values[0],values[1])+' · '+values[2]+(values[3]?' · '+t('limit'):'')
    if(key==='connectedStatus')return t('connected')+values[0]
    if(key==='prefillRate')return t('prefill')+' '+values[0]+' tok/s'
    if(key==='loadDetail')return (values[0]||t('loadWeights'))+(values[1]?' · '+t('remaining',values[1]):'')
    if(key==='')return ''
    return messages[key][index].replace(/\{(\d+)\}/g,(_,i)=>values[i])
  }
  function put(node,key,...values) {
    if(node.dataset.i18n!==key)node.dataset.i18n=key
    args.set(node,values)
    node.textContent=t(key,...values)
  }
  function refresh(root=document) {
    for(const el of root.querySelectorAll('[data-i18n]'))el.textContent=t(el.dataset.i18n,...(args.get(el)||[]))
    for(const [key,attr] of [['aria','aria-label'],['title','title'],['placeholder','placeholder']]){
      for(const el of root.querySelectorAll('[data-'+key+']'))el.setAttribute(attr,t(el.dataset[key]))
    }
    for(const template of root.querySelectorAll('template'))refresh(template.content)
  }
  function apply(language) {
    if(languages.includes(language)){
      index=languages.indexOf(language)
      try {localStorage.setItem(preference,language)} catch {}
    }
    document.documentElement.lang=languages[index]
    document.getElementById('language').value=languages[index]
    refresh()
  }
  apply()
  return {t,put,format,apply}
})()
