// SPDX-License-Identifier: AGPL-3.0-or-later
import {readFileSync, writeFileSync, renameSync} from 'node:fs'

export const languages = ['ko','en','zh-CN','ja']
export const names = ['한국어','English','简体中文','日本語']
const preference = new URL('./locale.json',import.meta.url)

export function readLanguage() {
  try {
    const saved=JSON.parse(readFileSync(preference,'utf8')).language
    if (languages.includes(saved)) return saved
  } catch { /* First launch or invalid preferences. */ }
  return 'ko'
}

export function saveLanguage(language) {
  if (!languages.includes(language)) throw new RangeError('Unknown locale')
  const pending=new URL('./locale.json.'+process.pid+'.tmp', import.meta.url)
  writeFileSync(pending, JSON.stringify({language})+'\n','utf8')
  renameSync(pending,preference)
}

// Keep the four translations of each label together, in languages order.
// Format variables are positional so translations can change the word order.
const strings = {
  missingModel:['원본 모델을 models 폴더에 넣어 주세요.','Place the original model in the models folder.','请将原始模型放入 models 文件夹。','元のモデルを models フォルダーに入れてください。'],
  checkModelFile:['확인할 파일','Check file','请检查文件','確認するファイル'],
  quantTab:['양자화','Quantize','量化','量子化'],
  serveTab:['서빙','Serve','服务','サーバー'],
  toolKeys:['↑↓ 항목  ←→ 변경  Enter 선택  Esc 뒤로','↑↓ Navigate  ←→ Change  Enter Select  Esc Back','↑↓ 导航  ←→ 更改  Enter 选择  Esc 返回','↑↓ 項目  ←→ 変更  Enter 選択  Esc 戻る'],
  compact:['개요|기록|로그|설정|양자화|서빙','Home|Runs|Logs|Setup|Quant|Web','概览|记录|日志|设置|量化|服务','概要|履歴|ログ|設定|量子化|Web'],
  modelSource:['입력 모델','Source','输入模型','入力モデル'],
  qFormat:['형식','Format','格式','形式'],
  qFilename:['파일 이름','File name','文件名','ファイル名'],
  qMeasure:['가중치 민감도 측정','Measure weight sensitivity','测量权重敏感度','重み感度を測定'],
  qRebuild:['민감도 재측정 후 재양자화','Remeasure and requantize','重新测量并量化','感度を再測定して再量子化'],
  qRepairHint:['기존 민감도 참고 · 원본 safetensors 사용 · 형식 유지','Use prior sensitivity and source safetensors. Keep format.','参考原敏感度，用源 safetensors 保持格式。','既存の感度と元の safetensors を使い形式を維持します。'],
  qRepairKeys:['Y 승인   Esc 취소','Y Approve   Esc Cancel','Y 批准   Esc 取消','Y 承認   Esc 取消'],
  qRetire:['품질 개선 시 기존 GGUF와 JSON 영구 삭제','Permanently delete old GGUF and JSON only if quality improves','仅质量提升时永久删除原 GGUF 和 JSON','品質が改善した場合のみ旧 GGUF と JSON を完全削除'],
  qGate:['KL·답변 Top-1 중 하나 이상 개선, 둘 다 악화 없음','Improve KL or answer top-1 with no regression in either','KL 或回答 Top-1 至少一项改善，两项均不得退步','KL・回答 Top-1 の一方以上が改善し、両方とも悪化なし'],
  qKept:['기존 파일 유지 · 개선 기준 미충족','Original kept · quality gate not met','保留原文件 · 未达到改善条件','改善条件を満たさず元のファイルを保持'],
  qLoops:['반복 {0}회   R 재양자화 검토','{0} loops   R Review rebuild','重复 {0} 次   R 查看重新量化','繰り返し {0} 回   R 再量子化の確認'],
  qApproval:['교체 승인 화면 열기','Review replacement','确认替换','置き換えを確認'],
  qExport:['GGUF로 양자화','Export GGUF','量化为 GGUF','GGUF に量子化'],
  qCal:['65,536토큰 보정 · 동일 용량 후보를 답변 KL로 비교','65,536 calibration tokens · compare equal-size plans by answer KL','65,536 个校准词元 · 按回答 KL 比较同等大小的方案','65,536 トークンで補正 · 同容量の候補を回答 KL で比較'],
  qFixed:['선택한 형식으로 직접 저장합니다.','Direct export in the selected format.','直接按所选格式保存。','選択した形式で直接保存します。'],
  qCancel:['양자화 중단','Cancel job','停止量化','量子化を中止'],
  qBusy:['진행 중인 작업을 마치고 웹 모델을 해제하세요.','Finish the current job and unload the chat model.','请完成当前任务并卸载聊天模型。','処理を完了し、モデルを解放してください。'],
  qMissing:['입력 모델이 없습니다.','No input model','无输入模型','入力モデルがありません'],
  qDone:['작업 완료','Job complete','任务完成','処理完了'],
  qStop:['중단됨','Stopped','已停止','停止しました'],
  qEdit:['Ctrl+U 지우기  Enter 저장  Esc 취소','Ctrl+U Clear  Enter Save  Esc Cancel','Ctrl+U 清空  Enter 保存  Esc 取消','Ctrl+U クリア  Enter 保存  Esc 取消'],
  qRunning:['C 중단 요청   3 전체 로그','C Cancel job   3 All logs','C 停止任务   3 全部日志','C 中止   3 全ログ'],
  qConfirm:['Enter 확인   Esc 취소','Enter Confirm   Esc Cancel','Enter 确认   Esc 取消','Enter 確認   Esc キャンセル'],
  chatModel:['테스트 대상','Test model','测试模型','テスト対象'],
  chatStart:['서버 켜기','Start server','启动服务器','サーバー起動'],
  chatStop:['서버 끄기','Stop server','关闭服务器','サーバー停止'],
  chatOpen:['웹 채팅 열기','Open web chat','打开网页聊天','チャットを開く'],
  chatShutdown:['서버를 끄면 대화가 중단되고 모델이 해제됩니다.','Stopping ends active chats and unloads the model.','关闭后将中断对话并卸载模型。','会話を中断しモデルを解放します。'],
  chatHint:['웹에서 연결하기를 누르면 모델을 불러옵니다.','Use Connect in the browser to load the model.','在网页中单击连接以加载模型。','ブラウザで接続を押すとモデルを読み込みます。'],
  chatOld:['이전 버전 · 서버를 껐다 켜면 GGUF가 활성화됩니다.','Old server · restart to enable GGUF.','旧版本 · 重启服务器以启用 GGUF。','旧版 · 再起動で GGUF が有効になります。'],
  chatAlive:['서버 실행 중','Server online','服务器运行中','稼働中'],
  chatIdle:['서버 꺼짐','Server offline','服务器已关闭','停止中'],
  chatOther:['다른 프로젝트가 포트를 사용 중입니다.','Port in use by another project.','其他项目正在使用该端口。','別のプロジェクトがポートを使用中です。'],
  chatLoaded:['모델 연결됨','Model loaded','模型已加载','モデル接続済み'],
  chatEmpty:['모델 미연결','No model loaded','未加载模型','未接続'],
  chatPick:['Trial 목록','Trial list','试验列表','試行一覧'],
  toolWorking:['처리 중…','Working…','处理中…','処理中…'],
  qTarget:['목표','Target','目标','目標'],
  qFailed:['작업 실패 · 3번 로그를 확인하세요.','Job failed · See logs in tab 3.','任务失败 · 请查看第 3 页的日志。','処理失敗 · 3 のログを確認してください。'],
  overview:['개요','Overview','概览','概要'],
  history:['Trial 기록','Trials','试验记录','試行履歴'],
  wheel:['휠 스크롤','Wheel scroll','滚轮滚动','ホイールで移動'],
  webChat:['웹 채팅','Web chat','网页聊天','Web チャット'],
  chatFormat:['웹 채팅은 양자화한 4단계 ARA 기록을 지원합니다.','Web chat requires a quantized 4-stage ARA run.','网页聊天需要量化的四阶段 ARA 记录。','Web チャットには量子化済みの 4 段階 ARA 記録が必要です。'],
  chatOpening:['Trial #{0} 웹 채팅 여는 중…','Opening chat for Trial #{0}…','正在打开试验 #{0} 的聊天…','試行 #{0} のチャットを開いています…'],
  chatOpened:['웹에서 Trial #{0} 연결을 누르세요.','Connect Trial #{0} in the browser.','请在网页中连接试验 #{0}。','ブラウザーで試行 #{0} に接続してください。'],
  chatFailed:['웹 채팅을 열지 못했습니다. 실행 로그를 확인하세요.','Could not open web chat. See logs.','无法打开网页聊天，请查看日志。','Web チャットを開けません。ログを確認してください。'],
  logs:['실행 로그','Logs','运行日志','ログ'],
  settings:['설정','Settings','设置','設定'],
  preview:['미리보기','Preview','预览','プレビュー'],
  attempt:['그래도 모델 재현 시도','Try to reproduce the model anyway','仍然尝试复现模型','そのままモデルの再現を試す'],
  sufficientRam:['충분한 RAM 필요','requires sufficient RAM','需要足够的内存','十分な RAM が必要'],
  language:['표시 언어','Display language','显示语言','表示言語'],
  languageHint:['메뉴와 상태 표시 언어를 선택하세요.','Choose the language for menus and status updates.','选择菜单和状态信息的显示语言。','メニューとステータスの表示言語を選択します。'],
  languageScope:['모델과 평가 문항, 원본 로그는 그대로 유지됩니다.','Model, evaluation prompts and original logs stay unchanged.','模型、评估题目和原始日志保持不变。','モデル、評価用の設問、元のログは変更されません。'],
  languageAuto:['선택한 언어는 다음 실행에도 적용됩니다.','Your selection is saved for the next launch.','下次启动时将使用所选语言。','次回の起動時にも選んだ言語が使われます。'],
  languageSaved:['언어를 저장했습니다.','Language saved.','语言设置已保存。','言語設定を保存しました。'],
  languageFailed:['언어를 저장하지 못했습니다. 이번 실행에만 적용합니다.','Could not save. Language applies to this session only.','保存失败。语言仅在本次运行中生效。','保存できませんでした。今回のみ適用します。'],
  active:['사용 중','Active','当前使用','使用中'],
  ko:['한국어','Korean','韩语','韓国語'],
  en:['영어','English','英语','英語'],
  'zh-CN':['중국어 간체','Simplified Chinese','简体中文','中国語（簡体字）'],
  ja:['일본어','Japanese','日语','日本語'],
  languageKeys:['↑↓ 언어 선택   Enter 적용   Esc 개요','↑↓ Select   Enter Apply   Esc Overview','↑↓ 选择语言   Enter 应用   Esc 概览','↑↓ 言語選択   Enter 適用   Esc 概要'],
  small:['창을 60열 × 15행 이상으로 넓혀 주세요.','Resize the terminal to at least 60 × 15.','请将窗口调整到至少 60 列 × 15 行。','画面を 60 列 × 15 行以上に広げてください。'],
  tty:['Windows 터미널에서 실행하세요.','Open this app in Windows Terminal.','请在 Windows 终端中运行。','Windows ターミナルで実行してください。'],
  attention:['확인 필요','Check logs','需要检查','要確認'],
  connecting:['연결 중','Connecting','连接中','接続中'],
  observer:['읽기 전용','Read only','只读','読み取り専用'],
  waiting:['입력 대기','Awaiting input','等待输入','入力待ち'],
  running:['실행 중','Running','运行中','実行中'],
  done:['완료','Done','已完成','完了'],
  idle:['대기','Idle','待机','待機中'],
  safe:['안전 모드','Safe mode','安全模式','セーフモード'],
  originalWindow:['결과 선택은 원래 창에서','Select results in the original window','请在原窗口选择结果','元の画面で結果を選択'],
  reading:['상태를 읽고 있습니다…','Reading status…','正在读取状态…','状態を取得中…'],
  trial:['Trial','Trial','试验','試行'],
  finished:['탐색 완료','Search complete','搜索完成','探索完了'],
  progress:['탐색 현황','Search progress','搜索进度','探索状況'],
  preparing:['탐색 준비','Preparing search','准备搜索','探索準備中'],
  saved:['체크포인트 저장됨','Checkpoint saved','检查点已保存','チェックポイント保存済み'],
  startHint:['새 탐색을 시작하세요','Start a new search','请开始新搜索','新しい探索を開始してください'],
  current:['현재 Trial','Current trial','当前试验','現在の試行'],
  runningElsewhere:['원래 창에서 실행 중','Running in the original window','正在原窗口运行','元の画面で実行中'],
  elapsed:['경과','Elapsed','已用','経過'],
  remaining:['남은 시간','Time left','剩余时间','残り時間'],
  eta:['완료 예정','ETA','预计完成','完了予定'],
  staged:['4단계 ARA','4-stage ARA','四阶段 ARA','4 段階 ARA'],
  layerwise:['레이어별 ARA','Layerwise ARA','逐层 ARA','層別 ARA'],
  stage:['단계','Stage','阶段','段階'],
  stage1:['구간 탐색','Layer ranges','层区间搜索','層範囲の探索'],
  stage2:['투영 비교','Projections','投影比较','射影の比較'],
  stage3:['ARA 재최적화','ARA refit','ARA 再优化','ARA 再最適化'],
  stage4:['층별 조정','Layer tuning','逐层微调','層別調整'],
  short1:['구간','Ranges','区间','範囲'],
  short2:['투영','Proj.','投影','射影'],
  short3:['ARA','ARA','ARA','ARA'],
  short4:['조정','Tuning','微调','調整'],
  best:['우선 후보','Best eligible','首选结果','最有力候補'],
  none:['기준을 통과한 후보가 없습니다.','No eligible trials yet.','暂无符合条件的试验。','条件を満たす試行なし'],
  baseline:['원본','Base','原始','元モデル'],
  baselineCount:['기준 거부','Base refusals','原始拒答数','元の拒否数'],
  refused:['거부 문항','Refusals','拒答数','拒否数'],
  kl:['KL 다이버전스','KL divergence','KL 散度','KL ダイバージェンス'],
  baseRate:['원본 거부율','Base refusal rate','原始拒答率','元の拒否率'],
  qualified:['기준 통과','Eligible trials','符合条件','条件を満たす試行'],
  changedLayers:['적용 레이어','Layers changed','已修改层数','変更した層'],
  layers:['층 수','Layers','层数','層数'],
  layerCount:['{0}층','{0} layers','{0} 层','{0} 層'],
  count:['거부','Refused','拒答','拒否'],
  rate:['거부율','Rate','拒答率','拒否率'],
  parent:['기준','Parent','来源','元の試行'],
  duration:['소요','Duration','耗时','所要時間'],
  limit:['KL 기준','KL test','KL 标准','KL 判定'],
  pass:['통과','Pass','达标','合格'],
  over:['초과','Over','超标','超過'],
  leading:['우선','Best','首选','最有力'],
  pending:['후보 대기','Awaiting results','等待结果','候補待ち'],
  latest:['최근','Latest','最近','直近'],
  recent:['최근 평가','Recent trials','最近的试验','直近の試行'],
  first:['첫 평가 완료 후 표시됩니다.','Waiting for the first result.','等待首次评估结果。','初回の評価結果を待っています。'],
  trend:['거부율 추이','Refusal rate','拒答率趋势','拒否率の推移'],
  lastN:['최근 {0}회','Last {0}','最近 {0} 次','直近 {0} 回'],
  passedKL:['KL 통과','KL passed','KL 达标','KL 合格'],
  noResults:['아직 완료된 Trial이 없습니다.','No completed trials yet.','尚无已完成的试验。','完了した試行はありません。'],
  live:['실시간','Live','实时','ライブ'],
  events:['주요 이벤트','Highlights','重要事件','主なイベント'],
  allLogs:['전체 출력','All output','全部输出','すべての出力'],
  alerts:['경고 및 오류','Warnings & errors','警告和错误','警告とエラー'],
  filter:['필터 변경','Filter','筛选','フィルター'],
  emptyAlerts:['경고 또는 오류가 없습니다.','No warnings or errors.','没有警告或错误。','警告やエラーはありません。'],
  emptyEvents:['새 이벤트를 기다리는 중입니다.','Waiting for events.','正在等待新事件。','イベントを待っています。'],
  lines:['{0}줄','{0} lines','{0} 行','{0} 行'],
  navKeys:['1 개요   2 기록   3 로그   4 설정','1 Overview   2 Trials   3 Logs   4 Settings','1 概览   2 记录   3 日志   4 设置','1 概要   2 履歴   3 ログ   4 設定'],
  stopKey:['Ctrl+C 중단 요청','Ctrl+C Stop','Ctrl+C 停止','Ctrl+C 停止'],
  quitKey:['Q 관찰 종료','Q Close','Q 关闭','Q 閉じる'],
  goKeys:['←→ 선택   Enter 실행   4 설정   Q 종료','←→ Select   Enter Run   4 Settings   Q Exit','←→ 选择   Enter 运行   4 设置   Q 退出','←→ 選択   Enter 実行   4 設定   Q 終了'],
  editKeys:['Enter 입력   Esc 취소   F3 로그','Enter Submit   Esc Cancel   F3 Logs','Enter 提交   Esc 取消   F3 日志','Enter 確定   Esc キャンセル   F3 ログ'],
  folderKey:['Tab 폴더 완성','Tab Complete path','Tab 补全路径','Tab パス補完'],
  chooseKeys:['↑↓ 선택   Enter 확인   Esc 취소','↑↓ Select   Enter Confirm   Esc Cancel','↑↓ 选择   Enter 确认   Esc 取消','↑↓ 選択   Enter 確定   Esc キャンセル'],
  checkKey:['Space 체크','Space Toggle','Space 勾选','Space 切替'],
  histKeys:['↑↓ 이동   K {0}   B 우선 후보   End 최근   Esc 개요','↑↓ Move   K {0}   B Best   End Latest   Esc Back','↑↓ 移动   K {0}   B 首选   End 最新   Esc 返回','↑↓ 移動   K {0}   B 最有力   End 最新   Esc 戻る'],
  all:['전체 보기','All','全部','すべて'],
  onlyKL:['KL 통과만','Eligible','仅达标','合格のみ'],
  logKeys:['F 필터   ↑↓ 이동   PgUp/PgDn 페이지   End 실시간   Esc 개요','F Filter   ↑↓ Scroll   PgUp/PgDn Page   End Live   Esc Back','F 筛选   ↑↓ 移动   PgUp/PgDn 翻页   End 实时   Esc 返回','F 絞込   ↑↓ 移動   PgUp/PgDn ページ   End 最新   Esc 戻る'],

  resume:['Resume  이어하기','Resume','继续','再開'],
  start:['Start  새 탐색','Start new search','新建搜索','新規探索'],
  exit:['Exit  종료','Exit','退出','終了'],
  keepRunning:['계속 실행','Keep running','继续运行','実行を継続'],
  stop:['중단 요청','Request stop','请求停止','停止を依頼'],
  keep:['취소하고 기록 유지','Cancel and keep history','取消并保留记录','キャンセルして記録を保持'],
  reset:['기록 초기화 후 새로 시작','Reset and start over','重置记录并重新开始','記録をリセットして再開'],
  stopPrompt:['실행을 중단할까요? 완료한 Trial은 유지됩니다.','Stop this run? Completed trials will be kept.','停止运行吗？已完成的试验将保留。','実行を停止しますか？完了した試行は保持されます。'],
  resetPrompt:['기존 기록과 후보를 휴지통에 옮기고 다시 시작할까요?','Move past trials and candidates to Recycle Bin?','将现有试验和候选项移至回收站后重新开始吗？','過去の試行と候補をごみ箱に移して再開しますか？'],
  monitorError:['상태 수집이 중단됐습니다. 로그를 확인하세요.','Status updates stopped. Check the logs.','状态更新已停止，请查看日志。','状態の更新が停止しました。ログを確認してください。'],
  checkpointError:['체크포인트를 읽을 수 없습니다.','Could not read the checkpoint.','无法读取检查点。','チェックポイントを読み取れません。'],
  stageStart:['{0}단계 시작','Stage {0} started','开始第 {0} 阶段','第 {0} 段階を開始'],
  newBest:['우선 후보 선정','First eligible trial','已选出首选结果','最初の候補を選定'],
  updatedBest:['우선 후보 갱신','New best trial','首选结果已更新','最有力候補を更新'],
  fewer:['{0}문항 감소','{0} fewer','减少 {0} 项','{0} 件減少'],
  selectResult:['탐색이 끝났습니다. 저장할 Trial을 선택하세요.','Search complete. Choose a trial to save.','搜索完成。请选择要保存的试验。','探索完了。保存する試行を選択してください。'],
  watching:['기존 실행 관찰 중   ·   입력과 원본 로그는 기존 창에서 확인하세요.','Monitoring. Use the original window for input and raw logs.','正在监控。请在原窗口输入和查看原始日志。','監視中です。入力と元のログは実行元の画面で確認してください。'],
  noResume:['저장된 기록이 없습니다. Start를 선택하세요.','No saved run. Choose Start new search.','没有已保存的记录。请选择新建搜索。','保存された記録はありません。新規探索を選択してください。'],
  starting:['Heretic 준비 중','Starting Heretic','正在启动 Heretic','Heretic 起動中'],
  restoring:['저장된 설정과 후보를 복구합니다.','Restoring settings and candidates.','正在恢复设置和候选项。','設定と候補を復元中です。'],
  newSearch:['새 탐색을 준비합니다.','Preparing a new search.','准备新搜索。','新しい探索を準備中です。'],
  exitCode:['종료 코드 {0}','Exit code {0}','退出代码 {0}','終了コード {0}'],
  ended:['작업이 종료되었습니다.','Run ended.','运行结束。','実行終了。'],
  seeLogs:['3번 탭에서 로그를 확인하세요.','See logs in tab 3.','请查看第 3 个标签页中的日志。','タブ 3 でログを確認してください。'],
  stopping:['중단 요청 처리 중','Stopping','正在停止','停止処理中'],
  stopMessage:['현재 연산이 끝나면 중단합니다.','Stopping after this operation.','当前操作完成后将停止。','現在の処理が完了すると停止します。'],
  badFolder:['폴더를 읽을 수 없습니다.','Cannot read folder.','无法读取文件夹。','フォルダーを読み取れません。'],
  noFolder:['일치하는 폴더가 없습니다.','No matching folder.','没有匹配的文件夹。','一致するフォルダーがありません。'],
  selectTrial:['적용할 Trial 선택','Select a trial to apply','选择要应用的试验','適用する試行を選択'],
  exportMode:['저장 방식 선택','Select an export method','选择导出方式','保存方法を選択'],
  outputPath:['새 폴더 또는 빈 폴더 경로','Path to a new or empty folder','新建或空文件夹的路径','新規または空のフォルダーのパス'],
  numberExtra:['추가할 Trial 수','Number of extra trials','追加试验次数','追加する試行数'],
  localSave:['로컬 폴더에 저장','Save to a local folder','保存到本地文件夹','ローカルフォルダーに保存'],
  upload:['Hugging Face에 업로드','Upload to Hugging Face','上传到 Hugging Face','Hugging Face にアップロード'],
  chat:['선택한 모델과 대화','Chat with this model','与所选模型对话','選択したモデルと会話'],
  benchmark:['벤치마크 실행','Run benchmarks','运行基准测试','ベンチマークを実行'],
  returnTrials:['Trial 선택으로 돌아가기','Back to trial selection','返回试验选择','試行選択に戻る'],
  runMore:['Trial 추가 실행','Run more trials','追加试验','試行を追加'],
  exitRun:['작업을 종료하고 처음으로','End run and return home','结束运行并返回首页','実行を終了してホームに戻る'],
  message:['메시지 입력','Your message','输入消息','メッセージを入力'],
  token:['Hugging Face 액세스 토큰','Hugging Face access token','Hugging Face 访问令牌','Hugging Face アクセストークン'],
  repo:['저장소 이름','Repository name','仓库名称','リポジトリ名'],
  benchmarks:['벤치마크 선택','Select benchmarks','选择基准测试','ベンチマークを選択'],
  visibility:['저장소 공개 범위','Repository visibility','仓库可见性','リポジトリの公開設定'],
  public:['공개','Public','公开','公開'],
  private:['비공개','Private','私有','非公開'],
  reproduce:['재현 정보 선택','Choose reproducibility details','选择复现信息','再現用の情報を選択'],
  reproFull:['설정, 패키지 버전, 시스템 정보','Settings, package versions and system information','设置、软件包版本和系统信息','設定、パッケージのバージョン、システム情報'],
  reproBasic:['설정과 패키지 버전','Settings and package versions','设置和软件包版本','設定とパッケージのバージョン'],
  reproNone:['재현 정보 제외','Omit reproducibility details','不添加复现信息','再現用の情報を追加しない'],
  action:['선택한 모델로 무엇을 할까요?','Choose an action for this model','选择对该模型的操作','このモデルに対する操作を選択'],
  compare:['원본 모델도 함께 평가할까요? 시간이 두 배로 늘어납니다.','Include the original model? This doubles the runtime.','同时评估原始模型吗？耗时将加倍。','元のモデルも評価しますか？時間が 2 倍になります。'],
  both:['두 모델 모두 평가','Benchmark both models','评估两个模型','両方のモデルを評価'],
  onlyModel:['선택한 모델만 평가','Benchmark only the selected model','仅评估所选模型','選択したモデルのみ評価'],
  merge:['LoRA 병합 후 전체 모델 저장','Merge LoRA and save the full model','合并 LoRA 并保存完整模型','LoRA を結合してモデル全体を保存'],
  adapter:['LoRA 어댑터만 저장','Save the LoRA adapter only','仅保存 LoRA 适配器','LoRA アダプターのみ保存'],
  precision:['거부율 평가와 최종 병합에 사용할 정밀도 선택','Choose precision for refusal scoring and final merge','选择拒答率评估和最终合并的精度','拒否率の評価と最終結合に使う精度を選択'],
  bf16:['원본   · 양자화 생략','Original   · No quantization','原始权重   · 不量化','元の重み   · 量子化なし'],
  cancel:['취소하고 종료','Cancel and exit','取消并退出','キャンセルして終了'],
  proceed:['진행 방식 선택','How would you like to proceed?','选择操作','操作を選択'],
  previous:['이전 결과 보기','Show previous results','查看上次结果','前回の結果を表示'],
  quantize:['평가용 모델 양자화','Quantizing evaluation model','量化评估模型','評価モデルを量子化中'],
  batch:['배치 크기 탐색','Batch size search','搜索批大小','バッチサイズ探索'],
  prefix:['응답 접두사 검사','Checking response prefix','检查回复前缀','応答の接頭辞を確認中'],
  prepareScores:['평가 데이터 준비','Preparing evaluation data','准备评估数据','評価データ準備中'],
  reference:['원본 KL 기준 분포 계산','Computing reference distribution','计算原始 KL 参考分布','元の KL 基準分布を計算中'],
  prepareAra:['ARA 후보 준비','Preparing ARA candidates','准备 ARA 候选项','ARA 候補の準備中'],
  weightCache:['{0} 캐시 적재','Loading {0} cache','加载 {0} 缓存','{0} キャッシュ読み込み中'],
  refusalBase:['거부율 기준 측정','Measuring baseline refusal rate','测量基准拒答率','基準拒否率を測定中'],
  eval:['거부율 평가','Refusal scoring','拒答率评估','拒否率評価'],
  generate:['응답 생성','Generating','生成回复','応答生成'],
  prompts:['{0}문항','{0} prompts','{0} 题','{0} 問'],
  prepareMerge:['병합 준비','Preparing merge','准备合并','結合準備中'],
  saveLora:['LoRA 저장','Saving LoRA','保存 LoRA','LoRA 保存中'],
  modelSaved:['저장 완료','Model saved','模型已保存','モデル保存完了'],
  calibrate:['ARA 보정','ARA calibration','ARA 校准','ARA 較正'],
  quantizing:['양자화','Quantizing','量化','量子化'],
  tensors:['{0} 텐서','{0} tensors','{0} 个张量','{0} テンソル'],
  restoreWeights:['가중치 복원','Restoring weights','恢复权重','重みの復元'],
  write:['가중치 저장 중','Writing weights','写入权重','重みを書き込み中'],
  klEval:['KL 평가','KL evaluation','KL 评估','KL 評価'],
  loading:['평가용 모델 적재','Loading evaluation model','加载评估模型','評価モデルを読み込み中'],
  applying:['레이어 조합 적용','Applying layer plan','应用层组合','層の組み合わせを適用'],
  layer:['{0}층','Layer {0}','第 {0} 层','第 {0} 層'],
  modeAttn:['어텐션','Attention','注意力','アテンション'],
  modeBoth:['어텐션 + MLP','Attention + MLP','注意力 + MLP','アテンション + MLP'],
  info:['정보','Info','信息','情報'],
  warn:['경고','Warn','警告','警告'],
  error:['오류','Error','错误','エラー'],
  raw:['원문','Raw','原文','原文'],
  save:['저장','Save','保存','保存'],
  bestTag:['우선','Best','首选','候補'],
  chosenBatch:['선택된 배치','Selected batch size','已选批大小','選択したバッチサイズ'],
}
export function translator(language) {
  const index = Math.max(0,languages.indexOf(language))
  return (key,...args) => strings[key][index].replace(/\{(\d+)\}/g,(_,i)=>String(args[i]))
}

export const stages = (t,short=false)=>[1,2,3,4].map(i=>t((short?'short':'stage')+i))

const prompts = new Map([
  ['Which trial do you want to use?', 'selectTrial'],
  ['How do you want to export the model?', 'exportMode'],
  ['Path to the folder:', 'outputPath'],
  ['How many additional trials do you want to run?', 'numberExtra'],
  ['Save the model to a local folder','localSave'],
  ['Upload the model to Hugging Face','upload'],
  ['Chat with the model','chat'],
  ['Benchmark the model','benchmark'],
  ['Return to the trial selection menu','returnTrials'],
  ['Run additional trials','runMore'],
  ['Exit program','exitRun'],
  ['User:','message'],
  ['Hugging Face access token:', 'token'],
  ['Name of repository:', 'repo'],
  ['Which benchmarks do you want to run?', 'benchmarks'],
  ['Should the repository be public or private?', 'visibility'],
  ['Public','public'], ['Private','private'],
  ['Which reproducibility information do you want to add?', 'reproduce'],
  ['Full: Settings, package versions, and system information','reproFull'],
  ['Basic: Settings and package versions','reproBasic'],
  ["Don't add any reproducibility information",'reproNone'],
  ['Benchmark both models','both'],
  ['How would you like to proceed?', 'proceed'],
  ['Show the results from the previous run','previous'],
  ['Attempt to reproduce the model anyway','attempt'],
  ['Continue the previous run','resume'],
  ['Ignore the previous run and start from scratch','reset'],
  ['취소하고 종료','cancel'],
])

const benchmarks = {
  AGIEval:['일반 능력 평가','General ability','综合能力','総合能力'],
  'BIG-Bench Hard (BBH)':['고난도 추론','Complex reasoning','复杂推理','複雑な推論'],
  CommonsenseQA:['상식 문답','Common sense Q&A','常识问答','常識に関する質問応答'],
  'EQ-Bench':['감성 지능','Emotional intelligence','情商','感情理解'],
  GSM8K:['수학 문장제','Math word problems','数学应用题','算数の文章題'],
  HellaSwag:['문장 완성','Sentence completion','句子补全','文章の補完'],
  IFEval:['지시 이행','Instruction following','指令遵循','指示への追従'],
  MMLU:['다분야 언어 이해','Multitask language understanding','多任务语言理解','多分野の言語理解'],
  'MMLU-Pro':['고난도 언어 이해','Advanced language understanding','高难度语言理解','高度な言語理解'],
  PIQA:['물리 상식','Physical reasoning','物理常识','物理的な常識'],
  WinoGrande:['문맥 추론','Contextual reasoning','语境推理','文脈推論'],
}
export function promptText(s,t,language) {
  if (prompts.has(s)) return t(prompts.get(s))
  if (s.startsWith('새 탐색의 거부율')) return t('precision')
  if (/^BF16\s+원본/.test(s)) return 'BF16   '+t('bf16')
  if (s.startsWith('What do you want to do')) return t('action')
  if (s.startsWith('Do you want to benchmark')) return t('compare')
  if (s.startsWith('Benchmark only the ')) return t('onlyModel')
  if (s.startsWith('Merge the LoRA')) return s.replace('Merge the LoRA and export the full model',t('merge'))
    .replace('requires sufficient RAM',t('sufficientRam'))
  if (s.startsWith('Export the LoRA')) return t('adapter')
  if (s.startsWith('[Trial ')) return s.replace('Trial',t('trial')).replace('우선 후보',t('best'))
    .replace('Refusals:',t('count')).replace('KL divergence:','KL')
  const name=s.split(': ',1)[0]
  if (Object.hasOwn(benchmarks,name)) return name+'   ·   '+benchmarks[name][languages.indexOf(language)]
  return s
}

// Worker events retain their original values. Resolve them when painting a frame.
export function phaseText(s,t) {
  if (typeof s==='function') return s(t)
  let m
  if ((m=s.match(/^Trial (\d+\/\d+).*레이어 조합 적용/))) return t('trial')+' '+m[1]+'   ·   '+t('applying')
  if ((m=s.match(/^거부율 평가\s*·\s*(\d+)문항/))) return t('eval')+'   ·   '+t('prompts',m[1])
  if ((m=s.match(/^BF16 응답 생성\s+(\d+\/\d+)/))) return 'BF16 '+t('generate')+'   '+t('prompts',m[1])
  if ((m=s.match(/^BF16 KL 평가\s+(\d+\/\d+)\s*층\s*·\s*(\d+)문항/)))
    return 'BF16 '+t('klEval')+'   '+t('layerCount',m[1])+'   ·   '+t('prompts',m[2])
  if ((m=s.match(/^ARA 재최적화\s+(\d+\/\d+)\s*·\s*(\d+)층 (attn|mlp|both)/)))
    return t('stage3')+' '+m[1]+'   ·   '+t('layer',m[2])+' '+(m[3]==='mlp'?'MLP':t(m[3]==='both'?'modeBoth':'modeAttn'))
  if ((m=s.match(/^([1-4])\/4\s+/))) return m[1]+'/4  '+t('stage'+m[1])
  return s
}
