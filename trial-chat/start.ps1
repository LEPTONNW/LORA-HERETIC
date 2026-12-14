# SPDX-License-Identifier: AGPL-3.0-or-later
param([ValidateRange(0,2147483647)][int]$Trial=0, [switch]$NoBrowser, [switch]$StopServer,
      [ValidatePattern('^[a-f0-9]{32}$')][string]$Gguf, [ValidateRange(1024,65535)][int]$Port=18761)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$base="http://127.0.0.1:$Port"
$jar=Join-Path $PSScriptRoot 'build\libs\trial-chat-gguf.jar'
function Get-TrialChatHealth {
    try {
        $result=Invoke-RestMethod -Uri "$base/api/health" -TimeoutSec 2 -Method Get
        return $result.app -eq 'heretic-trial-chat'
    } catch {return $false}
}
$env:PYTHONPATH=Join-Path $root 'src'
$env:PYTHONUTF8='1'
$expected=& (Join-Path $root '.venv\Scripts\python.exe') -c "from heretic.project_paths import PROJECT_ID; print(PROJECT_ID)"
if ($LASTEXITCODE -ne 0 -or !$expected) {throw "Cannot identify the local Heretic project."}
$env:HERETIC_CHAT_PROJECT=$expected
if (Get-TrialChatHealth) {
    # The same port may already belong to another copy of this project.
    $health=Invoke-RestMethod -Uri "$base/api/health" -TimeoutSec 3
    $identity=$health.project
    if (!$identity) {$identity=(Invoke-RestMethod -Uri "$base/api/trials" -TimeoutSec 12).project}
    if ($identity -ne $expected) {
        throw "Trial Chat on port $Port belongs to another project. Close it before starting this copy."
    }
    if ($StopServer) {
        Invoke-RestMethod -Method Post -Uri "$base/api/close" -Headers @{'X-Trial-Chat'='1'} -TimeoutSec 10 | Out-Null
        for ($i=0; $i -lt 50; $i++) {
            Start-Sleep -Milliseconds 250
            if (!(Get-TrialChatHealth)) {Write-Output 'Trial Chat stopped';return}
        }
        throw "Trial Chat shutdown timed out"
    }
    if ($Gguf -and !$health.project) {throw 'Restart Trial Chat from tab 6 to enable GGUF.'}
} else {
    if ($StopServer) {Write-Output 'Trial Chat already stopped';return}
    $java=(Get-Command java.exe).Source
    if (!(Test-Path -LiteralPath $jar)) {throw 'Missing trial-chat-gguf.jar. Run gradle.bat -p trial-chat bootJar from the project root.'}
    $gpuInfo=& (Join-Path $root '.venv\Scripts\python.exe') -m heretic.trial_runtime
    if ($LASTEXITCODE -ne 0) {throw "No compatible RTX device or NVIDIA driver."}
    $env:HERETIC_CHAT_GPU=$gpuInfo
    $env:CUDA_VISIBLE_DEVICES=($gpuInfo|ConvertFrom-Json).uuid
    $env:GGML_CUDA_DISABLE_GRAPHS=$null
    $env:GGML_CUDA_GRAPH_OPT='1'
    $env:PYTORCH_ALLOC_CONF='backend:native,expandable_segments:False'
    $env:HERETIC_CONFIG_FILE=Join-Path $root 'config.layerwise.toml'
    $env:HERETIC_DEVICE_MAP='layer-stream'
    $env:PYTHONIOENCODING='utf-8'
    $env:HF_HOME=Join-Path $root 'cache'
    $suffix=if ($Port -eq 18761) {''} else {"-$Port"}
    $log=Join-Path $PSScriptRoot "build\server$suffix.log"
    $errlog=Join-Path $PSScriptRoot "build\worker$suffix.log"
    # Load the project's web assets on startup, with the packaged UI as fallback.
    $webAssets='-Dspring.web.resources.static-locations=file:./trial-chat/src/main/resources/static/,classpath:/static/'
    $server=Start-Process -FilePath $java -ArgumentList @('-Dfile.encoding=UTF-8','-Xms48m','-Xmx256m',$webAssets,'-jar','"trial-chat\build\libs\trial-chat-gguf.jar"',"--server.port=$Port") -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $errlog -PassThru
    $ready=$false
    for ($i=0; $i -lt 45; $i++) {
        Start-Sleep -Milliseconds 450
        if (Get-TrialChatHealth) {$ready=$true;break}
        if ($server.HasExited) {break}
    }
    if (!$ready) {throw "Could not start Trial Chat on $base. Check $log and $errlog"}
}
$url="$base/"
if ($Gguf) {$url+="?gguf=$Gguf"} elseif ($Trial -gt 0) {$url+="?trial=$Trial"}
if (!$NoBrowser) {Start-Process -FilePath $url}
Write-Output "Trial Chat: $url"
