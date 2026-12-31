# SPDX-License-Identifier: AGPL-3.0-or-later
param([ValidateRange(0,2147483647)][int]$Trial=0, [switch]$NoBrowser, [switch]$StopServer, [switch]$OnTuiExit,
      [ValidatePattern('^[a-f0-9]{32}$')][string]$Gguf, [ValidateRange(1024,65535)][int]$Port=18761,
      [switch]$Original)
$ErrorActionPreference='Stop'
if ($Original -and ($Gguf -or $Trial -gt 0)) {throw 'Select only one model.'}
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$base="http://127.0.0.1:$Port"
$jar=Join-Path $PSScriptRoot 'build\libs\trial-chat-gguf.jar'
$staged=Join-Path $PSScriptRoot 'build\libs\trial-chat-gguf-next.jar'
if ((Test-Path -LiteralPath $staged) -and (!(Test-Path -LiteralPath $jar) -or
    (Get-Item -LiteralPath $staged).LastWriteTimeUtc -gt (Get-Item -LiteralPath $jar).LastWriteTimeUtc)) {
    $jar=$staged
}
function Test-TrialChatListener {
    $network = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties()
    foreach ($endpoint in $network.GetActiveTcpListeners()) {
        if ($endpoint.Port -eq $Port -and $endpoint.Address.ToString() -in @('127.0.0.1','0.0.0.0','::')) {
            return $true
        }
    }
    return $false
}
if ($OnTuiExit -and !$StopServer) {throw 'OnTuiExit requires StopServer.'}
if ($StopServer -and !(Test-TrialChatListener)) {Write-Output 'Trial Chat already stopped';return}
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
if ($StopServer -or (Get-TrialChatHealth)) {
    # The same port may already belong to another copy of this project.
    try {
        $health=Invoke-RestMethod -Uri "$base/api/health" -TimeoutSec 3 -MaximumRedirection 0
    } catch {
        if ($StopServer -and !(Test-TrialChatListener)) {return}
        if ($OnTuiExit -and $_.Exception.Response.StatusCode -eq 404) {return}
        throw
    }
    if ($health.app -ne 'heretic-trial-chat') {
        if ($OnTuiExit) {Write-Output 'Unrelated service left running.';return}
        throw 'Unexpected service on the Trial Chat port.'
    }
    $identity=$health.project
    if (!$identity) {$identity=(Invoke-RestMethod -Uri "$base/api/trials" -TimeoutSec 12 -MaximumRedirection 0).project}
    if ($identity -ne $expected) {
        if ($OnTuiExit -and $identity) {Write-Output 'Another project left running.';return}
        throw "Trial Chat on port $Port belongs to another project. Close it before starting this copy."
    }
    if ($StopServer) {
        try {
            Invoke-RestMethod -Method Post -Uri "$base/api/close" -Headers @{'X-Trial-Chat'='1'} -TimeoutSec 10 -MaximumRedirection 0 | Out-Null
        } catch {
            if (!(Test-TrialChatListener)) {return}
            throw
        }
        for ($i=0; $i -lt 50; $i++) {
            Start-Sleep -Milliseconds 250
            if (!(Test-TrialChatListener)) {Write-Output 'Trial Chat stopped';return}
        }
        throw "Trial Chat shutdown timed out"
    }
    if ($Gguf -and !$health.project) {throw 'Restart Trial Chat from tab 6 to enable GGUF.'}
    if ($Original -and $null -eq $health.original) {throw 'Restart Trial Chat from tab 6 to enable original BF16.'}
} else {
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
    $server=Start-Process -FilePath $java -ArgumentList @('-Dfile.encoding=UTF-8','-Xms48m','-Xmx256m',$webAssets,'-jar',('"' + $jar + '"'),"--server.port=$Port") -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $errlog -PassThru
    $ready=$false
    for ($i=0; $i -lt 45; $i++) {
        Start-Sleep -Milliseconds 450
        if (Get-TrialChatHealth) {$ready=$true;break}
        if ($server.HasExited) {break}
    }
    if (!$ready) {throw "Could not start Trial Chat on $base. Check $log and $errlog"}
}
$url="$base/"
if ($Original) {$url+='?original=1'} elseif ($Gguf) {$url+="?gguf=$Gguf"} elseif ($Trial -gt 0) {$url+="?trial=$Trial"}
if (!$NoBrowser) {Start-Process -FilePath $url}
Write-Output "Trial Chat: $url"
