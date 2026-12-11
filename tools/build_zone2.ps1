<#
build_zone2.ps1 —— 编译（可选烧录）区域二固件 zone2_nav

    # 只编译
    .\tools\build_zone2.ps1

    # 编译 + 烧录到 COM4
    .\tools\build_zone2.ps1 -Port COM4

    # 只看串口日志
    .\tools\build_zone2.ps1 -Monitor COM4

说明：
- 本机 arduino-cli 的 data / user 库目录已在 E 盘（cli config 持久化）。
- 编译中间产物和临时目录必须走纯英文路径：本机用户名是中文，xtensa mingw
  工具链在中文目录下写不出 .o（报 can't create *.o: No such file or directory）。
  所以脚本把 TEMP/TMP 和 --build-path 指到工程内英文子目录。
#>
param(
    [string]$Port = "",
    [string]$Monitor = "",
    [string]$Fqbn = "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,PartitionScheme=custom,CDCOnBoot=cdc"
)

$ErrorActionPreference = "Stop"

# arduino-cli 位置：环境变量 > PATH > 本机 E 盘 > 常见路径。
$cli = $env:ARDUINO_CLI
if (-not $cli -or -not (Test-Path $cli)) {
    $cmd = Get-Command arduino-cli -ErrorAction SilentlyContinue
    if ($cmd) {
        $cli = $cmd.Source
    } elseif (Test-Path "E:\tools\arduino-cli\arduino-cli.exe") {
        $cli = "E:\tools\arduino-cli\arduino-cli.exe"
    } elseif (Test-Path "C:\arduino-cli\arduino-cli.exe") {
        $cli = "C:\arduino-cli\arduino-cli.exe"
    } else {
        throw "找不到 arduino-cli：装好后加入 PATH，或设置环境变量 ARDUINO_CLI"
    }
}

$root = Split-Path -Parent $PSScriptRoot
$sketch  = Join-Path $root "esp32\zone2_nav"
$out     = Join-Path $root "esp32\build_zone2"
$build   = Join-Path $out "_build"
$tmp     = Join-Path $out "_tmp"
New-Item -ItemType Directory -Force -Path $build, $tmp | Out-Null

# 中文用户名目录绕开：临时目录也指到工程内英文路径。
$env:TEMP = $tmp
$env:TMP  = $tmp

if ($Monitor) {
    & $cli monitor -p $Monitor -c baudrate=115200
    exit $LASTEXITCODE
}

Write-Host "编译：$Fqbn" -ForegroundColor Cyan
& $cli compile --fqbn $Fqbn --build-path $build --output-dir $out $sketch
if ($LASTEXITCODE -ne 0) { throw "编译失败" }

Write-Host "产物：$out" -ForegroundColor Green
Get-ChildItem $out -File | Select-Object Name, @{n = 'KB'; e = { [math]::Round($_.Length / 1KB) } }

if ($Port) {
    Write-Host "烧录到 $Port" -ForegroundColor Cyan
    & $cli upload --fqbn $Fqbn -p $Port --input-dir $out $sketch
    if ($LASTEXITCODE -ne 0) { throw "烧录失败（板子可能没进下载模式：按住 BOOT 再点 RESET）" }
    Write-Host "完成。看日志：.\tools\build_zone2.ps1 -Monitor $Port" -ForegroundColor Green
}
