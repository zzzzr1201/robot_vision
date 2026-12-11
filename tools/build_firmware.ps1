<#
build_firmware.ps1 —— 编译（可选烧录）ESP32 探针固件

    # 编译默认探针（robot_cam 骨架）
    .\tools\build_firmware.ps1

    # 编译指定探针
    .\tools\build_firmware.ps1 -Sketch fps_test
    .\tools\build_firmware.ps1 -Sketch zone2_color -Port COM4

    # 只看串口日志
    .\tools\build_firmware.ps1 -Monitor COM4

说明：
- 主固件（zone2_nav，带 custom 分区表 + 2.9 MB 模型）走 .\tools\build_zone2.ps1，不要用这个脚本。
- 本脚本用 huge_app 分区，只适合探针类 sketch。
#>
param(
    [string]$Port = "",
    [string]$Monitor = "",
    [string]$Sketch = "robot_cam",
    [string]$Fqbn = "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,PartitionScheme=huge_app"
)

$ErrorActionPreference = "Stop"

# arduino-cli 位置：环境变量 > PATH > 本机 E 盘 > 常见安装路径。换机器时不用改脚本。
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

$root   = Split-Path -Parent $PSScriptRoot
$sketchDir = Join-Path $root "esp32\$Sketch"
if (-not (Test-Path $sketchDir)) {
    throw "没有这个 sketch：esp32\$Sketch（可选：fps_test / cam_probe / zone2_color / live_cam / sd_probe3 / psram_bench / snap / robot_cam）"
}
$out    = Join-Path $root "esp32\build_$Sketch"
$build  = Join-Path $out "_build"
$tmp    = Join-Path $out "_tmp"
New-Item -ItemType Directory -Force -Path $build, $tmp | Out-Null

# 中文用户名下 xtensa 工具链写不出 .o，临时目录必须指到工程内英文路径
$env:TEMP = $tmp
$env:TMP  = $tmp

if ($Monitor) {
    & $cli monitor -p $Monitor -c baudrate=115200
    exit $LASTEXITCODE
}

Write-Host "编译 $Sketch：$Fqbn" -ForegroundColor Cyan
& $cli compile --fqbn $Fqbn --build-path $build --output-dir $out $sketchDir
if ($LASTEXITCODE -ne 0) { throw "编译失败" }

Write-Host "产物：$out" -ForegroundColor Green
Get-ChildItem $out -File | Select-Object Name, @{n = 'KB'; e = { [math]::Round($_.Length / 1KB) } }

if ($Port) {
    Write-Host "烧录到 $Port" -ForegroundColor Cyan
    & $cli upload --fqbn $Fqbn -p $Port --input-dir $out $sketchDir
    if ($LASTEXITCODE -ne 0) { throw "烧录失败（板子可能没进下载模式：按住 BOOT 再点 RESET）" }
    Write-Host "完成。看日志：.\tools\build_firmware.ps1 -Monitor $Port" -ForegroundColor Green
}
