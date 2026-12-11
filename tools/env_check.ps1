<#
.SYNOPSIS
    robot_vision 环境自检：逐项检查并输出"通过 / 不通过"清单。

.DESCRIPTION
    检查项（顺序固定，全部只读，不改任何文件、不连板子做破坏性操作）：
      1  venv 里的 python 是否存在、是不是真的在 .venv 里跑、版本 3.12.x
      2  torch 版本（必须 2.7.1+cu126）+ torch.cuda.is_available()
      3  ultralytics 版本（必须 8.4.82）
      4  其它关键包（tensorflow / tf-keras / onnx 全家桶 / opencv / pillow /
         matplotlib / numpy / pyserial / ai-edge-litert）—— 缺了只提示，不算不通过
      5  arduino-cli 是否存在、版本
      6  esp32 core 版本（必须 3.3.13）
      7  摄像头/板子相关的 FQBN 选项是否真在 core 里
         （FlashSize=16M / PSRAM=opi / CDCOnBoot=cdc / PartitionScheme=custom）
      8  串口能否枚举到（提示性质：板子没插不算环境坏）
      9  zone2_nav 的 build_opt.h 三条 ESP-NN 宏 + partitions.csv（提示性质）

.PARAMETER PythonPath
    .venv 里 python.exe 的路径。默认 <工程根>\.venv\Scripts\python.exe

.PARAMETER ArduinoCliPath
    arduino-cli.exe 的路径。默认 C:\arduino-cli\arduino-cli.exe，找不到就在 PATH 里找

.PARAMETER Port
    想确认存在的串口号（默认 COM4，本项目板子固定是 COM4）

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tools\env_check.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tools\env_check.ps1 -Port COM5 -ArduinoCliPath D:\arduino-cli\arduino-cli.exe

.NOTES
    ★ 这个文件必须存成 **UTF-8 with BOM**。
      Windows PowerShell 5.1 读无 BOM 的 UTF-8 会按 ANSI(GBK) 解，中文注释直接变乱码
      并在 param() 处报语法错（docs\板端推理接入记录.md 第 8 节第 7 条，真踩过）。
    ★ 不要用 Get-Content -Raw | -replace | Set-Content 修改它，同样会把中文搞坏。
      要改就用编辑器，或者用 Python 显式 encoding='utf-8-sig' 写。
#>
[CmdletBinding()]
param(
    [string]$PythonPath = "",
    [string]$ArduinoCliPath = "",
    [string]$Port = "COM4"
)

$ErrorActionPreference = "Continue"

# ---------------- 基础设施 ----------------
$Root = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrEmpty($Root)) { $Root = (Get-Location).Path }

$script:Rows = New-Object System.Collections.ArrayList

function Add-Check {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][ValidateSet("通过", "不通过", "提示")][string]$Status,
        [string]$Detail = ""
    )
    [void]$script:Rows.Add([pscustomobject]@{ Name = $Name; Status = $Status; Detail = $Detail })
    $color = "Yellow"
    if ($Status -eq "通过") { $color = "Green" }
    if ($Status -eq "不通过") { $color = "Red" }
    Write-Host ("[{0}] {1}" -f $Status, $Name) -ForegroundColor $color
    if ($Detail -ne "") {
        foreach ($ln in ($Detail -split "`n")) {
            Write-Host ("       " + $ln)
        }
    }
}

function Invoke-Py {
    # 跑一段 python 代码并拿回 stdout。代码里只许打印 ASCII，避免 PS 5.1 的编码坑。
    param([string]$Exe, [string]$Code)
    # ★ 用 stdin 喂代码（python -），**不要**用 python -c "$代码"：
    #   Windows PowerShell 5.1 把参数传给原生 exe 时会把内嵌的 ASCII 双引号吞掉
    #   （实测 `python -c 'print("x")'` 到 python 那边变成 `print(x)` -> SyntaxError）。
    #   走管道就完全不碰这一层引号转义，多行代码也原样过去。
    $out = $Code | & $Exe - 2>&1
    return ($out | Out-String).Trim()
}

function Get-VersionLine {
    # 从 "pkg=1.2.3" 这种多行文本里取某个包的值
    param([string]$Text, [string]$Pkg)
    foreach ($ln in ($Text -split "`r?`n")) {
        if ($ln -match ("^" + [regex]::Escape($Pkg) + "=(.*)$")) { return $Matches[1].Trim() }
        if ($ln -match ("^" + [regex]::Escape($Pkg) + "\s+(SKIP|MISSING)\s*(.*)$")) { return ($Matches[1] + " " + $Matches[2]).Trim() }
    }
    return ""
}

Write-Host ""
Write-Host "=========== robot_vision 环境自检 ===========" -ForegroundColor Cyan
Write-Host ("工程根     : " + $Root)
Write-Host ("时间       : " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
Write-Host ("PowerShell : " + $PSVersionTable.PSVersion.ToString() + "（脚本要求 PS 5.1 也能跑）")
Write-Host ""

# ---------------- 1. venv / python ----------------
if ([string]::IsNullOrEmpty($PythonPath)) { $PythonPath = Join-Path $Root ".venv\Scripts\python.exe" }
$pyOk = Test-Path $PythonPath
if ($pyOk) {
    Add-Check "1. venv 里的 python 存在" "通过" $PythonPath
} else {
    Add-Check "1. venv 里的 python 存在" "不通过" ("找不到 " + $PythonPath + "`n" + "建法见 docs\进度与下一步.md 的「环境复现」一节")
}
if ($pyOk) {
    $verLine = (& $PythonPath --version 2>&1 | Out-String).Trim()
    $prefix = Invoke-Py $PythonPath "import sys; print(sys.prefix)"
    $realExec = Invoke-Py $PythonPath "import sys; print(sys.executable)"
    if ($verLine -match "(\d+)\.(\d+)\.(\d+)") {
        $maj = [int]$Matches[1]; $min = [int]$Matches[2]; $pat = [int]$Matches[3]
        $vstr = "{0}.{1}.{2}" -f $maj, $min, $pat
        if ($maj -eq 3 -and $min -eq 12) {
            Add-Check "2. python 版本（要 3.12.x）" "通过" ("$verLine ；sys.prefix=" + $prefix)
        } else {
            Add-Check "2. python 版本（要 3.12.x）" "不通过" ("当前 $vstr 。torch 2.7.1+cu126 的 cp312 轮子是按 3.12 装的，换版本要整套重建")
        }
    } else {
        Add-Check "2. python 版本（要 3.12.x）" "不通过" ("读不出版本：" + $verLine)
    }
    if ($prefix -match "\\\.venv$") {
        Add-Check "3. 确实在工程自己的 .venv 里" "通过" $realExec
    } else {
        Add-Check "3. 确实在工程自己的 .venv 里" "不通过" ("sys.prefix=$prefix ；说明跑的可能是全局 python，包装到别处去了")
    }
}

# ---------------- 2. torch / cuda ----------------
$torchCode = @'
try:
    import torch
    print("torch=" + torch.__version__)
    ok = bool(torch.cuda.is_available())
    print("cuda=" + ("True" if ok else "False"))
    print("cuda_build=" + str(torch.version.cuda))
    if ok:
        print("gpu=" + torch.cuda.get_device_name(0))
        try:
            print("sm=" + str(torch.cuda.get_device_capability(0)))
        except Exception:
            print("sm=?")
except Exception as e:
    print("torch=MISSING " + type(e).__name__ + ": " + str(e)[:160])
'@
$torchOut = Invoke-Py $PythonPath $torchCode
$torchVer = Get-VersionLine $torchOut "torch"
$cudaLine = Get-VersionLine $torchOut "cuda"
$cudaBuild = Get-VersionLine $torchOut "cuda_build"
$gpuName = Get-VersionLine $torchOut "gpu"
$smLine = Get-VersionLine $torchOut "sm"

if ($torchVer -eq "2.7.1+cu126") {
    Add-Check "4. torch 版本（必须 2.7.1+cu126）" "通过" ("torch=" + $torchVer + "  cuda_build=" + $cudaBuild)
} else {
    Add-Check "4. torch 版本（必须 2.7.1+cu126）" "不通过" ("当前 torch=" + $torchVer + " 。★ 不许升/降级：这个版本是 CUDA 12.6 轮子，MX250(sm_61) 靠它跑；换版本要重验导出链路")
}
if ($cudaLine -eq "True") {
    Add-Check "5. torch.cuda.is_available()" "通过" ("True ；GPU=" + $gpuName + " sm=" + $smLine)
} else {
    Add-Check "5. torch.cuda.is_available()" "不通过" ("False 。训练/val 会退到 CPU（能跑但很慢）；先看 nvidia-smi 和驱动版本")
}

# ---------------- 3. ultralytics ----------------
$ultraCode = @'
from importlib.metadata import version, PackageNotFoundError
try:
    print("ultralytics=" + version("ultralytics"))
except PackageNotFoundError:
    print("ultralytics=MISSING not installed")
'@
$ultraVer = Get-VersionLine (Invoke-Py $PythonPath $ultraCode) "ultralytics"
if ($ultraVer -eq "8.4.82") {
    Add-Check "6. ultralytics 版本（必须 8.4.82）" "通过" "ultralytics=8.4.82"
} else {
    Add-Check "6. ultralytics 版本（必须 8.4.82）" "不通过" ("当前 " + $ultraVer + " 。★ 不许升：8.4.83+ 在 Windows 上禁止导出 tflite（这是整个板端模型链路的入口）")
}

# ---------------- 4. 其它关键包 ----------------
$pkgs = @(
    "tensorflow", "tf_keras", "keras", "onnx", "onnx2tf", "onnxruntime", "onnxsim",
    "onnxslim", "onnx_graphsurgeon", "sng4onnx", "tf2onnx", "ai-edge-litert",
    "numpy", "opencv-python", "pillow", "matplotlib", "pyserial", "flatbuffers", "protobuf"
)
$pkgsPy = ($pkgs | ForEach-Object { "'" + $_ + "'" }) -join ", "
$pkgCode = "from importlib.metadata import version, PackageNotFoundError`n" +
           "pkgs=[" + $pkgsPy + "]`n" +
           "for p in pkgs:`n" +
           "    try:`n" +
           "        print(p + '=' + version(p))`n" +
           "    except PackageNotFoundError:`n" +
           "        print(p + '=MISSING')`n"
$pkgOut = Invoke-Py $PythonPath $pkgCode
$missing = New-Object System.Collections.ArrayList
$pkgLines = New-Object System.Collections.ArrayList
foreach ($p in $pkgs) {
    $v = Get-VersionLine $pkgOut $p
    if ($v -eq "MISSING" -or $v -eq "") { [void]$missing.Add($p) }
    else { [void]$pkgLines.Add($p + "==" + $v) }
}
$detail = ($pkgLines -join "  ")
if ($missing.Count -gt 0) {
    Add-Check "7. 其它关键包" "提示" ($detail + "`n缺：" + ($missing -join ", ") + "`n（缺 pyserial -> 证据导出脚本用不了；缺 onnx2tf/ai-edge-litert -> 重导出模型会失败）")
} else {
    Add-Check "7. 其它关键包" "通过" $detail
}

# ---------------- 5. arduino-cli ----------------
if ([string]::IsNullOrEmpty($ArduinoCliPath)) {
    $ArduinoCliPath = "C:\arduino-cli\arduino-cli.exe"
    if (-not (Test-Path $ArduinoCliPath)) {
        $cmd = Get-Command "arduino-cli" -ErrorAction SilentlyContinue
        if ($cmd) { $ArduinoCliPath = $cmd.Source }
    }
}
$cliOk = Test-Path $ArduinoCliPath
if ($cliOk) {
    $cliVerLine = (& $ArduinoCliPath version 2>&1 | Out-String).Trim()
    if ($cliVerLine -match "Version:\s*(\d+)\.(\d+)\.(\d+)") {
        $cliVer = "{0}.{1}.{2}" -f $Matches[1], $Matches[2], $Matches[3]
        if ([int]$Matches[1] -ge 1) {
            Add-Check "8. arduino-cli 存在" "通过" ($ArduinoCliPath + "  版本 " + $cliVer)
        } else {
            Add-Check "8. arduino-cli 存在" "提示" ($ArduinoCliPath + "  版本 " + $cliVer + "（0.x 的命令行参数和 1.x 不一样，编译/烧录脚本是按 1.x 写的）")
        }
    } else {
        Add-Check "8. arduino-cli 存在" "通过" ($ArduinoCliPath + "  （版本串没解析出来：" + $cliVerLine + "）")
    }
} else {
    Add-Check "8. arduino-cli 存在" "不通过" "找不到 arduino-cli.exe（默认查 C:\arduino-cli\ 和 PATH；可用 -ArduinoCliPath 指定）"
}

# ---------------- 6. esp32 core ----------------
$coreVer = ""
$coreListOut = ""
if ($cliOk) {
    $coreListOut = (& $ArduinoCliPath core list 2>&1 | Out-String)
    foreach ($ln in ($coreListOut -split "`r?`n")) {
        if ($ln -match "^\s*esp32:esp32\s+(\S+)") { $coreVer = $Matches[1] }
    }
}
if ($coreVer -eq "3.3.13") {
    Add-Check "9. esp32 core 版本（必须 3.3.13）" "通过" "esp32:esp32 3.3.13"
} elseif ($coreVer -eq "") {
    Add-Check "9. esp32 core 版本（必须 3.3.13）" "不通过" ("没装 esp32 core 或 core list 失败：`n" + $coreListOut.Trim() + "`n装法：arduino-cli core install esp32:esp32@3.3.13")
} else {
    Add-Check "9. esp32 core 版本（必须 3.3.13）" "不通过" ("当前 " + $coreVer + " 。★ 换 core 版本 = 分区表/PSRAM 配置/编译产物全变，板端模型必须重验（docs\板端推理接入记录.md 第 11 节）")
}

# ---------------- 7. FQBN 选项（摄像头/PSRAM 相关）----------------
if ($cliOk) {
    $fqbnProbe = "esp32:esp32:esp32s3"
    $detailsOut = (& $ArduinoCliPath board details --fqbn $fqbnProbe 2>&1 | Out-String)
    $want = @("FlashSize=16M", "PSRAM=opi", "CDCOnBoot=cdc", "PartitionScheme=custom")
    $missFqbn = New-Object System.Collections.ArrayList
    foreach ($w in $want) {
        if ($detailsOut -notmatch [regex]::Escape($w)) { [void]$missFqbn.Add($w) }
    }
    if ($detailsOut.Trim() -eq "") {
        Add-Check "10. 摄像头/PSRAM 相关 FQBN 选项" "不通过" "arduino-cli board details 没有任何输出，拿不到选项表"
    } elseif ($missFqbn.Count -eq 0) {
        Add-Check "10. 摄像头/PSRAM 相关 FQBN 选项" "通过" ("esp32s3 里四项都在：FlashSize=16M / PSRAM=opi / CDCOnBoot=cdc / PartitionScheme=custom")
    } else {
        Add-Check "10. 摄像头/PSRAM 相关 FQBN 选项" "不通过" ("缺：" + ($missFqbn -join ", ") + "`n说明 core 版本或板子型号和文档不一致，烧上去会没 PSRAM / 没 CDC 串口")
    }

    $zone2 = Join-Path $Root "esp32\zone2_nav"
    $fqbnZone2 = "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,PartitionScheme=custom,CDCOnBoot=cdc"
    $fqbnProbeApp = "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,PartitionScheme=huge_app,CDCOnBoot=cdc"
    $partsCsv = Join-Path $zone2 "partitions.csv"
    $partOk = Test-Path $partsCsv
    $msg = "zone2_nav（要 5MB app + 1MB LittleFS + 64KB coredump，摄像头证据要写 LittleFS）：`n  " + $fqbnZone2 +
           "`n  分区表：" + $partsCsv + "  "
    if ($partOk) { $msg = $msg + "存在 OK" } else { $msg = $msg + "**不存在**（PartitionScheme=custom 必须有它）" }
    $msg = $msg + "`nfps_test / cam_probe 这些探针仍用：`n  " + $fqbnProbeApp +
           "`n★ 编译和烧录的 FQBN 必须完全一致；PSRAM=opi 少了 -> PSRAM 用不了 -> arena 分配失败（摄像头帧缓冲也在 PSRAM）"
    if ($partOk) {
        Add-Check "11. 三处 FQBN 一致性提示" "提示" $msg
    } else {
        Add-Check "11. 三处 FQBN 一致性提示" "不通过" $msg
    }
}

# ---------------- 8. 串口能不能枚举到 ----------------
$ports = @()
try {
    $ports = [System.IO.Ports.SerialPort]::GetPortNames()
} catch {
    $ports = @()
}
if ($ports.Count -eq 0) {
    Add-Check ("12. 串口枚举（找 " + $Port + "）") "提示" "一个串口都没有。板子没插 / 没装驱动都算正常，不影响 PC 侧工具自测（export_evidence.py --selftest）"
} elseif ($ports -contains $Port) {
    Add-Check ("12. 串口枚举（找 " + $Port + "）") "提示" ("有 " + $Port + "（全部：" + ($ports -join ", ") + "）。若导出/烧录报『拒绝访问』，说明串口被别的程序占着，关掉再试")
} else {
    Add-Check ("12. 串口枚举（找 " + $Port + "）") "提示" ("没找到 " + $Port + "，现有：" + ($ports -join ", ") + "。用 -Port 指定实际串号")
}

# ---------------- 9. 固件侧只读提示 ----------------
$buildOpt = Join-Path $Root "esp32\zone2_nav\build_opt.h"
if (Test-Path $buildOpt) {
    $optText = (Get-Content -Path $buildOpt -ErrorAction SilentlyContinue) -join "`n"
    $need = @("ESP_NN", "CONFIG_NN_OPTIMIZED", "ARCH_ESP32_S3")
    $missOpt = @()
    foreach ($n in $need) {
        if ($optText -notmatch [regex]::Escape($n)) { $missOpt += $n }
    }
    if ($missOpt.Count -eq 0) {
        Add-Check "13. build_opt.h 的 ESP-NN 三条宏" "通过" "ESP_NN / CONFIG_NN_OPTIMIZED / ARCH_ESP32_S3 都在"
    } else {
        Add-Check "13. build_opt.h 的 ESP-NN 三条宏" "提示" ("缺：" + ($missOpt -join ", ") + " 。少了 ARCH_ESP32_S3 会静默退到慢速 C 实现（单帧从 2.1 s 变 12 s 级）")
    }
} else {
    Add-Check "13. build_opt.h 的 ESP-NN 三条宏" "提示" ("没找到 " + $buildOpt + "（固件目录可能正在被改动，跳过）")
}

# ---------------- 汇总 ----------------
$passCount = 0; $failCount = 0; $noteCount = 0
foreach ($r in $script:Rows) {
    if ($r.Status -eq "通过") { $passCount++ }
    elseif ($r.Status -eq "不通过") { $failCount++ }
    else { $noteCount++ }
}

Write-Host ""
Write-Host "=========== 汇总 ===========" -ForegroundColor Cyan
foreach ($r in $script:Rows) {
    $color = "Yellow"
    if ($r.Status -eq "通过") { $color = "Green" }
    if ($r.Status -eq "不通过") { $color = "Red" }
    Write-Host ("  {0,-6} {1}" -f $r.Status, $r.Name) -ForegroundColor $color
}
Write-Host ""
Write-Host ("通过 {0} 项 / 不通过 {1} 项 / 提示 {2} 项" -f $passCount, $failCount, $noteCount)
if ($failCount -eq 0) {
    Write-Host "结论：环境可用。" -ForegroundColor Green
    Write-Host "下一步： .\.venv\Scripts\python.exe pc\export_evidence.py --port $Port （取证据）"
    exit 0
} else {
    Write-Host "结论：有 $failCount 项不通过，先按上面的提示修，别急着跑训练/导出。" -ForegroundColor Red
    Write-Host "★ 修环境时**不许**动 torch 和 ultralytics 的版本。"
    exit 1
}
