# push_model.ps1 -- upload a .tflite model into the board's SD card at /zone2/model.tflite
#                   so the two model sets (A vivid / B gray) can be swapped in the field
#                   WITHOUT recompiling or reflashing.
#
# Why ASCII only: PowerShell 5.1 reads .ps1 as ANSI unless the file has a UTF-8 BOM,
# so non-ASCII comments break parsing after any re-save. Keep this file ASCII.
#
# Protocol (firmware side, handleSdUpload):
#   host sends  "w <nbytes>\n"
#   board sends "[w] READY <n>"
#   host sends  <n> raw bytes (chunked)
#   board writes them to /zone2/model.tflite on SD, prints progress every 2 s
#   board sends "[w] 写好 ..." when done; then send "reboot\n" to make it take effect
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File tools\push_model.ps1 -Path weights\zone2_B_gray.tflite
#   powershell -ExecutionPolicy Bypass -File tools\push_model.ps1 -Path weights\zone2_A_vivid.tflite -Reboot
param(
    [Parameter(Mandatory = $true)][string]$Path,
    [string]$PortName = "COM4",
    [int]$Baud = 115200,
    [int]$Chunk = 512,
    [int]$ChunkDelayMs = 4,
    [switch]$Reboot,
    [int]$WaitSeconds = 600
)

$ErrorActionPreference = "Stop"
$bytes = [System.IO.File]::ReadAllBytes((Resolve-Path $Path))
if ($bytes.Length -lt 1024) { throw "file too small to be a tflite: $Path" }
if (($bytes[4] -ne 0x54) -or ($bytes[5] -ne 0x46) -or ($bytes[6] -ne 0x4C) -or ($bytes[7] -ne 0x33)) {
    throw "not a tflite (TFL3 magic missing at offset 4): $Path"
}

$sp = New-Object System.IO.Ports.SerialPort $PortName, $Baud, None, 8, one
$sp.ReadTimeout = 500
$sp.WriteTimeout = 15000
$sp.Encoding = [System.Text.Encoding]::ASCII
$sp.DtrEnable = $true
$sp.Open()
Start-Sleep -Milliseconds 300
$sp.DiscardInBuffer()

$sp.Write("w $($bytes.Length)`n")
Write-Host "[push] sending $($bytes.Length) bytes <- $Path"

$sw = [Diagnostics.Stopwatch]::StartNew()
$ready = $false
while ($sw.Elapsed.TotalSeconds -lt 40) {
    try {
        $l = $sp.ReadLine()
        if ($null -ne $l) {
            $l = $l.Trim()
            if ($l -match '^\[w\] READY') { $ready = $true; break }
            if ($l -match '^\[w\]') { Write-Host $l }
        }
    } catch { }
}
if (-not $ready) { $sp.Close(); throw "board never answered [w] READY (old firmware?)" }

for ($i = 0; $i -lt $bytes.Length; $i += $Chunk) {
    $n = [Math]::Min($Chunk, $bytes.Length - $i)
    $sp.Write($bytes, $i, $n)
    if ($ChunkDelayMs -gt 0) { Start-Sleep -Milliseconds $ChunkDelayMs }
}
$sp.BaseStream.Flush()
Write-Host "[push] all $($bytes.Length) bytes written"

$sw.Restart()
while ($sw.Elapsed.TotalSeconds -lt $WaitSeconds) {
    try {
        $l = $sp.ReadLine()
        if ($null -ne $l) {
            $l = $l.Trim()
            if ($l) { Write-Output $l }
            if ($l -match '重启后生效') { break }
        }
    } catch { }
}

if ($Reboot) {
    Write-Host "[push] rebooting board ..."
    $sp.Write("reboot`n")
    Start-Sleep -Milliseconds 600
}
$sp.Close()
