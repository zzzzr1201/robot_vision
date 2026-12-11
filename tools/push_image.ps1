# push_image.ps1 -- feed one 320x240 JPEG into zone2_nav over the serial port and
#                  let the BOARD run inference on it, then print the detected boxes.
#
# Why ASCII only: PowerShell 5.1 reads .ps1 as ANSI unless the file has a UTF-8 BOM,
# so non-ASCII comments break parsing after any re-save. Keep this file ASCII.
#
# Protocol (firmware side, handleUpload):
#   host sends  "u <nbytes>\n"
#   board sends "[u] READY <n>"
#   host sends  <n> raw bytes (chunked; dumping 3 KB at once overruns the S3 USB CDC)
#   board decodes -> letterbox -> int8 inference -> prints
#     [u] result n=<k> dec=<ms> infer=<ms>
#     [u] det <cls> <conf> <x0> <y0> <x1> <y1>      (320x240 pixel coords)
#     [u] END
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File tools\push_image.ps1 -Path runs\board_check\in_val_000000.jpg
param(
    [Parameter(Mandatory = $true)][string]$Path,
    [string]$PortName = "COM4",
    [int]$Baud = 115200,
    [int]$WaitSeconds = 120
)

$ErrorActionPreference = "Stop"
$bytes = [System.IO.File]::ReadAllBytes((Resolve-Path $Path))
if ($bytes.Length -lt 1000) { throw "file too small to be a JPEG: $Path" }

$sp = New-Object System.IO.Ports.SerialPort $PortName, $Baud, None, 8, one
$sp.ReadTimeout = 500
$sp.WriteTimeout = 5000
$sp.Encoding = [System.Text.Encoding]::ASCII
$sp.DtrEnable = $true
$sp.Open()
Start-Sleep -Milliseconds 300
$sp.DiscardInBuffer()

$sp.Write("u $($bytes.Length)`n")
Write-Host "[push] sending $($bytes.Length) bytes <- $Path"

# wait for READY (the board may be busy in a 12 s inference, so allow 40 s)
$sw = [Diagnostics.Stopwatch]::StartNew()
$ready = $false
while ($sw.Elapsed.TotalSeconds -lt 40) {
    try {
        $l = $sp.ReadLine()
        if ($null -ne $l) {
            $l = $l.Trim()
            if ($l -match '^\[u\] READY') { $ready = $true; break }
        }
    } catch { }
}
if (-not $ready) { $sp.Close(); throw "board never answered READY (old firmware / still in countdown?)" }

# raw bytes, chunked
$chunk = 128
for ($i = 0; $i -lt $bytes.Length; $i += $chunk) {
    $n = [Math]::Min($chunk, $bytes.Length - $i)
    $sp.Write($bytes, $i, $n)
    Start-Sleep -Milliseconds 12
}
$sp.BaseStream.Flush()
Write-Host "[push] all $($bytes.Length) bytes written"

$lines = @()
$sw.Restart()
while ($sw.Elapsed.TotalSeconds -lt $WaitSeconds) {
    try {
        $l = $sp.ReadLine()
        if ($null -ne $l) {
            $l = $l.Trim()
            if ($l) { $lines += $l }
            if ($l -match '^\[u\] (END|.*abort|.*received)') { break }
        }
    } catch { }
}
$sp.Close()

$lines | Where-Object { $_ -match '^\[u\]' } | ForEach-Object { Write-Output $_ }
