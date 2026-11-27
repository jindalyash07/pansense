# Terminal 3 (overnight). Waits for the GPU and the downloads to be free, then embeds every kept
# video end to end with DINOv2-small and DINOv2-base in one pass. Safe to re-run: finished videos
# are skipped. Run from D:\PoshaVision with the venv active:  .\scripts\overnight_features.ps1

$best = "runs\seg\student_pseudo2\weights\best.pt"
$cmp = "results\student_comparison.json"
$manifest = "data\videos\manifest.csv"

Write-Host "[$(Get-Date -Format HH:mm)] Waiting for terminal 1 (teacher v2 -> pseudo2 student -> compare)..." -ForegroundColor Cyan
while (-not ((Test-Path $best) -and (Test-Path $cmp) -and
             ((Get-Item $cmp).LastWriteTime -gt (Get-Item $best).LastWriteTime))) {
    Start-Sleep -Seconds 120
}
Write-Host "[$(Get-Date -Format HH:mm)] Terminal 1 done." -ForegroundColor Green

Write-Host "Waiting until the video download has been quiet for 10 minutes..." -ForegroundColor Cyan
while (((Get-Date) - (Get-Item $manifest).LastWriteTime).TotalMinutes -lt 10) {
    Start-Sleep -Seconds 60
}

Write-Host "[$(Get-Date -Format HH:mm)] Extracting whole-video features (small + base)..." -ForegroundColor Cyan
python -m pansense.video.features --full --backbones facebook/dinov2-small,facebook/dinov2-base
Write-Host "[$(Get-Date -Format HH:mm)] All done." -ForegroundColor Green
