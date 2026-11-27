# PanSense end-to-end run (Windows PowerShell). Run from the repo root with the venv active.
# Each step skips work it has already done, so it is safe to re-run after an interruption.
$ErrorActionPreference = "Stop"

Write-Host "== Stage 1a: FoodSeg103 subset ==" -ForegroundColor Cyan
python -m pansense.seg.prepare_foodseg

Write-Host "== Stage 1b: teacher pseudo-masks (Grounding DINO + SAM) ==" -ForegroundColor Cyan
python -m pansense.seg.teacher --split train
python -m pansense.seg.eval_teacher --split train

Write-Host "== Stage 1c: students (GT labels vs pseudo labels) ==" -ForegroundColor Cyan
python -m pansense.seg.train_student --labels pseudo
python -m pansense.seg.train_student --labels gt
python -m pansense.seg.train_student --compare

Write-Host "== Stage 2a: collect videos ==" -ForegroundColor Cyan
python -m pansense.video.collect
Write-Host "Review data\videos\manifest.csv (keep / start_s / end_s), then press Enter." -ForegroundColor Yellow
Read-Host

Write-Host "== Stage 2b: features + progress models ==" -ForegroundColor Cyan
python -m pansense.video.features
python -m pansense.video.progress

Write-Host "== Stage 3: export, latency, report ==" -ForegroundColor Cyan
python -m pansense.export
python -m pansense.report
Write-Host "Now render a demo:  python -m pansense.demo --video-id <id from manifest>" -ForegroundColor Green
