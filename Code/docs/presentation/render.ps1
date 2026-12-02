param([string]$deck, [string]$outdir)
$ppt = New-Object -ComObject PowerPoint.Application
$p = $ppt.Presentations.Open($deck, $true, $false, $false)
New-Item -ItemType Directory -Force $outdir | Out-Null
$i = 1
foreach ($s in $p.Slides) { $s.Export((Join-Path $outdir ("slide{0:D2}.png" -f $i)), "PNG", 1600, 900); $i++ }
$p.SaveAs((Join-Path $outdir "deck.pdf"), 32)
$p.Close(); $ppt.Quit()
