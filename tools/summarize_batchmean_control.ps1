param(
    [string]$ResultsRoot = "data\\remote_eval_results"
)

$ErrorActionPreference = 'Stop'
$metrics = @('gsm8k', 'math', 'minerva_math', 'gaokao2023en', 'college_math', 'olympiadbench')
$configs = @(
    @{ Name = 'Dense JSD'; Prefix = 'ablation_baseline_jsd_seed'; Suffix = '' },
    @{ Name = 'PGTM raw'; Prefix = 'ablation_pgtm_weighted_seed'; Suffix = '' },
    @{ Name = 'PGTM batch_mean'; Prefix = 'ablation_pgtm_weighted_batchmean_seed'; Suffix = '_effbatch8_200' }
)

$rows = foreach ($config in $configs) {
    foreach ($seed in 43, 44, 45) {
        $suffix = $config.Suffix
        if ($config.Name -eq 'PGTM batch_mean' -and $seed -eq 45) {
            $suffix = '_effbatch8_200_a800retry'
        }
        $run = "$($config.Prefix)$seed$suffix"
        $scores = @()
        $empty = 0
        $samples = 0
        foreach ($metric in $metrics) {
            $path = Join-Path $ResultsRoot "$run\\${metric}_metrics.json"
            $json = Get-Content -Raw $path | ConvertFrom-Json
            $scores += [double]$json.acc
            $empty += [int]$json.empty_samples
            $samples += [int]$json.num_samples
        }
        [pscustomobject]@{
            Config = $config.Name
            Seed = $seed
            Run = $run
            Macro = [math]::Round(($scores | Measure-Object -Average).Average, 3)
            Empty = $empty
            EmptyRate = [math]::Round(100 * $empty / $samples, 3)
            GSM8K = $scores[0]
            MATH = $scores[1]
            Minerva = $scores[2]
            Gaokao = $scores[3]
            College = $scores[4]
            Olympiad = $scores[5]
        }
    }
}

Write-Output 'SEED_LEVEL'
$rows | Sort-Object Config, Seed | Format-Table Config, Seed, Macro, Empty, EmptyRate, GSM8K, MATH, Minerva, Gaokao, College, Olympiad -AutoSize

Write-Output 'SUMMARY'
$summary = foreach ($group in ($rows | Group-Object Config)) {
    $values = $group.Group
    $mean = ($values.Macro | Measure-Object -Average).Average
    $squaredDeviation = (($values.Macro | ForEach-Object { [math]::Pow($_ - $mean, 2) } | Measure-Object -Sum).Sum)
    [pscustomobject]@{
        Config = $group.Name
        Seeds = $values.Count
        MacroMean = [math]::Round($mean, 3)
        MacroStd = [math]::Round([math]::Sqrt($squaredDeviation / ($values.Count - 1)), 3)
        EmptyMean = [math]::Round(($values.Empty | Measure-Object -Average).Average, 1)
        EmptyRateMean = [math]::Round(($values.EmptyRate | Measure-Object -Average).Average, 3)
    }
}
$summary | Format-Table -AutoSize

foreach ($reference in 'Dense JSD', 'PGTM raw') {
    Write-Output "BATCH_MEAN_MINUS_$($reference.Replace(' ', '_').ToUpperInvariant())"
    $deltas = foreach ($seed in 43, 44, 45) {
        $batchMean = $rows | Where-Object { $_.Config -eq 'PGTM batch_mean' -and $_.Seed -eq $seed }
        $control = $rows | Where-Object { $_.Config -eq $reference -and $_.Seed -eq $seed }
        [pscustomobject]@{
            Seed = $seed
            MacroDelta = [math]::Round($batchMean.Macro - $control.Macro, 3)
            EmptyDelta = $batchMean.Empty - $control.Empty
            EmptyRateDelta = [math]::Round($batchMean.EmptyRate - $control.EmptyRate, 3)
        }
    }
    $deltas | Format-Table -AutoSize
}
