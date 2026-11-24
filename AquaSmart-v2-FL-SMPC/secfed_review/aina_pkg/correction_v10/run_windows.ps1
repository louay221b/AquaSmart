param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('aquaculture','bdg2')]
    [string]$Dataset,
    [Parameter(Mandatory=$true)]
    [string]$DatasetDir,
    [switch]$AcceptRetrospectiveTest
)
$ErrorActionPreference='Stop'
if (-not $AcceptRetrospectiveTest) {
    throw 'Run again with -AcceptRetrospectiveTest to explicitly acknowledge previously inspected test data.'
}
if (-not (Test-Path -LiteralPath $DatasetDir)) {
    throw "Dataset directory not found: $DatasetDir"
}
$script = 'correction_v10/run_scarcity.py'
$plotter = 'correction_v10/plot_scarcity.py'
$target = 'scarcity_results'
$plan = Join-Path $target "${Dataset}_scarcity_plan.json"
$result = Join-Path $target "${Dataset}_scarcity_test.json"
if (!(Test-Path -LiteralPath $plan)) {
    & python $script --dataset $Dataset --phase freeze --output-dir $target
    if ($LASTEXITCODE -ne 0) { throw 'Freeze failed' }
}
if (Test-Path -LiteralPath $result) { throw "Results already exist; will not overwrite: $result" }
$planHash = (Get-FileHash -LiteralPath $plan -Algorithm SHA256).Hash.ToLowerInvariant()
& python $script --dataset $Dataset --phase test --dataset-dir $DatasetDir --output-dir $target --plan-sha256 $planHash --accept-retrospective-test
if ($LASTEXITCODE -ne 0) { throw 'Evaluation stopped: check the error and source CSV fingerprints' }
& python $plotter --results $result --output-dir (Join-Path $target "figures_${Dataset}")
if ($LASTEXITCODE -ne 0) { throw 'Plotting failed' }
Write-Host "Finished. Actual results: $result"
