[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string]$SshHost,
    [ValidateRange(1, 65535)]
    [int]$Port,
    [string]$KeyPath,
    [switch]$SshVerbose
)

$ErrorActionPreference = 'Stop'
$sshOptions = @()
if ($KeyPath) {
    if (-not (Test-Path -LiteralPath $KeyPath -PathType Leaf)) {
        throw "SSH key not found at $KeyPath"
    }
    $KeyPath = (Resolve-Path -LiteralPath $KeyPath).Path
    $sshOptions += @('-i', $KeyPath, '-o', 'IdentitiesOnly=yes')
}
if ($SshVerbose) { $sshOptions += '-v' }

$sshPort = @()
$scpPort = @()
if ($PSBoundParameters.ContainsKey('Port')) {
    $sshPort = @('-p', $Port)
    $scpPort = @('-P', $Port)
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$bundle = Join-Path $env:TEMP ("tcug-gpu-{0}.tar.gz" -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
$runs = @(
    'results/checkerboard/iid_20261024_015516_rerun_001',
    'results/checkerboard/noniid_20261024_150813_189'
)
$files = @(
    'scripts',
    'src',
    'data/cifar-10-batches-py',
    'results/rollback/iid/comparison.csv',
    'results/rollback/noniid/comparison.csv'
)

foreach ($run in $runs) {
    $partitionFile = "$run/client_partition_indices.json"
    if (-not (Test-Path -LiteralPath (Join-Path $repoRoot $partitionFile) -PathType Leaf)) {
        $partitionFile = "$run/client_partitions.pt"
    }
    $files += @(
        "$run/config.json",
        "$run/metrics_per_round.csv",
        $partitionFile,
        "$run/final_model.pt",
        "$run/trajectory/round_029/global_model.pt",
        "$run/unlearning/20261024_205805_550/federaser_Ecal2/run_config.json",
        "$run/unlearning/20261024_205805_550/federaser_Ecal2/final_model.pt"
    )
    foreach ($round in 25..29) {
        $files += ('{0}/trajectory/round_{1:D3}/delta_client_00.pt' -f $run, $round)
    }
}

foreach ($file in $files) {
    if (-not (Test-Path -LiteralPath (Join-Path $repoRoot $file))) {
        throw "Required experiment input is missing: $file"
    }
}

ssh @sshOptions @sshPort $SshHost 'mkdir -p "$HOME/tcug"'
if ($LASTEXITCODE -ne 0) {
    throw "SSH setup failed (exit $LASTEXITCODE). Check the SSH message above or rerun with -SshVerbose."
}

tar.exe -czf $bundle --exclude=__pycache__ -C $repoRoot @files
if ($LASTEXITCODE -ne 0) { throw 'Archive creation failed.' }

scp @sshOptions @scpPort $bundle "${SshHost}:tcug/tcug-gpu.tar.gz"
if ($LASTEXITCODE -ne 0) { throw "Upload failed. The local archive is at $bundle" }

Write-Host "Uploaded to ${SshHost}:~/tcug/tcug-gpu.tar.gz"
Write-Host "Local archive: $bundle"
