$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitProcess) {
    throw 'Build on Windows with 64-bit Python.'
}
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $agent = (Resolve-Path 'dist/ramo-agent.exe').Path
    $worker = (Resolve-Path 'dist/ramo-worker.exe').Path
    $license = (Resolve-Path 'LICENSE').Path
    $icon = (Resolve-Path 'brand/Ramo.ico').Path
    $mark = (Resolve-Path 'brand/Mark.png').Path
    New-Item -ItemType Directory -Force -Path 'dist/desktop-build' | Out-Null
    python -m PyInstaller --noconfirm --clean --onedir --windowed --noupx `
        --name Ramo --specpath dist/desktop-build --workpath dist/desktop-build/work --distpath dist `
        --icon "$icon" --add-data "${icon}:brand" --add-data "${mark}:brand" `
        --add-binary "${agent}:." --add-binary "${worker}:." --add-data "${license}:." desktop/ramo.py
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }
    foreach ($file in 'Ramo.exe', '_internal/ramo-agent.exe', '_internal/ramo-worker.exe',
                      '_internal/brand/Ramo.ico', '_internal/brand/Mark.png') {
        if (-not (Test-Path "dist/Ramo/$file" -PathType Leaf)) { throw "Missing $file" }
    }
} finally {
    Pop-Location
}
