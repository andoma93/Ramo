#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
test "$(uname -s)" = Linux || { echo "Run the Linux build on Linux." >&2; exit 1; }
for program in ramo-agent ramo-worker; do
    test -x "dist/$program" || { echo "Missing executable dist/$program" >&2; exit 1; }
done
mkdir -p dist/desktop-build
"${PYTHON:-python3}" -m PyInstaller --noconfirm --clean --onedir --windowed --noupx \
    --name Ramo --specpath dist/desktop-build --workpath dist/desktop-build/work --distpath dist \
    --add-binary "$PWD/dist/ramo-agent:." --add-binary "$PWD/dist/ramo-worker:." \
    --add-data "$PWD/brand/Ramo.png:brand" --add-data "$PWD/brand/Mark.png:brand" \
    --add-data "$PWD/LICENSE:." desktop/ramo.py
test -x dist/Ramo/_internal/ramo-agent
test -x dist/Ramo/_internal/ramo-worker
test -f dist/Ramo/_internal/brand/Mark.png
test -f dist/Ramo/_internal/brand/Ramo.png
