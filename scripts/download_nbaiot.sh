#!/usr/bin/env bash
# Download N-BaIoT dataset from UCI ML Repository.
# https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot
set -euo pipefail

DATA_DIR="${DATA_DIR:-$HOME/syprfl/data/raw/nbaiot}"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

URL="https://archive.ics.uci.edu/static/public/442/detection+of+iot+botnet+attacks+n+baiot.zip"
ARCHIVE="nbaiot.zip"

if [ ! -f "$ARCHIVE" ]; then
    echo "Downloading N-BaIoT from UCI..."
    wget --no-check-certificate -O "$ARCHIVE" "$URL"
else
    echo "Archive already present, skipping download."
fi

echo "Extracting..."
unzip -o -q "$ARCHIVE"

# UCI archive sometimes nests another zip inside. Handle that.
for inner in *.rar *.zip; do
    if [ -f "$inner" ] && [ "$inner" != "$ARCHIVE" ]; then
        echo "Found nested archive $inner — extracting..."
        if [[ "$inner" == *.zip ]]; then
            unzip -o -q "$inner"
        else
            # rar handling
            if command -v unrar >/dev/null 2>&1; then
                unrar x -o+ "$inner"
            else
                echo "WARNING: rar file found but 'unrar' not installed. Run: sudo apt-get install unrar"
            fi
        fi
    fi
done

echo "Done. Contents:"
ls -lah "$DATA_DIR"
