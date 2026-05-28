#!/usr/bin/env bash
# Download TON-IoT and Bot-IoT network CSV subsets.
#
# These datasets are hosted by UNSW Canberra behind a cloud share that
# is often not directly wget-able. This script tries direct mirrors first,
# then prints instructions for the Kaggle fallback.
set -uo pipefail

TON_DIR="$HOME/syprfl/data/raw/toniot"
BOT_DIR="$HOME/syprfl/data/raw/botiot"
mkdir -p "$TON_DIR" "$BOT_DIR"

echo "=================================================="
echo "Attempting TON-IoT network CSV..."
echo "=================================================="
# Community mirror of the TON_IoT network train/test subset
TON_URL="https://raw.githubusercontent.com/KuznetsovKarazin/iot-audit/main/data/train_test_network.csv"
if wget --no-check-certificate -O "$TON_DIR/train_test_network.csv" "$TON_URL" 2>&1 | tail -3; then
    SIZE=$(stat -c%s "$TON_DIR/train_test_network.csv" 2>/dev/null || echo 0)
    echo "Downloaded $SIZE bytes."
    # Sanity: a real CSV is > 1MB; an HTML error page is small
    if [ "$SIZE" -lt 1000000 ]; then
        echo "WARNING: file too small, likely not the real CSV. Check contents."
        head -c 200 "$TON_DIR/train_test_network.csv"
        echo ""
    else
        echo "TON-IoT looks OK."
    fi
fi

echo ""
echo "=================================================="
echo "Bot-IoT requires Kaggle (no reliable direct mirror)."
echo "=================================================="
echo "Bot-IoT will be handled via Kaggle fallback (see below)."

echo ""
echo "=================================================="
echo "Current contents:"
echo "=================================================="
ls -lah "$TON_DIR"
echo "---"
ls -lah "$BOT_DIR"
