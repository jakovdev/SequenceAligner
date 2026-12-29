#!/usr/bin/env bash
set -Eeuo pipefail

DATASETS=("avppred.csv" "amp.csv" "drosophila.csv")
FLAGS=("" "-z 1" "-W")

MATRIX="blosum62"

NW_GAP_OPEN=4
SW_GAP_OPEN=10
SW_GAP_EXTEND=1
GA_GAP_OPEN=10
GA_GAP_EXTEND=1

JOBS=$(nproc)

BUILD_COLLECT="build/autofdo-collect"
BUILD_FINAL="build/autofdo"

BIN_COLLECT="$BUILD_COLLECT/seqalign"

PROFILE_DIR="$BUILD_COLLECT/profiles"
RAW_DIR="$PROFILE_DIR/raw"
GENERATED_DIR="$PROFILE_DIR/generated"

AUTOFDO_DIR="$BUILD_COLLECT/google"
CREATE_LLVM_PROF="$AUTOFDO_DIR/create_llvm_prof"

mkdir -p "$RAW_DIR" "$GENERATED_DIR" "$AUTOFDO_DIR"

for tool in cmake ninja curl unzip jq perf llvm-profdata; do
    command -v "$tool" >/dev/null 2>&1 || {
        echo "ERROR: Missing required tool: $tool" >&2
        exit 1
    }
done

if [[ ! -x "$CREATE_LLVM_PROF" ]]; then
    echo "Downloading latest AutoFDO release..."

    RELEASE_JSON=$(curl -fsSL https://api.github.com/repos/google/autofdo/releases/latest)

    DOWNLOAD_URL=$(jq -r '
        .assets[]
        | select(.name | test("^create_llvm_prof-x86_64-.*\\.zip$"))
        | .browser_download_url
    ' <<< "$RELEASE_JSON" | head -n 1)

    if [[ -z "$DOWNLOAD_URL" ]]; then
        echo "ERROR: Could not find the create_llvm_prof Linux x86_64 release asset." >&2
        exit 1
    fi

    ZIP_FILE="$AUTOFDO_DIR/autofdo.zip"

    echo "Downloading: $DOWNLOAD_URL"
    curl -fL "$DOWNLOAD_URL" -o "$ZIP_FILE"

    unzip -o "$ZIP_FILE" -d "$AUTOFDO_DIR"
    rm -f "$ZIP_FILE"

    EXTRACTED_BIN=$(find "$AUTOFDO_DIR" -type f -name create_llvm_prof -print -quit)
    if [[ -z "$EXTRACTED_BIN" ]]; then
        echo "ERROR: create_llvm_prof was not found in the downloaded archive." >&2
        exit 1
    fi

    if [[ "$EXTRACTED_BIN" != "$CREATE_LLVM_PROF" ]]; then
        mv "$EXTRACTED_BIN" "$CREATE_LLVM_PROF"
    fi

    chmod +x "$CREATE_LLVM_PROF"
fi

for dataset in "${DATASETS[@]}"; do
    [[ -f "datasets/$dataset" ]] || {
        echo "ERROR: Dataset not found: datasets/$dataset" >&2
        exit 1
    }
done

cmake --preset autofdo-collect
cmake --build "$BUILD_COLLECT" -j"$JOBS"

run_profile() {
    local dataset="$1"
    local algorithm="$2"
    shift 2

    local dataset_name="${dataset##*/}"
    dataset_name="${dataset_name%.*}"

    local name="${dataset_name}_${algorithm}"

    local perf_file="$RAW_DIR/${name}.data"
    local profile_file="$GENERATED_DIR/${name}.prof"
    local output_file="results/seqalign-autofdo-${name}.h5"

    rm -f "$perf_file" "$profile_file" "$output_file"

    perf record \
        -o "$perf_file" \
        2>> "$BUILD_COLLECT/prof.log" \
        -- "$BIN_COLLECT" \
        -i "datasets/$dataset" \
        -o "$output_file" \
        -m "$MATRIX" \
        -a "$algorithm" \
        "$@" \
        -DCF

    "$CREATE_LLVM_PROF" \
        --binary="$BIN_COLLECT" \
        --profile="$perf_file" \
        --out="$profile_file" \
        --use_lbr=false \
        2>> "$BUILD_COLLECT/prof.log"
}

for i in "${!DATASETS[@]}"; do
    dataset="${DATASETS[$i]}"
    flag="${FLAGS[$i]}"
    args=()
    if [[ -n "$flag" ]]; then
        read -r -a flag_args <<< "$flag"
        args+=("${flag_args[@]}")
    fi
    run_profile "$dataset" nw -s "$NW_GAP_OPEN" "${args[@]}"
    run_profile "$dataset" ga -s "$GA_GAP_OPEN" -e "$GA_GAP_EXTEND" "${args[@]}"
    run_profile "$dataset" sw -s "$SW_GAP_OPEN" -e "$SW_GAP_EXTEND" "${args[@]}"
done

mapfile -t PROFILES < <(find "$GENERATED_DIR" -maxdepth 1 -type f -name '*.prof' -print | sort)
if [[ ${#PROFILES[@]} -eq 0 ]]; then
    echo "ERROR: No LLVM profiles generated." >&2
    exit 1
fi

llvm-profdata merge --sample --output="$PROFILE_DIR/combined.prof" "${PROFILES[@]}"

cmake --preset autofdo
cmake --build "$BUILD_FINAL" -j"$JOBS"

echo
echo "$BUILD_FINAL/seqalign"
